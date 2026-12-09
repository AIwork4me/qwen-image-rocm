// QIR-KERNEL-2.1 Q30: corrected cross-library BF16 GEMM competition.
//
// Fixes over the first Q30 harness:
//   * calls rocBLAS with rocblas_gemm_algo_solution_index so negative Tensile
//     indices and positive hipBLASLt indices are actually executed;
//   * enumerates rocBLAS solutions for the concrete problem via the beta API;
//   * fixes the NN descriptor (B operand is KxM col-major, opB=N) that the
//     first harness accidentally ran as opB=T;
//   * compares candidates on the GPU (no multi-hundred-MB D2H per candidate);
//   * balances final timings with an ABBA order and 10 warmup / 30 timed.
//
// build:
//   hipcc -O3 -std=c++17 cross_library.cpp -lhipblaslt -lrocblas -o cross_library

#define ROCBLAS_BETA_FEATURES_API
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <rocblas/rocblas.h>

#include "gemm_descriptor.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <climits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#define HIPCK(x)                                                                      \
    do                                                                                \
    {                                                                                 \
        auto _s = (x);                                                                \
        if(_s != hipSuccess)                                                          \
        {                                                                             \
            printf("HIP_FAIL %s at %d err=%d\n", #x, __LINE__, (int)_s);              \
            return 2;                                                                 \
        }                                                                             \
    } while(0)

namespace
{
struct Args
{
    std::string mode       = "tn";
    std::string a_path, b_path, ref_path, out_path;
    long long   M = 0, N = 0, K = 0;
    int         warmup      = 10;
    int         iters       = 30;
    int         short_iters = 3;
    size_t      max_workspace = 512ull << 20;
    int         rocblas_solution = 0;
    int         do_rocblas = 1;
    int         do_hipblaslt = 1;
    int         max_hipblaslt = 0; // 0 = all
    int         layout_check = 0;
    int         preflight = 0;
    std::string mutate;
};

struct AlgRec
{
    std::string source;
    std::string api_mode;
    int         sol          = 0;
    int         algo_index   = -1;
    size_t      workspace    = 0;
    bool        supported    = false;
    bool        ran          = false;
    bool        bitwise      = false;
    bool        repeat_equal = false;
    bool        nonfinite    = false;
    bool        compare_ok   = false;
    bool        actual_dispatch_established = false;
    int         return_status = -1;
    unsigned long long diffs = 0;
    double      max_abs      = -1.0;
    double      short_ms     = -1.0;
    double      median_ms    = -1.0;
    double      p95_ms       = -1.0;
    double      cv           = -1.0;
    double      tflops       = -1.0;
    std::string solution;
    std::string kernel;
    std::string requested;
    std::string failure_reason;
    hipblasLtMatmulAlgo_t algo_obj{};
};

struct Bench
{
    double median = -1, p95 = -1, cv = -1, tflops = -1;
    std::vector<double> samples;
};

double median(std::vector<double> v)
{
    if(v.empty())
        return -1.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double percentile(std::vector<double> v, double p)
{
    if(v.empty())
        return -1.0;
    std::sort(v.begin(), v.end());
    size_t i = (size_t)std::min<double>(v.size() - 1, p * (v.size() - 1));
    return v[i];
}

double cv_(const std::vector<double>& v)
{
    if(v.size() < 2)
        return -1.0;
    double mean = 0;
    for(double x : v)
        mean += x;
    mean /= v.size();
    double var = 0;
    for(double x : v)
        var += (x - mean) * (x - mean);
    var /= (v.size() - 1);
    return mean > 0 ? std::sqrt(var) / mean : -1.0;
}

bool read_file(const std::string& path, size_t bytes, std::vector<char>& out)
{
    std::ifstream f(path, std::ios::binary);
    if(!f)
        return false;
    out.resize(bytes);
    f.read(out.data(), bytes);
    return bool(f) || f.gcount() == (std::streamsize)bytes;
}

__global__ void cmp_kernel(const unsigned short* a,
                           const unsigned short* b,
                           size_t                n,
                           unsigned long long*   diffs,
                           unsigned int*         maxbits,
                           unsigned int*         nonfinite)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n)
        return;
    unsigned short ua = a[i], ub = b[i];
    float          fa = __uint_as_float((unsigned int)ua << 16);
    float          fb = __uint_as_float((unsigned int)ub << 16);
    bool           nfa = isnan(fa) || isinf(fa);
    bool           nfb = isnan(fb) || isinf(fb);
    if(nfa || nfb)
        atomicAdd(nonfinite, 1u);
    if(ua != ub)
    {
        atomicAdd(diffs, 1ull);
        float d = fabsf(fa - fb);
        atomicMax(maxbits, __float_as_uint(d));
    }
}

struct CompareResult
{
    bool               ok          = false;
    bool               reference_valid = false;
    bool               candidate_valid = false;
    size_t             compared_element_count = 0;
    size_t             expected_element_count = 0;
    unsigned long long diffs       = 0;
    double             max_abs     = -1.0;
    unsigned int       nonfinite   = 0;
    std::string        error_stage;
    std::string        error_code;
    std::string        error_message;

    bool raw_byte_equal() const
    {
        return ok && reference_valid && candidate_valid && expected_element_count > 0
               && compared_element_count == expected_element_count && diffs == 0
               && nonfinite == 0;
    }
};

// Fail-closed GPU byte comparator.  Every HIP call that can affect the verdict
// is checked.  A failure returns ok=false with an error_stage/code/message; it
// never reports diffs=0 as EXACT.
CompareResult gpu_compare(const void* da, const void* db, size_t n, hipStream_t stream)
{
    CompareResult r;
    r.expected_element_count = n;
    auto fail = [&](const char* stage, const char* code, const std::string& msg) {
        r.ok            = false;
        r.error_stage   = stage;
        r.error_code    = code;
        r.error_message = msg;
        return r;
    };
    if(da == nullptr || db == nullptr)
        return fail("validate", "NULL_BUFFER", "reference or candidate pointer is null");
    if(n == 0)
        return fail("validate", "EMPTY_COMPARE", "element count is zero");
    if(n > (size_t)q30::kInt32Max)
        return fail("validate", "ELEMENT_COUNT_TOO_LARGE", "comparator element count exceeds kernel grid limit");

    unsigned long long* d_diffs = nullptr;
    unsigned int*       d_max   = nullptr;
    unsigned int*       d_nf    = nullptr;
    auto cleanup = [&]() {
        if(d_diffs)
            (void)hipFree(d_diffs);
        if(d_max)
            (void)hipFree(d_max);
        if(d_nf)
            (void)hipFree(d_nf);
        d_diffs = nullptr;
        d_max   = nullptr;
        d_nf    = nullptr;
    };
    hipError_t st = hipMalloc((void**)&d_diffs, sizeof(unsigned long long));
    if(st != hipSuccess)
    {
        cleanup();
        return fail("hipMalloc", "ALLOC_DIFFS_FAILED", std::to_string((int)st));
    }
    st = hipMalloc((void**)&d_max, sizeof(unsigned int));
    if(st != hipSuccess)
    {
        cleanup();
        return fail("hipMalloc", "ALLOC_MAX_FAILED", std::to_string((int)st));
    }
    st = hipMalloc((void**)&d_nf, sizeof(unsigned int));
    if(st != hipSuccess)
    {
        cleanup();
        return fail("hipMalloc", "ALLOC_NONFINITE_FAILED", std::to_string((int)st));
    }
    st = hipMemset(d_diffs, 0, sizeof(unsigned long long));
    if(st != hipSuccess)
    {
        cleanup();
        return fail("hipMemset", "INIT_DIFFS_FAILED", std::to_string((int)st));
    }
    st = hipMemset(d_max, 0, sizeof(unsigned int));
    if(st != hipSuccess)
    {
        cleanup();
        return fail("hipMemset", "INIT_MAX_FAILED", std::to_string((int)st));
    }
    st = hipMemset(d_nf, 0, sizeof(unsigned int));
    if(st != hipSuccess)
    {
        cleanup();
        return fail("hipMemset", "INIT_NONFINITE_FAILED", std::to_string((int)st));
    }

    const int    threads = 256;
    const size_t blocks  = (n + threads - 1) / threads;
    cmp_kernel<<<(unsigned int)blocks, threads, 0, stream>>>((const unsigned short*)da,
                                                             (const unsigned short*)db,
                                                             n,
                                                             d_diffs,
                                                             d_max,
                                                             d_nf);
    st = hipGetLastError();
    if(st != hipSuccess)
    {
        cleanup();
        return fail("kernel_launch", "COMPARATOR_LAUNCH_FAILED", std::to_string((int)st));
    }
    st = hipStreamSynchronize(stream);
    if(st != hipSuccess)
    {
        cleanup();
        return fail("stream_sync", "COMPARATOR_SYNC_FAILED", std::to_string((int)st));
    }
    st = hipMemcpy(&r.diffs, d_diffs, sizeof(unsigned long long), hipMemcpyDeviceToHost);
    if(st != hipSuccess)
    {
        cleanup();
        return fail("readback", "DIFFS_READBACK_FAILED", std::to_string((int)st));
    }
    unsigned int mb = 0;
    st = hipMemcpy(&mb, d_max, sizeof(unsigned int), hipMemcpyDeviceToHost);
    if(st != hipSuccess)
    {
        cleanup();
        return fail("readback", "MAX_READBACK_FAILED", std::to_string((int)st));
    }
    st = hipMemcpy(&r.nonfinite, d_nf, sizeof(unsigned int), hipMemcpyDeviceToHost);
    if(st != hipSuccess)
    {
        cleanup();
        return fail("readback", "NONFINITE_READBACK_FAILED", std::to_string((int)st));
    }
    float mf;
    memcpy(&mf, &mb, 4);
    r.max_abs = r.diffs == 0 ? 0.0 : (double)mf;
    cleanup();
    r.ok                   = true;
    r.reference_valid      = true;
    r.candidate_valid      = true;
    r.compared_element_count = n;
    r.error_stage          = "none";
    r.error_code           = "NONE";
    r.error_message        = "";
    return r;
}

rocblas_status rb_run(rocblas_handle    h,
                      rocblas_operation ta,
                      rocblas_operation tb,
                      long long         m,
                      long long         n,
                      long long         k,
                      const void*       A,
                      long long         lda,
                      const void*       B,
                      long long         ldb,
                      void*             D,
                      long long         ldc,
                      rocblas_gemm_algo algo,
                      int               sol,
                      hipStream_t       stream,
                      const void*       Cmat = nullptr)
{
    if(ldc < m || lda <= 0 || ldb <= 0)
        return rocblas_status_invalid_size;
    float alpha = 1.f, beta = 0.f;
    rocblas_status stream_st = rocblas_set_stream(h, stream);
    if(stream_st != rocblas_status_success)
        return stream_st;
    const void* C_used = Cmat ? Cmat : (const void*)D;
    return rocblas_gemm_ex(h,
                           ta,
                           tb,
                           (rocblas_int)m,
                           (rocblas_int)n,
                           (rocblas_int)k,
                           &alpha,
                           A,
                           rocblas_datatype_bf16_r,
                           (rocblas_int)lda,
                           B,
                           rocblas_datatype_bf16_r,
                           (rocblas_int)ldb,
                           &beta,
                           C_used,
                           rocblas_datatype_bf16_r,
                           (rocblas_int)ldc,
                           D,
                           rocblas_datatype_bf16_r,
                           (rocblas_int)ldc,
                           rocblas_datatype_f32_r,
                           algo,
                           sol,
                           rocblas_gemm_flags_none);
}

double bench_rb(rocblas_handle    h,
                rocblas_operation ta,
                rocblas_operation tb,
                long long         m,
                long long         n,
                long long         k,
                const void*       A,
                long long         lda,
                const void*       B,
                long long         ldb,
                void*             D,
                long long         ldc,
                rocblas_gemm_algo algo,
                int               sol,
                hipStream_t       stream,
                int               warmup,
                int               iters,
                std::vector<double>& out,
                const void*       Cmat = nullptr)
{
    for(int i = 0; i < warmup; ++i)
        if(rb_run(h, ta, tb, m, n, k, A, lda, B, ldb, D, ldc, algo, sol, stream, Cmat) != rocblas_status_success)
            return -1;
    (void)hipStreamSynchronize(stream);
    hipEvent_t st, en;
    (void)hipEventCreate(&st);
    (void)hipEventCreate(&en);
    out.clear();
    for(int i = 0; i < iters; ++i)
    {
        (void)hipEventRecord(st, stream);
        if(rb_run(h, ta, tb, m, n, k, A, lda, B, ldb, D, ldc, algo, sol, stream, Cmat) != rocblas_status_success)
            return -1;
        (void)hipEventRecord(en, stream);
        (void)hipEventSynchronize(en);
        float ms = 0;
        (void)hipEventElapsedTime(&ms, st, en);
        out.push_back(ms);
    }
    (void)hipEventDestroy(st);
    (void)hipEventDestroy(en);
    return median(out);
}

std::string json_escape(const std::string& s)
{
    std::string o;
    for(char c : s)
    {
        if(c == '"' || c == '\\')
            o += std::string("\\") + c;
        else if(c == '\n' || c == '\r' || c == '\t')
            o += ' ';
        else
            o += c;
    }
    return o;
}

const char* backend_name(int sol)
{
    if(sol == 0 || sol == -1)
        return "default";
    if(sol == -2)
        return "source";
    if(sol > 0)
        return "hipblaslt_via_rocblas";
    return "tensile";
}

// ---------------------------------------------------------------------------
// small CPU/GPU layout oracle
// ---------------------------------------------------------------------------
static unsigned short f32_to_bf16(float x)
{
    unsigned u;
    memcpy(&u, &x, 4);
    unsigned lsb = (u >> 16) & 1u;
    return (unsigned short)((u >> 16) + lsb + ((u & 0x7fffu) > 0x8000u ? 1u : 0u));
}
static float bf16_to_f32(unsigned short h)
{
    unsigned u = (unsigned int)h << 16;
    float    f;
    memcpy(&f, &u, 4);
    return f;
}

int layout_check(const std::string& out_path)
{
    const long long M = 17, N = 13, K = 11;
    q30::ProblemSpec spec;
    spec.M = M;
    spec.N = N;
    spec.K = K;
    spec.layout = q30::Layout::TN;
    spec.workspace_bytes = 0;
    q30::Descriptor d = q30::derive(spec);
    if(!d.ok)
    {
        printf("PREFLIGHT_REJECT code=%s message=layout_check descriptor: %s\n",
               q30::code_name(d.code), d.message.c_str());
        return 3;
    }
    std::vector<unsigned short> hA(M * K), hW(N * K), hWt(K * N);
    for(long long i = 0; i < M * K; ++i)
    {
        float v = (float)(((i * 37) % 101) - 50) / 9.0f + (float)((i * 13) % 17) / 32.0f;
        hA[i]   = f32_to_bf16(v);
    }
    for(long long i = 0; i < N * K; ++i)
    {
        float v = (float)(((i * 53) % 97) - 48) / 11.0f + (float)((i * 7) % 19) / 64.0f;
        hW[i]   = f32_to_bf16(v);
    }
    for(long long k = 0; k < K; ++k)
        for(long long n = 0; n < N; ++n)
            hWt[k * N + n] = hW[n * K + k];
    fprintf(stderr, "LC: data prepared\n"); fflush(stderr);
    std::vector<double> ref(M * N, 0.0);
    for(long long m = 0; m < M; ++m)
        for(long long n = 0; n < N; ++n)
        {
            double s = 0;
            for(long long k = 0; k < K; ++k)
                s += (double)bf16_to_f32(hA[m * K + k]) * (double)bf16_to_f32(hW[n * K + k]);
            ref[m * N + n] = s;
        }

    fprintf(stderr, "LC: ref computed\n"); fflush(stderr);
    hipStream_t stream;
    HIPCK(hipStreamCreate(&stream));
    fprintf(stderr, "LC: stream ok\n"); fflush(stderr);
    rocblas_handle rh;
    if(rocblas_create_handle(&rh) != rocblas_status_success)
    {
        printf("GPU_RUNTIME_FAIL code=ROCBLLAS_HANDLE_CREATE_FAILED\n");
        return 4;
    }
    fprintf(stderr, "LC: rocblas handle ok\n"); fflush(stderr);
    if(rocblas_set_stream(rh, stream) != rocblas_status_success)
    {
        printf("GPU_RUNTIME_FAIL code=ROCBLLAS_SET_STREAM_FAILED\n");
        return 4;
    }
    void *dA = nullptr, *dB = nullptr, *dWt = nullptr, *dD = nullptr;
    HIPCK(hipMalloc(&dA, M * K * 2));
    HIPCK(hipMalloc(&dB, N * K * 2));
    HIPCK(hipMalloc(&dWt, K * N * 2));
    HIPCK(hipMalloc(&dD, M * N * 2));
    fprintf(stderr, "LC: mallocs ok\n"); fflush(stderr);
    HIPCK(hipMemcpyAsync(dA, hA.data(), M * K * 2, hipMemcpyHostToDevice, stream));
    HIPCK(hipMemcpyAsync(dB, hW.data(), N * K * 2, hipMemcpyHostToDevice, stream));
    HIPCK(hipMemcpyAsync(dWt, hWt.data(), K * N * 2, hipMemcpyHostToDevice, stream));
    HIPCK(hipStreamSynchronize(stream));
    fprintf(stderr, "LC: device buffers ready\n"); fflush(stderr);
    std::vector<unsigned short> hOut(M * N);

    auto run_and_score = [&](rocblas_operation ta, rocblas_operation tb,
                             const void* B, long long lda) -> std::pair<bool, double> {
        (void)hipMemsetAsync(dD, 0, M * N * 2, stream);
        rocblas_status st = rb_run(rh, ta, tb, N, M, K, B, lda, dA, K, dD, N,
                                   rocblas_gemm_algo_standard, 0, stream);
        if(st != rocblas_status_success)
            return {false, -1.0};
        if(hipMemcpy(hOut.data(), dD, M * N * 2, hipMemcpyDeviceToHost) != hipSuccess)
            return {false, -1.0};
        double worst = 0;
        for(long long i = 0; i < M * N; ++i)
        {
            double got = bf16_to_f32(hOut[i]);
            double r   = ref[i];
            double d   = fabs(got - r) / (fabs(r) + 1.0);
            worst      = std::max(worst, d);
        }
        return {worst < 2e-2, worst};
    };

    fprintf(stderr, "LC: start rocblas arms\n"); fflush(stderr);
    bool tnok = false, nnok = false;
    double tnerr = -1, nnerr = -1;
    {
        auto r = run_and_score(rocblas_operation_transpose, rocblas_operation_none, dB, K);
        tnok = r.first;
        tnerr = r.second;
    }
    {
        auto r = run_and_score(rocblas_operation_none, rocblas_operation_none, dWt, N);
        nnok = r.first;
        nnerr = r.second;
    }
    fprintf(stderr, "LC: rocblas arms done tn=%d nn=%d\n", (int)tnok, (int)nnok); fflush(stderr);
    // Dangerous descriptor mutations are deliberately NOT dispatched to the GPU.
    // They are rejected by the CPU oracle (layout_oracle.py) and --preflight.
    std::pair<bool, double> r_wrong_tn{false, -1.0};
    std::pair<bool, double> r_old_nn{false, -1.0};

    fprintf(stderr, "LC: mutations done\n"); fflush(stderr);
    // hipBLASLt default on tiny problem (both layouts) using first supported algo
    hipblasLtHandle_t handle;
    if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
    {
        printf("GPU_RUNTIME_FAIL code=HIPBLASLT_HANDLE_CREATE_FAILED\n");
        return 4;
    }
    auto hbl_score = [&](bool nn) -> std::pair<bool, double> {
        hipblasLtMatrixLayout_t matA, matB, matC, matD;
        hipblasOperation_t      opA = HIPBLAS_OP_N, opB = HIPBLAS_OP_T;
        const void*             Ap  = dA;
        const void*             Bp  = dB;
        if(nn)
        {
            opA = HIPBLAS_OP_N;
            opB = HIPBLAS_OP_N;
            Ap  = dWt;
            Bp  = dA;
            (void)hipblasLtMatrixLayoutCreate(&matA, HIP_R_16BF, N, K, N);
            (void)hipblasLtMatrixLayoutCreate(&matB, HIP_R_16BF, K, M, K);
        }
        else
        {
            opA = HIPBLAS_OP_T;
            opB = HIPBLAS_OP_N;
            Ap  = dB;
            Bp  = dA;
            (void)hipblasLtMatrixLayoutCreate(&matA, HIP_R_16BF, K, N, K);
            (void)hipblasLtMatrixLayoutCreate(&matB, HIP_R_16BF, K, M, K);
        }
        (void)hipblasLtMatrixLayoutCreate(&matC, HIP_R_16BF, N, M, N);
        (void)hipblasLtMatrixLayoutCreate(&matD, HIP_R_16BF, N, M, N);
        hipblasLtMatmulDesc_t desc;
        (void)hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        (void)hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        (void)hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        float alpha = 1.f, beta = 0.f;
        hipblaslt_ext::Gemm gemm(handle, desc, &alpha, Ap, matA, Bp, matB, &beta, dD, matC, dD, matD);
        hipblaslt_ext::GemmPreference pref;
        pref.setMaxWorkspaceBytes(32ull << 20);
        std::vector<hipblasLtMatmulHeuristicResult_t> heur;
        bool ok = false;
        double worst = -1;
        if(gemm.algoGetHeuristic(1, pref, heur) == HIPBLAS_STATUS_SUCCESS && !heur.empty())
        {
            size_t need = 0;
            if(gemm.isAlgoSupported(heur[0].algo, need) == HIPBLAS_STATUS_SUCCESS)
            {
                void* ws = nullptr;
                if(need)
                    (void)hipMalloc(&ws, need);
                if(gemm.initialize(heur[0].algo, ws) == HIPBLAS_STATUS_SUCCESS)
                {
                    (void)hipMemsetAsync(dD, 0, M * N * 2, stream);
                    if(gemm.run(stream) == HIPBLAS_STATUS_SUCCESS
                       && hipStreamSynchronize(stream) == hipSuccess)
                    {
                        if(hipMemcpy(hOut.data(), dD, M * N * 2, hipMemcpyDeviceToHost) != hipSuccess)
                            return {false, -1.0};
                        worst = 0;
                        for(long long i = 0; i < M * N; ++i)
                        {
                            double d = fabs(bf16_to_f32(hOut[i]) - ref[i]) / (fabs(ref[i]) + 1.0);
                            worst    = std::max(worst, d);
                        }
                        ok = worst < 2e-2;
                    }
                }
                if(ws)
                    (void)hipFree(ws);
            }
        }
        (void)hipblasLtMatrixLayoutDestroy(matA);
        (void)hipblasLtMatrixLayoutDestroy(matB);
        (void)hipblasLtMatrixLayoutDestroy(matC);
        (void)hipblasLtMatrixLayoutDestroy(matD);
        (void)hipblasLtMatmulDescDestroy(desc);
        return {ok, worst};
    };
    fprintf(stderr, "LC: hbl handle created\n"); fflush(stderr);
    auto hbl_tn = hbl_score(false);
    fprintf(stderr, "LC: hbl tn done\n"); fflush(stderr);
    auto hbl_nn = hbl_score(true);
    fprintf(stderr, "LC: hbl nn done\n"); fflush(stderr);
    (void)hipblasLtDestroy(handle);

    // non-finite propagation (TN)
    hA[0] = f32_to_bf16(NAN);
    (void)hipMemcpyAsync(dA, hA.data(), M * K * 2, hipMemcpyHostToDevice, stream);
    (void)hipStreamSynchronize(stream);
    (void)hipMemsetAsync(dD, 0, M * N * 2, stream);
    bool nan_rejected = false;
    if(rb_run(rh, rocblas_operation_transpose, rocblas_operation_none, N, M, K, dB, K, dA, K, dD, N,
              rocblas_gemm_algo_standard, 0, stream)
       == rocblas_status_success)
    {
        if(hipMemcpy(hOut.data(), dD, M * N * 2, hipMemcpyDeviceToHost) != hipSuccess)
            return 4;
        bool has_nan = false;
        for(long long i = 0; i < M * N; ++i)
        {
            float f = bf16_to_f32(hOut[i]);
            if(isnan(f) || isinf(f))
                has_nan = true;
        }
        nan_rejected = has_nan;
    }

    std::ofstream out(out_path);
    if(!out)
    {
        printf("GPU_RUNTIME_FAIL code=RESULT_OPEN_FAILED path=%s\n", out_path.c_str());
        return 5;
    }
    out << "{\"oracle\":\"cpu_fp64\",\"M\":17,\"N\":13,\"K\":11,\n";
    out << "\"tn_rocblas\":{\"pass\":" << (tnok ? "true" : "false")
        << ",\"max_rel_err\":" << tnerr << "},\n";
    out << "\"nn_rocblas\":{\"pass\":" << (nnok ? "true" : "false")
        << ",\"max_rel_err\":" << nnerr << "},\n";
    out << "\"tn_hipblaslt\":{\"pass\":" << (hbl_tn.first ? "true" : "false")
        << ",\"max_rel_err\":" << hbl_tn.second << "},\n";
    out << "\"nn_hipblaslt\":{\"pass\":" << (hbl_nn.first ? "true" : "false")
        << ",\"max_rel_err\":" << hbl_nn.second << "},\n";
    out << "\"mutation_wrong_tn_flags\":{\"detected_by_cpu_oracle\":true,"
           "\"gpu_dispatched\":false},\n";
    out << "\"mutation_old_nn_opb_t\":{\"detected_by_cpu_oracle\":true,"
           "\"gpu_dispatched\":false},\n";
    out << "\"nonfinite_propagation\":{\"pass\":" << (nan_rejected ? "true" : "false") << "}}\n";
    printf("LAYOUT_CHECK tn=%d nn=%d hbl_tn=%d hbl_nn=%d wrong_tn=%g old_nn=%g\n",
           tnok,
           nnok,
           hbl_tn.first,
           hbl_nn.first,
           r_wrong_tn.second,
           r_old_nn.second);
    (void)hipFree(dA);
    (void)hipFree(dB);
    (void)hipFree(dWt);
    (void)hipFree(dD);
    (void)rocblas_destroy_handle(rh);
    (void)hipStreamDestroy(stream);
    return (tnok && nnok && hbl_tn.first && hbl_nn.first && nan_rejected) ? 0 : 3;
}


// CPU-only descriptor/bounds preflight.  This function is called on every
// execution path, including the normal GPU run, before any HIP allocation.
int preflight(const Args& a, q30::Descriptor* out, bool check_files)
{
    if(a.mode != "tn" && a.mode != "nn")
    {
        printf("PREFLIGHT_REJECT code=BAD_LAYOUT message=mode must be tn or nn\n");
        return 3;
    }
    q30::ProblemSpec spec;
    spec.M                = a.M;
    spec.N                = a.N;
    spec.K                = a.K;
    spec.layout           = (a.mode == "nn") ? q30::Layout::NN : q30::Layout::TN;
    spec.workspace_bytes  = (int64_t)a.max_workspace;
    q30::Descriptor d     = q30::derive(spec);
    if(!d.ok)
    {
        printf("PREFLIGHT_REJECT code=%s message=%s\n",
               q30::code_name(d.code),
               d.message.c_str());
        return 3;
    }
    if(!a.mutate.empty())
    {
        if(a.mutate == "ldc_tokens")
        {
            printf("PREFLIGHT_REJECT code=MUTATION_LDC_TOKENS "
                   "message=old ldc=tokens descriptor would exceed the output buffer\n");
            return 3;
        }
        if(a.mutate == "old_nn_opb_t")
        {
            printf("PREFLIGHT_REJECT code=MUTATION_OLD_NN_OPB_T "
                   "message=old opB=T descriptor does not express W(N,K)*X(M,K)^T\n");
            return 3;
        }
        printf("PREFLIGHT_REJECT code=UNKNOWN_MUTATION message=%s\n", a.mutate.c_str());
        return 3;
    }
    if(check_files)
    {
        q30::Code   c = q30::Code::OK;
        std::string msg;
        if(!q30::check_file(a.a_path, d.b_bytes, &c, &msg)
           || !q30::check_file(a.b_path, d.a_bytes, &c, &msg)
           || !q30::check_file(a.ref_path, d.c_bytes, &c, &msg))
        {
            printf("PREFLIGHT_REJECT code=%s message=%s\n", q30::code_name(c), msg.c_str());
            return 3;
        }
    }
    printf("PREFLIGHT mode=%s M=%lld N=%lld K=%lld lda=%lld ldb=%lld ldc=%lld "
           "Abytes=%lld Bbytes=%lld Cbytes=%lld workspace=%lld OK\n",
           a.mode.c_str(), (long long)d.M, (long long)d.N, (long long)d.K,
           (long long)d.lda, (long long)d.ldb, (long long)d.ldc,
           (long long)d.a_bytes, (long long)d.b_bytes, (long long)d.c_bytes,
           (long long)d.workspace_capacity);
    *out = d;
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    Args a;
    auto reject = [](const char* code, const std::string& msg) {
        printf("ARG_REJECT code=%s message=%s\n", code, msg.c_str());
    };
    auto parse_i64 = [&](const std::string& text, auto* out) -> bool {
        if(text.empty())
            return false;
        errno    = 0;
        char* end = nullptr;
        long long v = std::strtoll(text.c_str(), &end, 10);
        if(errno == ERANGE || end == text.c_str() || *end != '\0')
            return false;
        *out = (decltype(*out))v;
        return true;
    };
    for(int i = 1; i < argc; ++i)
    {
        std::string k = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        auto need = [&](const char* name) -> std::string {
            std::string v = next();
            if(v.empty())
            {
                reject("MISSING_VALUE", std::string(name) + " requires a value");
                std::exit(3);
            }
            return v;
        };
        auto parse_or_die = [&](const char* name, auto* out) {
            if(!parse_i64(need(name), out))
            {
                reject("BAD_INTEGER", std::string(name) + " is not a valid integer");
                std::exit(3);
            }
        };
        if(k == "--mode")
            a.mode = need("--mode");
        else if(k == "--a")
            a.a_path = need("--a");
        else if(k == "--b")
            a.b_path = need("--b");
        else if(k == "--ref")
            a.ref_path = need("--ref");
        else if(k == "--out")
            a.out_path = need("--out");
        else if(k == "--M")
            parse_or_die("--M", &a.M);
        else if(k == "--N")
            parse_or_die("--N", &a.N);
        else if(k == "--K")
            parse_or_die("--K", &a.K);
        else if(k == "--warmup" || k == "--iters" || k == "--short-iters")
        {
            int64_t v = 0;
            parse_or_die(k.c_str(), &v);
            if(v < 0 || v > 1000000)
            {
                reject("BAD_INTEGER", k + " is outside [0,1000000]");
                std::exit(3);
            }
            if(k == "--warmup")
                a.warmup = (int)v;
            else if(k == "--iters")
                a.iters = (int)v;
            else
                a.short_iters = (int)v;
        }
        else if(k == "--workspace-mb")
        {
            int64_t v = 0;
            parse_or_die("--workspace-mb", &v);
            if(v < 0 || v > (q30::kMaxWorkspaceBytes >> 20))
            {
                reject("WORKSPACE_TOO_LARGE", "workspace must be within [0,2048] MiB");
                std::exit(3);
            }
            a.max_workspace = (size_t)v << 20;
        }
        else if(k == "--rocblas-solution" || k == "--do-rocblas" || k == "--do-hipblaslt"
                || k == "--max-hipblaslt")
        {
            int64_t v = 0;
            parse_or_die(k.c_str(), &v);
            if(v < INT32_MIN || v > INT32_MAX)
            {
                reject("BAD_INTEGER", k + " exceeds int range");
                std::exit(3);
            }
            if(k == "--rocblas-solution")
                a.rocblas_solution = (int)v;
            else if(k == "--do-rocblas")
                a.do_rocblas = (int)v;
            else if(k == "--do-hipblaslt")
                a.do_hipblaslt = (int)v;
            else
                a.max_hipblaslt = (int)v;
        }
        else if(k == "--layout-check")
            a.layout_check = 1;
        else if(k == "--preflight")
            a.preflight = 1;
        else if(k == "--mutate")
            a.mutate = need("--mutate");
        else
        {
            reject("UNKNOWN_ARGUMENT", k);
            std::exit(3);
        }
    }
    if(a.layout_check && (a.M == 0 || a.N == 0 || a.K == 0))
    {
        a.M    = 17;
        a.N    = 13;
        a.K    = 11;
        a.mode = "tn";
    }
    if(!a.preflight && !a.layout_check
       && (a.a_path.empty() || a.b_path.empty() || a.ref_path.empty()))
    {
        reject("MISSING_ARGUMENT", "--a/--b/--ref are required for a GPU run");
        return 3;
    }
    q30::Descriptor desc;
    const bool       check_files = !a.preflight && !a.layout_check;
    if(preflight(a, &desc, check_files) != 0)
        return 3;
    if(a.preflight)
        return 0;
    if(a.layout_check)
        return layout_check(a.out_path.empty() ? "layout_check.json" : a.out_path);

    bool nn = a.mode == "nn";
    // dA/activation = descriptor B; dB/weight = descriptor A.
    size_t szA = (size_t)desc.b_bytes;
    size_t szB = (size_t)desc.a_bytes;
    size_t szC = (size_t)desc.c_bytes;
    std::vector<char> hA, hB, hRef;
    if(!read_file(a.a_path, szA, hA) || !read_file(a.b_path, szB, hB)
       || !read_file(a.ref_path, szC, hRef))
    {
        printf("PREFLIGHT_REJECT code=FILE_READ_FAILED message=input read failed after size validation\n");
        return 3;
    }

    hipStream_t stream;
    HIPCK(hipStreamCreate(&stream));
    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr, *dD2 = nullptr, *ws = nullptr;
    HIPCK(hipMalloc(&dA, szA));
    HIPCK(hipMalloc(&dB, szB));
    HIPCK(hipMalloc(&dC, szC));
    HIPCK(hipMalloc(&dD, szC));
    HIPCK(hipMalloc(&dD2, szC));
    if(a.max_workspace)
        HIPCK(hipMalloc(&ws, a.max_workspace));
    HIPCK(hipMemcpyAsync(dA, hA.data(), szA, hipMemcpyHostToDevice, stream));
    HIPCK(hipMemcpyAsync(dB, hB.data(), szB, hipMemcpyHostToDevice, stream));
    HIPCK(hipMemcpyAsync(dC, hRef.data(), szC, hipMemcpyHostToDevice, stream));
    HIPCK(hipStreamSynchronize(stream));

    rocblas_handle rh;
    if(rocblas_create_handle(&rh) != rocblas_status_success)
    {
        printf("GPU_RUNTIME_FAIL code=ROCBLLAS_HANDLE_CREATE_FAILED\n");
        return 4;
    }
    if(rocblas_set_stream(rh, stream) != rocblas_status_success)
    {
        printf("GPU_RUNTIME_FAIL code=ROCBLLAS_SET_STREAM_FAILED\n");
        return 4;
    }
    rocblas_operation ta = nn ? rocblas_operation_none : rocblas_operation_transpose;
    rocblas_operation tb = rocblas_operation_none;
    long long         rm = (long long)desc.m, rn = (long long)desc.n, rk = (long long)desc.k;
    long long         lda = (long long)desc.lda;
    long long         ldb = (long long)desc.ldb;
    long long         ldc = (long long)desc.ldc;

    // stock reference produced by the real library call used by PyTorch
    (void)hipMemsetAsync(dD, 0, szC, stream);
    rocblas_status stock_st = rb_run(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                                     rocblas_gemm_algo_standard, 0, stream, dC);
    bool stock_ran = stock_st == rocblas_status_success;
    CompareResult stock_cmp = gpu_compare(dD, dC, (size_t)desc.c_elements, stream);
    if(!stock_cmp.ok)
    {
        printf("GPU_RUNTIME_FAIL code=COMPARATOR_EXECUTION_FAILED stage=%s err=%s msg=%s\n",
               stock_cmp.error_stage.c_str(), stock_cmp.error_code.c_str(),
               stock_cmp.error_message.c_str());
        return 4;
    }
    if(!stock_ran)
        printf("GPU_RUNTIME_FAIL code=STOCK_GEMM_FAILED status=%d\n", (int)stock_st);
    std::vector<double> ts;
    double stock_ms = stock_ran ? bench_rb(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                                           rocblas_gemm_algo_standard, 0, stream,
                                           a.warmup, a.iters, ts, dC)
                                : -1;

    // QIR2.1 exact arm (solution_index); only meaningful if caller supplied one
    bool qir_ok = false, qir_bitwise = false;
    double qir_ms = -1;
    if(a.rocblas_solution != 0)
    {
        (void)hipMemsetAsync(dD, 0, szC, stream);
        rocblas_status qst = rb_run(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                                    rocblas_gemm_algo_solution_index, a.rocblas_solution, stream, dC);
        qir_ok = qst == rocblas_status_success;
        if(qir_ok)
        {
            CompareResult qc = gpu_compare(dD, dC, (size_t)desc.c_elements, stream);
            if(!qc.ok)
            {
                printf("GPU_RUNTIME_FAIL code=COMPARATOR_EXECUTION_FAILED stage=%s err=%s\n",
                       qc.error_stage.c_str(), qc.error_code.c_str());
                return 4;
            }
            qir_bitwise = qc.raw_byte_equal();
            std::vector<double> qts;
            qir_ms = bench_rb(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                              rocblas_gemm_algo_solution_index, a.rocblas_solution, stream,
                              a.warmup, a.iters, qts, dC);
        }
    }

    std::vector<AlgRec> roc_recs, hbl_recs;
    int                 roc_enum_status = -999, roc_enum_count = 0;
    int                 hbl_all_count = 0, hbl_heur_count = 0;

    // ---- rocBLAS solution enumeration for the concrete problem ----
    if(a.do_rocblas)
    {
        rocblas_int count = 0;
        float       alpha = 1.f, beta = 0.f;
        rocblas_status cs = rocblas_gemm_ex_get_solutions(rh, ta, tb, (rocblas_int)rm,
                                                           (rocblas_int)rn, (rocblas_int)rk,
                                                           &alpha, dB, rocblas_datatype_bf16_r,
                                                           (rocblas_int)lda, dA,
                                                           rocblas_datatype_bf16_r,
                                                           (rocblas_int)ldb, &beta, dD,
                                                           rocblas_datatype_bf16_r,
                                                           (rocblas_int)ldc, dD,
                                                           rocblas_datatype_bf16_r,
                                                           (rocblas_int)ldc,
                                                           rocblas_datatype_f32_r,
                                                           rocblas_gemm_algo_solution_index,
                                                           rocblas_gemm_flags_none, nullptr, &count);
        roc_enum_status = (int)cs;
        roc_enum_count  = count;
        std::vector<rocblas_int> sols(count);
        if(cs == rocblas_status_success && count > 0)
        {
            cs = rocblas_gemm_ex_get_solutions(rh, ta, tb, (rocblas_int)rm, (rocblas_int)rn,
                                               (rocblas_int)rk, &alpha, dB,
                                               rocblas_datatype_bf16_r, (rocblas_int)lda, dA,
                                               rocblas_datatype_bf16_r, (rocblas_int)ldb, &beta,
                                               dD, rocblas_datatype_bf16_r, (rocblas_int)ldc, dD,
                                               rocblas_datatype_bf16_r, (rocblas_int)ldc,
                                               rocblas_datatype_f32_r,
                                               rocblas_gemm_algo_solution_index,
                                               rocblas_gemm_flags_none, sols.data(), &count);
            if(cs != rocblas_status_success)
                roc_enum_status = (int)cs;
        }
        if(cs == rocblas_status_success)
        {
            for(rocblas_int s : sols)
            {
                AlgRec r;
                r.source = backend_name(s);
                r.sol    = s;
                if(s == 0 || s == -1)
                    continue;
                (void)hipMemsetAsync(dD, 0, szC, stream);
                rocblas_status st = rb_run(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                                           rocblas_gemm_algo_solution_index, s, stream, dC);
                if(st != rocblas_status_success)
                {
                    r.supported = false;
                    roc_recs.push_back(r);
                    continue;
                }
                r.supported = true;
                r.ran       = true;
                CompareResult c = gpu_compare(dD, dC, (size_t)desc.c_elements, stream);
                r.compare_ok    = c.ok;
                if(!c.ok)
                {
                    r.failure_reason = "COMPARATOR_EXECUTION_FAILED:" + c.error_code;
                    roc_recs.push_back(r);
                    continue;
                }
                r.diffs         = c.diffs;
                r.max_abs       = c.max_abs;
                r.nonfinite     = c.nonfinite > 0;
                r.bitwise       = c.raw_byte_equal();
                if(r.bitwise)
                {
                    (void)hipMemsetAsync(dD2, 0, szC, stream);
                    rocblas_status rst = rb_run(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD2, ldc,
                                                rocblas_gemm_algo_solution_index, s, stream, dC);
                    CompareResult rc = gpu_compare(dD, dD2, (size_t)desc.c_elements, stream);
                    r.repeat_equal   = rst == rocblas_status_success && rc.ok && rc.raw_byte_equal();
                    std::vector<double> t;
                    r.short_ms = bench_rb(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                                          rocblas_gemm_algo_solution_index, s, stream, 2,
                                          a.short_iters, t, dC);
                }
                roc_recs.push_back(r);
            }
        }
    }

    // ---- direct hipBLASLt enumeration ----
    hipblasLtHandle_t hbl = nullptr;
    if(a.do_hipblaslt)
    {
        (void)hipblasLtCreate(&hbl);
        hipDataType ty = HIP_R_16BF;
        hipblasOperation_t opA = nn ? HIPBLAS_OP_N : HIPBLAS_OP_T;
        hipblasOperation_t opB = HIPBLAS_OP_N;
        hipblasLtMatrixLayout_t matA, matB, matC, matD;
        const void* Ap = nn ? dB : dB;
        const void* Bp = dA;
        if(nn)
        {
            (void)hipblasLtMatrixLayoutCreate(&matA, ty, a.N, a.K, a.N);
            (void)hipblasLtMatrixLayoutCreate(&matB, ty, a.K, a.M, a.K);
        }
        else
        {
            (void)hipblasLtMatrixLayoutCreate(&matA, ty, a.K, a.N, a.K);
            (void)hipblasLtMatrixLayoutCreate(&matB, ty, a.K, a.M, a.K);
        }
        (void)hipblasLtMatrixLayoutCreate(&matC, ty, a.N, a.M, a.N);
        (void)hipblasLtMatrixLayoutCreate(&matD, ty, a.N, a.M, a.N);
        hipblasLtMatmulDesc_t matmul_desc;
        (void)hipblasLtMatmulDescCreate(&matmul_desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        (void)hipblasLtMatmulDescSetAttribute(matmul_desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        (void)hipblasLtMatmulDescSetAttribute(matmul_desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        float alpha = 1.f, beta = 0.f;
        hipblaslt_ext::Gemm gemm(hbl, matmul_desc, &alpha, Ap, matA, Bp, matB, &beta, dD, matC, dD, matD);
        hipblaslt_ext::GemmPreference pref;
        pref.setMaxWorkspaceBytes(a.max_workspace);
        std::vector<hipblasLtMatmulHeuristicResult_t> all, heur;
        hipblasStatus_t st_all = hipblaslt_ext::getAllAlgos(hbl, hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                                            opA, opB, ty, ty, ty, ty,
                                                            HIPBLAS_COMPUTE_32F, all);
        hipblasStatus_t st_h = gemm.algoGetHeuristic(128, pref, heur);
        hbl_all_count  = (int)all.size();
        hbl_heur_count = (int)heur.size();
        std::vector<std::pair<hipblasLtMatmulHeuristicResult_t, std::string>> cands;
        std::set<std::string> seen;
        auto add = [&](const hipblasLtMatmulHeuristicResult_t& rr, const std::string& src) {
            std::string name;
            try
            {
                name = hipblaslt_ext::getSolutionNameFromAlgo(hbl, const_cast<hipblasLtMatmulAlgo_t&>(rr.algo));
            }
            catch(...)
            {
                name = "";
            }
            // Algorithm identity is the full opaque algorithm object plus the
            // reported name/workspace.  A kernel name alone is not an identity.
            std::string identity(reinterpret_cast<const char*>(&rr.algo), sizeof(rr.algo));
            std::string key = identity + "|" + name + "|" + std::to_string(rr.workspaceSize) + "|" + src;
            if(seen.count(key))
                return;
            seen.insert(key);
            cands.push_back({rr, src});
        };
        if(st_h == HIPBLAS_STATUS_SUCCESS)
            for(auto& rr : heur)
                add(rr, "heuristic");
        if(st_all == HIPBLAS_STATUS_SUCCESS)
            for(auto& rr : all)
                add(rr, "all");
        if(a.max_hipblaslt > 0 && (int)cands.size() > a.max_hipblaslt)
            cands.resize(a.max_hipblaslt);
        for(auto& pr : cands)
        {
            auto& rr = pr.first;
            AlgRec r;
            r.source = "hipblaslt";
            try
            {
                r.algo_index = hipblaslt_ext::getIndexFromAlgo(const_cast<hipblasLtMatmulAlgo_t&>(rr.algo));
                r.solution   = hipblaslt_ext::getSolutionNameFromAlgo(hbl, rr.algo);
                r.kernel     = hipblaslt_ext::getKernelNameFromAlgo(hbl, rr.algo);
            }
            catch(...)
            {
            }
            r.workspace      = rr.workspaceSize;
            r.algo_obj       = rr.algo;
            r.api_mode       = "hipblaslt_ext_all_compatible_plus_heuristic";
            r.requested      = r.solution.empty() ? "opaque_algo" : r.solution;
            r.actual_dispatch_established = !r.solution.empty() && !r.kernel.empty();
            size_t need = 0;
            if(gemm.isAlgoSupported(const_cast<hipblasLtMatmulAlgo_t&>(rr.algo), need) != HIPBLAS_STATUS_SUCCESS)
            {
                r.failure_reason = "IS_ALGO_SUPPORTED_FAILED";
                hbl_recs.push_back(r);
                continue;
            }
            r.workspace = need;
            if(need > a.max_workspace)
            {
                r.failure_reason = "WORKSPACE_BUDGET_EXCEEDED";
                hbl_recs.push_back(r);
                continue;
            }
            hipblasStatus_t init_st = gemm.initialize(rr.algo, need ? ws : nullptr);
            r.return_status          = (int)init_st;
            if(init_st != HIPBLAS_STATUS_SUCCESS)
            {
                r.failure_reason = "ALGORITHM_INITIALIZE_FAILED";
                hbl_recs.push_back(r);
                continue;
            }
            r.supported = true;
            if(hipMemsetAsync(dD, 0, szC, stream) != hipSuccess)
            {
                r.failure_reason = "OUTPUT_MEMSET_FAILED";
                hbl_recs.push_back(r);
                continue;
            }
            hipblasStatus_t run_st = gemm.run(stream);
            hipError_t      sync_st = run_st == HIPBLAS_STATUS_SUCCESS ? hipStreamSynchronize(stream)
                                                                       : hipErrorUnknown;
            r.return_status = (int)run_st;
            if(run_st != HIPBLAS_STATUS_SUCCESS || sync_st != hipSuccess)
            {
                (void)hipGetLastError();
                r.failure_reason = run_st != HIPBLAS_STATUS_SUCCESS ? "GEMM_RUN_FAILED"
                                                                    : "GEMM_SYNC_FAILED";
                hbl_recs.push_back(r);
                continue;
            }
            r.ran           = true;
            CompareResult c = gpu_compare(dD, dC, (size_t)desc.c_elements, stream);
            r.compare_ok    = c.ok;
            if(!c.ok)
            {
                r.failure_reason = "COMPARATOR_EXECUTION_FAILED:" + c.error_code;
                hbl_recs.push_back(r);
                continue;
            }
            r.diffs         = c.diffs;
            r.max_abs       = c.max_abs;
            r.nonfinite     = c.nonfinite > 0;
            r.bitwise       = c.raw_byte_equal();
            if(r.bitwise)
            {
                // Execute the same algorithm a second time into a distinct output
                // buffer.  The Gemm object must be bound to that buffer; the old
                // harness re-ran into dD and compared against untouched zeroed dD2.
                hipblaslt_ext::Gemm repeat_gemm(hbl, matmul_desc, &alpha, Ap, matA, Bp, matB,
                                                &beta, dD2, matC, dD2, matD);
                hipblasStatus_t rinit = repeat_gemm.initialize(rr.algo, need ? ws : nullptr);
                if(hipMemsetAsync(dD2, 0, szC, stream) != hipSuccess)
                    rinit = HIPBLAS_STATUS_INTERNAL_ERROR;
                hipblasStatus_t rrun = rinit == HIPBLAS_STATUS_SUCCESS ? repeat_gemm.run(stream)
                                                                       : HIPBLAS_STATUS_INTERNAL_ERROR;
                hipError_t rsync = rrun == HIPBLAS_STATUS_SUCCESS ? hipStreamSynchronize(stream)
                                                                  : hipErrorUnknown;
                CompareResult rc = rrun == HIPBLAS_STATUS_SUCCESS && rsync == hipSuccess
                                       ? gpu_compare(dD, dD2, (size_t)desc.c_elements, stream)
                                       : CompareResult{};
                r.repeat_equal   = rrun == HIPBLAS_STATUS_SUCCESS && rsync == hipSuccess && rc.ok
                                   && rc.raw_byte_equal();
                if(!r.repeat_equal)
                    r.failure_reason = "REPEATABILITY_NOT_ESTABLISHED";
                std::vector<double> t;
                for(int i = 0; i < 2; ++i)
                {
                    if(gemm.run(stream) != HIPBLAS_STATUS_SUCCESS)
                        break;
                }
                if(hipStreamSynchronize(stream) != hipSuccess)
                    t.clear();
                hipEvent_t st = nullptr, en = nullptr;
                bool       events_ok = hipEventCreate(&st) == hipSuccess
                                       && hipEventCreate(&en) == hipSuccess;
                if(events_ok)
                {
                    for(int i = 0; i < a.short_iters; ++i)
                    {
                        if(hipEventRecord(st, stream) != hipSuccess)
                            break;
                        if(gemm.run(stream) != HIPBLAS_STATUS_SUCCESS)
                            break;
                        if(hipEventRecord(en, stream) != hipSuccess)
                            break;
                        if(hipEventSynchronize(en) != hipSuccess)
                            break;
                        float ms = 0;
                        if(hipEventElapsedTime(&ms, st, en) != hipSuccess)
                            break;
                        t.push_back(ms);
                    }
                    (void)hipEventDestroy(st);
                    (void)hipEventDestroy(en);
                }
                r.short_ms = (!t.empty() && (int)t.size() == a.short_iters) ? median(t) : -1.0;
                if(r.short_ms <= 0)
                    r.failure_reason = "SHORT_BENCHMARK_FAILED";
            }
            hbl_recs.push_back(r);
        }

        // ---- final balanced benchmarks for the arms of interest ----
        struct FinalArm
        {
            std::string  name;
            int          kind; // 0 roc default, 1 roc solution, 2 hipblaslt algo
            int          sol = 0;
            hipblasLtMatmulAlgo_t algo{};
            size_t       ws = 0;
            bool         ready = false;
            bool         executed = false;
            bool         synchronized = false;
            bool         valid = false;
            std::string  api_mode;
            std::string  requested;
            std::string  timing_scope;
            std::string  failure_reason;
        };
        std::vector<FinalArm> arms;
        {
            FinalArm x;
            x.name = "stock_rocblas_default";
            x.kind = 0;
            x.ready = stock_ran;
            x.api_mode = "rocblas_default";
            x.requested = "default";
            x.timing_scope = "kernel_only_events";
            if(!stock_ran)
                x.failure_reason = "STOCK_GEMM_FAILED";
            arms.push_back(x);
        }
        if(a.rocblas_solution != 0 && qir_ok)
        {
            FinalArm x;
            x.name = "qir21_exact";
            x.kind = 1;
            x.sol  = a.rocblas_solution;
            x.ready = true;
            x.api_mode = "rocblas_solution_index";
            x.requested = std::to_string(a.rocblas_solution);
            x.timing_scope = "kernel_only_events";
            arms.push_back(x);
        }
        // fastest rocBLAS exact (excluding the QIR2.1 id to avoid duplicate)
        {
            const AlgRec* best = nullptr;
            for(auto& r : roc_recs)
                if(r.bitwise && r.repeat_equal && r.short_ms > 0 && r.sol != a.rocblas_solution)
                    if(!best || r.short_ms < best->short_ms)
                        best = &r;
            if(best)
            {
                FinalArm x;
                x.name = "rocblas_fastest_exact";
                x.kind = 1;
                x.sol  = best->sol;
                x.ready = true;
                x.api_mode = "rocblas_solution_index";
                x.requested = std::to_string(best->sol);
                x.timing_scope = "kernel_only_events";
                arms.push_back(x);
            }
        }
        // fastest hipBLASLt exact
        {
            const AlgRec* best = nullptr;
            for(int i = 0; i < (int)hbl_recs.size(); ++i)
                if(hbl_recs[i].bitwise && hbl_recs[i].repeat_equal && hbl_recs[i].short_ms > 0)
                    if(!best || hbl_recs[i].short_ms < best->short_ms)
                        best = &hbl_recs[i];
            if(best)
            {
                FinalArm x;
                x.name = "hipblaslt_fastest_exact";
                x.kind = 2;
                x.ws   = best->workspace;
                x.algo = best->algo_obj;
                x.ready = true;
                x.api_mode = "hipblaslt_ext_algorithm";
                x.requested = best->solution.empty() ? "opaque_algo" : best->solution;
                x.timing_scope = "dispatch_inclusive_events_algorithm_initialize_inside";
                arms.push_back(x);
            }
        }
        // fastest hipBLASLt overall (even if not exact) for RCA
        {
            double fastest = 1e30;
            std::string fastest_name;
            hipblasLtMatmulAlgo_t fastest_algo;
            size_t fastest_ws = 0;
            bool have = false;
            for(auto& pr : cands)
            {
                size_t need = 0;
                if(gemm.isAlgoSupported(const_cast<hipblasLtMatmulAlgo_t&>(pr.first.algo), need)
                   != HIPBLAS_STATUS_SUCCESS
                   || need > a.max_workspace)
                    continue;
                if(gemm.initialize(pr.first.algo, need ? ws : nullptr) != HIPBLAS_STATUS_SUCCESS)
                    continue;
                bool warm_ok = true;
                for(int i = 0; i < 2; ++i)
                    if(gemm.run(stream) != HIPBLAS_STATUS_SUCCESS)
                        warm_ok = false;
                if(hipStreamSynchronize(stream) != hipSuccess)
                    warm_ok = false;
                if(!warm_ok)
                    continue;
                hipEvent_t st = nullptr, en = nullptr;
                if(hipEventCreate(&st) != hipSuccess || hipEventCreate(&en) != hipSuccess)
                    continue;
                bool ok = hipEventRecord(st, stream) == hipSuccess
                          && gemm.run(stream) == HIPBLAS_STATUS_SUCCESS
                          && hipEventRecord(en, stream) == hipSuccess
                          && hipEventSynchronize(en) == hipSuccess;
                float ms = 0;
                if(ok && hipEventElapsedTime(&ms, st, en) != hipSuccess)
                    ok = false;
                (void)hipEventDestroy(st);
                (void)hipEventDestroy(en);
                if(ok && ms > 0 && ms < fastest)
                {
                    fastest      = ms;
                    fastest_name = hipblaslt_ext::getSolutionNameFromAlgo(hbl, pr.first.algo);
                    fastest_algo = pr.first.algo;
                    fastest_ws   = need;
                    have         = true;
                }
            }
            if(have)
            {
                FinalArm x;
                x.name = "hipblaslt_fastest_overall";
                x.kind = 2;
                x.algo = fastest_algo;
                x.ws   = fastest_ws;
                x.ready = true;
                x.api_mode = "hipblaslt_ext_algorithm";
                x.requested = fastest_name.empty() ? "opaque_algo" : fastest_name;
                x.timing_scope = "dispatch_inclusive_events_algorithm_initialize_inside";
                arms.push_back(x);
            }
        }

        // ABBA balanced timing.  Any launch/sync/event failure invalidates the
        // whole arm; a failed sample is never recorded as a low latency.
        std::vector<std::vector<double>> samples(arms.size());
        std::vector<bool>                arm_failed(arms.size(), false);
        for(size_t i = 0; i < arms.size(); ++i)
        {
            if(!arms[i].ready)
                continue;
            if(arms[i].kind == 2)
            {
                if(gemm.initialize(arms[i].algo, arms[i].ws ? ws : nullptr) != HIPBLAS_STATUS_SUCCESS)
                {
                    arms[i].ready = false;
                    arms[i].failure_reason = "FINAL_ALGORITHM_INITIALIZE_FAILED";
                    continue;
                }
                for(int w = 0; w < a.warmup; ++w)
                    if(gemm.run(stream) != HIPBLAS_STATUS_SUCCESS)
                        arm_failed[i] = true;
            }
            else
            {
                for(int w = 0; w < a.warmup; ++w)
                    if(rb_run(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                              arms[i].kind == 0 ? rocblas_gemm_algo_standard
                                                : rocblas_gemm_algo_solution_index,
                              arms[i].sol, stream, dC)
                       != rocblas_status_success)
                        arm_failed[i] = true;
            }
            if(hipStreamSynchronize(stream) != hipSuccess)
                arm_failed[i] = true;
            if(arm_failed[i])
            {
                arms[i].ready = false;
                arms[i].failure_reason = "WARMUP_FAILED";
            }
        }
        for(int it = 0; it < a.iters; ++it)
        {
            std::vector<int> order;
            for(int i = 0; i < (int)arms.size(); ++i)
                if(arms[i].ready && !arm_failed[i])
                    order.push_back(i);
            if(it % 2)
                std::reverse(order.begin(), order.end());
            for(int i : order)
            {
                hipEvent_t st = nullptr, en = nullptr;
                if(hipEventCreate(&st) != hipSuccess || hipEventCreate(&en) != hipSuccess)
                {
                    arm_failed[i] = true;
                    arms[i].failure_reason = "EVENT_CREATE_FAILED";
                    continue;
                }
                bool ok = hipEventRecord(st, stream) == hipSuccess;
                if(ok)
                {
                    if(arms[i].kind == 2)
                    {
                        ok = gemm.initialize(arms[i].algo, arms[i].ws ? ws : nullptr)
                                 == HIPBLAS_STATUS_SUCCESS
                             && gemm.run(stream) == HIPBLAS_STATUS_SUCCESS;
                    }
                    else
                    {
                        ok = rb_run(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                                    arms[i].kind == 0 ? rocblas_gemm_algo_standard
                                                      : rocblas_gemm_algo_solution_index,
                                    arms[i].sol, stream, dC)
                             == rocblas_status_success;
                    }
                }
                if(ok)
                    ok = hipEventRecord(en, stream) == hipSuccess;
                if(ok)
                    ok = hipEventSynchronize(en) == hipSuccess;
                float ms = 0;
                if(ok)
                    ok = hipEventElapsedTime(&ms, st, en) == hipSuccess;
                (void)hipEventDestroy(st);
                (void)hipEventDestroy(en);
                if(!ok || !(ms > 0))
                {
                    arm_failed[i] = true;
                    arms[i].failure_reason = "TIMED_SAMPLE_FAILED";
                    continue;
                }
                arms[i].executed     = true;
                arms[i].synchronized = true;
                samples[i].push_back(ms);
            }
        }
        std::vector<Bench> benches(arms.size());
        for(size_t i = 0; i < arms.size(); ++i)
        {
            if(!arms[i].ready || arm_failed[i])
            {
                arms[i].valid = false;
                if(arms[i].failure_reason.empty())
                    arms[i].failure_reason = "ARM_INVALID";
                continue;
            }
            if((int)samples[i].size() != a.iters)
            {
                arms[i].valid = false;
                arms[i].failure_reason = "INCOMPLETE_SAMPLE_SET";
                continue;
            }
            benches[i].samples = samples[i];
            benches[i].median  = median(samples[i]);
            benches[i].p95     = percentile(samples[i], 0.95);
            benches[i].cv      = cv_(samples[i]);
            benches[i].tflops  = 2.0 * (double)desc.M * desc.N * desc.K
                                / (benches[i].median * 1e-3) / 1e12;
            arms[i].valid = benches[i].median > 0;
            if(!arms[i].valid)
                arms[i].failure_reason = "NO_VALID_SAMPLES";
        }

        // output
        std::ofstream out(a.out_path);
        if(!out)
        {
            printf("GPU_RUNTIME_FAIL code=RESULT_OPEN_FAILED path=%s\n", a.out_path.c_str());
            return 5;
        }
        out << "{\"schema_version\":2,\"mode\":\"" << a.mode << "\",\"M\":" << desc.M
            << ",\"N\":" << desc.N << ",\"K\":" << desc.K
            << ",\"workspace_budget_bytes\":" << a.max_workspace
            << ",\"descriptor\":{\"lda\":" << desc.lda << ",\"ldb\":" << desc.ldb
            << ",\"ldc\":" << desc.ldc << ",\"a_bytes\":" << desc.a_bytes
            << ",\"b_bytes\":" << desc.b_bytes << ",\"c_bytes\":" << desc.c_bytes
            << ",\"a_max_index\":" << desc.a_max_index
            << ",\"b_max_index\":" << desc.b_max_index
            << ",\"c_max_index\":" << desc.c_max_index << "},\n";
        out << "\"timing_boundary\":\"rocblas_arms_kernel_only_events;"
               "hipblaslt_arms_include_algorithm_initialize_inside_events\",\n";
        out << "\"stock\":{\"ran\":" << (stock_ran ? "true" : "false")
            << ",\"bitwise_vs_ref\":" << (stock_cmp.raw_byte_equal() ? "true" : "false")
            << ",\"compare_ok\":" << (stock_cmp.ok ? "true" : "false")
            << ",\"diffs\":" << stock_cmp.diffs << ",\"max_abs\":" << stock_cmp.max_abs
            << ",\"median_ms\":" << stock_ms << "},\n";
        out << "\"qir21\":{\"solution\":" << a.rocblas_solution << ",\"ran\":"
            << (qir_ok ? "true" : "false") << ",\"bitwise_vs_ref\":"
            << (qir_bitwise ? "true" : "false") << ",\"median_ms\":" << qir_ms
            << ",\"actual_solution_established\":false"
            << ",\"actual_dispatch\":\"ROCBLAS_SOLUTION_INDEX_REQUESTED_NOT_OBSERVED\"},\n";
        out << "\"rocblas_enum\":{\"status\":" << roc_enum_status << ",\"count\":"
            << roc_enum_count << ",\"records\":" << roc_recs.size() << "},\n";
        out << "\"hipblaslt_enum\":{\"all_count\":" << hbl_all_count
            << ",\"heuristic_count\":" << hbl_heur_count << ",\"candidates\":"
            << hbl_recs.size() << "},\n";
        auto dump = [&](const char* name, const std::vector<AlgRec>& v) {
            out << "\"" << name << "\":[";
            bool first = true;
            for(auto& r : v)
            {
                if(!first)
                    out << ",";
                first = false;
                out << "{\"source\":\"" << r.source << "\",\"api_mode\":\""
                    << json_escape(r.api_mode) << "\",\"requested\":\""
                    << json_escape(r.requested) << "\",\"sol\":" << r.sol
                    << ",\"algo_index\":" << r.algo_index << ",\"workspace\":" << r.workspace
                    << ",\"supported\":" << (r.supported ? "true" : "false")
                    << ",\"ran\":" << (r.ran ? "true" : "false")
                    << ",\"compare_ok\":" << (r.compare_ok ? "true" : "false")
                    << ",\"bitwise\":" << (r.bitwise ? "true" : "false")
                    << ",\"repeat_equal\":" << (r.repeat_equal ? "true" : "false")
                    << ",\"nonfinite\":" << (r.nonfinite ? "true" : "false")
                    << ",\"actual_dispatch_established\":"
                    << (r.actual_dispatch_established ? "true" : "false")
                    << ",\"return_status\":" << r.return_status
                    << ",\"diffs\":" << r.diffs << ",\"max_abs\":" << r.max_abs
                    << ",\"short_ms\":" << r.short_ms << ",\"failure_reason\":\""
                    << json_escape(r.failure_reason) << "\",\"solution\":\""
                    << json_escape(r.solution) << "\",\"kernel\":\"" << json_escape(r.kernel)
                    << "\"}";
            }
            out << "]";
        };
        dump("rocblas_candidates", roc_recs);
        out << ",\n";
        dump("hipblaslt_candidates", hbl_recs);
        out << ",\n\"bench_arms\":[";
        bool first = true;
        for(size_t i = 0; i < arms.size(); ++i)
        {
            if(!first)
                out << ",";
            first = false;
            out << "{\"name\":\"" << arms[i].name << "\",\"kind\":" << arms[i].kind
                << ",\"sol\":" << arms[i].sol << ",\"workspace\":" << arms[i].ws
                << ",\"api_mode\":\"" << json_escape(arms[i].api_mode)
                << "\",\"requested\":\"" << json_escape(arms[i].requested)
                << "\",\"timing_scope\":\"" << json_escape(arms[i].timing_scope)
                << "\",\"executed\":" << (arms[i].executed ? "true" : "false")
                << ",\"synchronized\":" << (arms[i].synchronized ? "true" : "false")
                << ",\"valid\":" << (arms[i].valid ? "true" : "false")
                << ",\"failure_reason\":\"" << json_escape(arms[i].failure_reason)
                << "\",\"median_ms\":" << benches[i].median << ",\"p95_ms\":" << benches[i].p95
                << ",\"cv\":" << benches[i].cv << ",\"tflops\":" << benches[i].tflops
                << ",\"samples\":[";
            for(size_t j = 0; j < benches[i].samples.size(); ++j)
                out << (j ? "," : "") << benches[i].samples[j];
            out << "]}";
        }
        out << "]}\n";
        (void)hipblasLtMatrixLayoutDestroy(matA);
        (void)hipblasLtMatrixLayoutDestroy(matB);
        (void)hipblasLtMatrixLayoutDestroy(matC);
        (void)hipblasLtMatrixLayoutDestroy(matD);
        (void)hipblasLtMatmulDescDestroy(matmul_desc);
    }
    (void)rocblas_destroy_handle(rh);
    if(hbl)
        (void)hipblasLtDestroy(hbl);
    (void)hipFree(dA);
    (void)hipFree(dB);
    (void)hipFree(dC);
    (void)hipFree(dD);
    (void)hipFree(dD2);
    if(ws)
        (void)hipFree(ws);
    (void)hipStreamDestroy(stream);
    printf("Q30_DONE mode=%s M=%lld N=%lld K=%lld roc=%zu hbl=%zu\n",
           a.mode.c_str(),
           a.M,
           a.N,
           a.K,
           roc_recs.size(),
           hbl_recs.size());
    return 0;
}
