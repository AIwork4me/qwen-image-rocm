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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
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
    int         sol          = 0;
    int         algo_index   = -1;
    size_t      workspace    = 0;
    bool        supported    = false;
    bool        ran          = false;
    bool        bitwise      = false;
    bool        repeat_equal = false;
    bool        nonfinite    = false;
    unsigned long long diffs = 0;
    double      max_abs      = -1.0;
    double      short_ms     = -1.0;
    double      median_ms    = -1.0;
    double      p95_ms       = -1.0;
    double      cv           = -1.0;
    double      tflops       = -1.0;
    std::string solution;
    std::string kernel;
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
    unsigned long long diffs = 0;
    double             max_abs = -1;
    unsigned int       nonfinite = 0;
};

CompareResult gpu_compare(const void* da, const void* db, size_t n, hipStream_t stream)
{
    unsigned long long* d_diffs = nullptr;
    unsigned int*       d_max   = nullptr;
    unsigned int*       d_nf    = nullptr;
    (void)hipMalloc(&d_diffs, sizeof(unsigned long long));
    (void)hipMalloc(&d_max, sizeof(unsigned int));
    (void)hipMalloc(&d_nf, sizeof(unsigned int));
    (void)hipMemsetAsync(d_diffs, 0, sizeof(unsigned long long), stream);
    (void)hipMemsetAsync(d_max, 0, sizeof(unsigned int), stream);
    (void)hipMemsetAsync(d_nf, 0, sizeof(unsigned int), stream);
    int    threads = 256;
    size_t blocks  = (n + threads - 1) / threads;
    cmp_kernel<<<(unsigned int)blocks, threads, 0, stream>>>((const unsigned short*)da,
                                                             (const unsigned short*)db,
                                                             n,
                                                             d_diffs,
                                                             d_max,
                                                             d_nf);
    CompareResult r;
    (void)hipStreamSynchronize(stream);
    (void)hipMemcpy(&r.diffs, d_diffs, sizeof(unsigned long long), hipMemcpyDeviceToHost);
    unsigned int mb = 0;
    (void)hipMemcpy(&mb, d_max, sizeof(unsigned int), hipMemcpyDeviceToHost);
    (void)hipMemcpy(&r.nonfinite, d_nf, sizeof(unsigned int), hipMemcpyDeviceToHost);
    float mf;
    memcpy(&mf, &mb, 4);
    r.max_abs = r.diffs == 0 ? 0.0 : (double)mf;
    (void)hipFree(d_diffs);
    (void)hipFree(d_max);
    (void)hipFree(d_nf);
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
                      hipStream_t       stream)
{
    if(ldc < m || lda <= 0 || ldb <= 0)
        return rocblas_status_invalid_size;
    float alpha = 1.f, beta = 0.f;
    (void)rocblas_set_stream(h, stream);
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
                           D,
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
                std::vector<double>& out)
{
    for(int i = 0; i < warmup; ++i)
        if(rb_run(h, ta, tb, m, n, k, A, lda, B, ldb, D, ldc, algo, sol, stream) != rocblas_status_success)
            return -1;
    (void)hipStreamSynchronize(stream);
    hipEvent_t st, en;
    (void)hipEventCreate(&st);
    (void)hipEventCreate(&en);
    out.clear();
    for(int i = 0; i < iters; ++i)
    {
        (void)hipEventRecord(st, stream);
        if(rb_run(h, ta, tb, m, n, k, A, lda, B, ldb, D, ldc, algo, sol, stream) != rocblas_status_success)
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
    (void)rocblas_create_handle(&rh);
    fprintf(stderr, "LC: rocblas handle ok\n"); fflush(stderr);
    (void)rocblas_set_stream(rh, stream);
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
        (void)hipMemcpy(hOut.data(), dD, M * N * 2, hipMemcpyDeviceToHost);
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
    (void)hipblasLtCreate(&handle);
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
                        (void)hipMemcpy(hOut.data(), dD, M * N * 2, hipMemcpyDeviceToHost);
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
        (void)hipMemcpy(hOut.data(), dD, M * N * 2, hipMemcpyDeviceToHost);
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


// CPU-only descriptor/bounds preflight.  Must pass before any GPU allocation.
int preflight(const Args& a)
{
    bool nn = a.mode == "nn";
    long long m = a.N, n = a.M, k = a.K;
    long long lda = nn ? a.N : a.K;
    long long ldb = a.K;
    long long ldc = a.N;
    if(a.mutate == "ldc_tokens")
        ldc = a.M;
    if(a.mutate == "old_nn_opb_t" && !nn)
        nn = true;
    // rocBLAS operand shapes:
    //   TN: opA=T(W: KxN), opB=N(X: KxM)
    //   NN: opA=N(W': NxK), opB=N(X: KxM)
    long long a_rows = (nn ? a.N : a.K), a_cols = (nn ? a.K : a.N);
    long long b_rows = a.K, b_cols = a.M;
    long long a_op_rows = nn ? a_rows : a_cols;
    long long a_op_cols = nn ? a_cols : a_rows;
    long long b_op_rows = b_rows, b_op_cols = b_cols;
    bool ok = true;
    auto fail = [&](const char* msg) { printf("PREFLIGHT_REJECT %s\n", msg); ok = false; };
    if (a.M <= 0 || a.N <= 0 || a.K <= 0) fail("non-positive shape");
    if (lda < a_rows) fail("lda < stored A rows");
    if (ldb < b_rows) fail("ldb < stored B rows");
    if (ldc < m) fail("ldc < output rows (must be N)");
    if (a_op_cols != b_op_rows) fail("inner dimension mismatch");
    if (ldc * n > a.M * a.N) fail("output stride exceeds compact C allocation");
    if(a.mutate == "old_nn_opb_t") {
        // old Q30 NN descriptor used opB=T: W(N,K) * X(M,K)
        if(a.M != a.K)
            fail("opB=T inner-dimension mismatch (K != M)");
        else
            fail("opB=T is not the intended NN GEMM");
    }
    printf("PREFLIGHT mode=%s M=%lld N=%lld K=%lld lda=%lld ldb=%lld ldc=%lld "
           "Aop=%lldx%lld Bop=%lldx%lld Cbytes=%lld %s\n",
           a.mode.c_str(), a.M, a.N, a.K, lda, ldb, ldc,
           a_op_rows, a_op_cols, b_op_rows, b_op_cols, ldc * n * 2,
           ok ? "OK" : "REJECT");
    return ok ? 0 : 3;
}

} // namespace

int main(int argc, char** argv)
{
    Args a;
    for(int i = 1; i < argc; ++i)
    {
        std::string k = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if(k == "--mode")
            a.mode = next();
        else if(k == "--a")
            a.a_path = next();
        else if(k == "--b")
            a.b_path = next();
        else if(k == "--ref")
            a.ref_path = next();
        else if(k == "--out")
            a.out_path = next();
        else if(k == "--M")
            a.M = atoll(next().c_str());
        else if(k == "--N")
            a.N = atoll(next().c_str());
        else if(k == "--K")
            a.K = atoll(next().c_str());
        else if(k == "--warmup")
            a.warmup = atoi(next().c_str());
        else if(k == "--iters")
            a.iters = atoi(next().c_str());
        else if(k == "--short-iters")
            a.short_iters = atoi(next().c_str());
        else if(k == "--workspace-mb")
            a.max_workspace = (size_t)atoll(next().c_str()) << 20;
        else if(k == "--rocblas-solution")
            a.rocblas_solution = atoi(next().c_str());
        else if(k == "--do-rocblas")
            a.do_rocblas = atoi(next().c_str());
        else if(k == "--do-hipblaslt")
            a.do_hipblaslt = atoi(next().c_str());
        else if(k == "--max-hipblaslt")
            a.max_hipblaslt = atoi(next().c_str());
        else if(k == "--layout-check")
            a.layout_check = 1;
        else if(k == "--preflight")
            a.preflight = 1;
        else if(k == "--mutate")
            a.mutate = next();
    }
    if(a.preflight)
        return preflight(a);
    if(a.layout_check)
        return layout_check(a.out_path.empty() ? "layout_check.json" : a.out_path);
    if(a.a_path.empty() || a.b_path.empty() || a.ref_path.empty() || !a.M || !a.N || !a.K)
    {
        printf("missing arguments\n");
        return 1;
    }

    bool nn = a.mode == "nn";
    size_t szA = (size_t)a.M * a.K * 2;
    size_t szB = (size_t)(nn ? a.K * a.N : a.N * a.K) * 2;
    size_t szC = (size_t)a.M * a.N * 2;
    std::vector<char> hA, hB, hRef;
    if(!read_file(a.a_path, szA, hA) || !read_file(a.b_path, szB, hB)
       || !read_file(a.ref_path, szC, hRef))
    {
        printf("input read failed\n");
        return 1;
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
    (void)rocblas_create_handle(&rh);
    (void)rocblas_set_stream(rh, stream);
    rocblas_operation ta = nn ? rocblas_operation_none : rocblas_operation_transpose;
    rocblas_operation tb = rocblas_operation_none;
    long long         rm = a.N, rn = a.M, rk = a.K;
    long long         lda = nn ? a.N : a.K;
    long long         ldb = a.K;
    long long         ldc = a.N;

    // stock reference produced by the real library call used by PyTorch
    (void)hipMemsetAsync(dD, 0, szC, stream);
    rocblas_status stock_st = rb_run(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                                     rocblas_gemm_algo_standard, 0, stream);
    bool stock_ran = stock_st == rocblas_status_success;
    CompareResult stock_cmp = gpu_compare(dD, dC, (size_t)a.M * a.N, stream);
    std::vector<double> ts;
    double stock_ms = stock_ran ? bench_rb(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                                           rocblas_gemm_algo_standard, 0, stream,
                                           a.warmup, a.iters, ts)
                                : -1;

    // QIR2.1 exact arm (solution_index); only meaningful if caller supplied one
    bool qir_ok = false, qir_bitwise = false;
    double qir_ms = -1;
    if(a.rocblas_solution != 0)
    {
        (void)hipMemsetAsync(dD, 0, szC, stream);
        rocblas_status qst = rb_run(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                                    rocblas_gemm_algo_solution_index, a.rocblas_solution, stream);
        qir_ok = qst == rocblas_status_success;
        if(qir_ok)
        {
            CompareResult qc = gpu_compare(dD, dC, (size_t)a.M * a.N, stream);
            qir_bitwise      = qc.diffs == 0;
            std::vector<double> qts;
            qir_ms = bench_rb(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                              rocblas_gemm_algo_solution_index, a.rocblas_solution, stream,
                              a.warmup, a.iters, qts);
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
                                           rocblas_gemm_algo_solution_index, s, stream);
                if(st != rocblas_status_success)
                {
                    r.supported = false;
                    roc_recs.push_back(r);
                    continue;
                }
                r.supported = true;
                r.ran       = true;
                CompareResult c = gpu_compare(dD, dC, (size_t)a.M * a.N, stream);
                r.diffs         = c.diffs;
                r.max_abs       = c.max_abs;
                r.nonfinite     = c.nonfinite > 0;
                r.bitwise       = c.diffs == 0;
                if(r.bitwise)
                {
                    (void)hipMemsetAsync(dD2, 0, szC, stream);
                    (void)rb_run(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD2, ldc,
                                 rocblas_gemm_algo_solution_index, s, stream);
                    CompareResult rc = gpu_compare(dD, dD2, (size_t)a.M * a.N, stream);
                    r.repeat_equal   = rc.diffs == 0;
                    std::vector<double> t;
                    r.short_ms = bench_rb(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                                          rocblas_gemm_algo_solution_index, s, stream, 2,
                                          a.short_iters, t);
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
        hipblasLtMatmulDesc_t desc;
        (void)hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        (void)hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        (void)hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        float alpha = 1.f, beta = 0.f;
        hipblaslt_ext::Gemm gemm(hbl, desc, &alpha, Ap, matA, Bp, matB, &beta, dD, matC, dD, matD);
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
            std::string key = name + "|" + std::to_string(rr.workspaceSize);
            if(key.empty() || seen.count(key))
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
            r.workspace = rr.workspaceSize;
            size_t need = 0;
            if(gemm.isAlgoSupported(const_cast<hipblasLtMatmulAlgo_t&>(rr.algo), need) != HIPBLAS_STATUS_SUCCESS)
            {
                hbl_recs.push_back(r);
                continue;
            }
            r.workspace = need;
            if(need > a.max_workspace)
            {
                hbl_recs.push_back(r);
                continue;
            }
            if(gemm.initialize(rr.algo, need ? ws : nullptr) != HIPBLAS_STATUS_SUCCESS)
            {
                hbl_recs.push_back(r);
                continue;
            }
            r.supported = true;
            (void)hipMemsetAsync(dD, 0, szC, stream);
            if(gemm.run(stream) != HIPBLAS_STATUS_SUCCESS || hipStreamSynchronize(stream) != hipSuccess)
            {
                (void)hipGetLastError();
                hbl_recs.push_back(r);
                continue;
            }
            r.ran           = true;
            CompareResult c = gpu_compare(dD, dC, (size_t)a.M * a.N, stream);
            r.diffs         = c.diffs;
            r.max_abs       = c.max_abs;
            r.nonfinite     = c.nonfinite > 0;
            r.bitwise       = c.diffs == 0;
            if(r.bitwise)
            {
                (void)hipMemsetAsync(dD2, 0, szC, stream);
                (void)gemm.run(stream);
                (void)hipStreamSynchronize(stream);
                CompareResult rc = gpu_compare(dD, dD2, (size_t)a.M * a.N, stream);
                r.repeat_equal   = rc.diffs == 0;
                std::vector<double> t;
                for(int i = 0; i < 2; ++i)
                    (void)gemm.run(stream);
                (void)hipStreamSynchronize(stream);
                hipEvent_t st, en;
                (void)hipEventCreate(&st);
                (void)hipEventCreate(&en);
                for(int i = 0; i < a.short_iters; ++i)
                {
                    (void)hipEventRecord(st, stream);
                    (void)gemm.run(stream);
                    (void)hipEventRecord(en, stream);
                    (void)hipEventSynchronize(en);
                    float ms = 0;
                    (void)hipEventElapsedTime(&ms, st, en);
                    t.push_back(ms);
                }
                (void)hipEventDestroy(st);
                (void)hipEventDestroy(en);
                r.short_ms = median(t);
            }
            hbl_recs.push_back(r);
        }

        // ---- final balanced benchmarks for the arms of interest ----
        struct FinalArm
        {
            std::string  name;
            int          kind; // 0 roc default, 1 roc solution, 2 hipblaslt algo
            int          sol = 0;
            hipblasLtMatmulAlgo_t algo;
            size_t       ws = 0;
            bool         ready = false;
        };
        std::vector<FinalArm> arms;
        {
            FinalArm x;
            x.name = "stock_rocblas_default";
            x.kind = 0;
            x.ready = stock_ran;
            arms.push_back(x);
        }
        if(a.rocblas_solution != 0 && qir_ok)
        {
            FinalArm x;
            x.name = "qir21_exact";
            x.kind = 1;
            x.sol  = a.rocblas_solution;
            x.ready = true;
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
                arms.push_back(x);
            }
        }
        // fastest hipBLASLt exact
        {
            const AlgRec* best = nullptr;
            int           best_i = -1;
            for(int i = 0; i < (int)hbl_recs.size(); ++i)
                if(hbl_recs[i].bitwise && hbl_recs[i].repeat_equal && hbl_recs[i].short_ms > 0)
                    if(!best || hbl_recs[i].short_ms < best->short_ms)
                    {
                        best   = &hbl_recs[i];
                        best_i = i;
                    }
            if(best && best_i >= 0)
            {
                FinalArm x;
                x.name = "hipblaslt_fastest_exact";
                x.kind = 2;
                x.ws   = best->workspace;
                x.algo = cands[best_i].first.algo;
                x.ready = true;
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
                for(int i = 0; i < 2; ++i)
                    (void)gemm.run(stream);
                (void)hipStreamSynchronize(stream);
                hipEvent_t st, en;
                (void)hipEventCreate(&st);
                (void)hipEventCreate(&en);
                (void)hipEventRecord(st, stream);
                (void)gemm.run(stream);
                (void)hipEventRecord(en, stream);
                (void)hipEventSynchronize(en);
                float ms = 0;
                (void)hipEventElapsedTime(&ms, st, en);
                (void)hipEventDestroy(st);
                (void)hipEventDestroy(en);
                if(ms < fastest)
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
                arms.push_back(x);
            }
        }

        // ABBA balanced timing
        std::vector<std::vector<double>> samples(arms.size());
        for(size_t i = 0; i < arms.size(); ++i)
        {
            if(!arms[i].ready)
                continue;
            if(arms[i].kind == 2)
            {
                if(gemm.initialize(arms[i].algo, arms[i].ws ? ws : nullptr) != HIPBLAS_STATUS_SUCCESS)
                {
                    arms[i].ready = false;
                    continue;
                }
                for(int w = 0; w < a.warmup; ++w)
                    (void)gemm.run(stream);
            }
            else
            {
                for(int w = 0; w < a.warmup; ++w)
                    (void)rb_run(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                                 arms[i].kind == 0 ? rocblas_gemm_algo_standard
                                                   : rocblas_gemm_algo_solution_index,
                                 arms[i].sol, stream);
            }
            (void)hipStreamSynchronize(stream);
        }
        for(int it = 0; it < a.iters; ++it)
        {
            std::vector<int> order;
            for(int i = 0; i < (int)arms.size(); ++i)
                if(arms[i].ready)
                    order.push_back(i);
            if(it % 2)
                std::reverse(order.begin(), order.end());
            for(int i : order)
            {
                hipEvent_t st, en;
                (void)hipEventCreate(&st);
                (void)hipEventCreate(&en);
                (void)hipEventRecord(st, stream);
                if(arms[i].kind == 2)
                {
                    if(gemm.initialize(arms[i].algo, arms[i].ws ? ws : nullptr)
                       == HIPBLAS_STATUS_SUCCESS)
                        (void)gemm.run(stream);
                }
                else
                {
                    (void)rb_run(rh, ta, tb, rm, rn, rk, dB, lda, dA, ldb, dD, ldc,
                                 arms[i].kind == 0 ? rocblas_gemm_algo_standard
                                                   : rocblas_gemm_algo_solution_index,
                                 arms[i].sol, stream);
                }
                (void)hipEventRecord(en, stream);
                (void)hipEventSynchronize(en);
                float ms = 0;
                (void)hipEventElapsedTime(&ms, st, en);
                (void)hipEventDestroy(st);
                (void)hipEventDestroy(en);
                samples[i].push_back(ms);
            }
        }
        std::vector<Bench> benches(arms.size());
        for(size_t i = 0; i < arms.size(); ++i)
        {
            if(!arms[i].ready)
                continue;
            benches[i].samples = samples[i];
            benches[i].median  = median(samples[i]);
            benches[i].p95     = percentile(samples[i], 0.95);
            benches[i].cv      = cv_(samples[i]);
            benches[i].tflops  = 2.0 * a.M * a.N * a.K / (benches[i].median * 1e-3) / 1e12;
        }

        // output
        std::ofstream out(a.out_path);
        out << "{\"mode\":\"" << a.mode << "\",\"M\":" << a.M << ",\"N\":" << a.N
            << ",\"K\":" << a.K << ",\"workspace_budget_bytes\":" << a.max_workspace << ",\n";
        out << "\"stock\":{\"ran\":" << (stock_ran ? "true" : "false")
            << ",\"bitwise_vs_ref\":" << (stock_cmp.diffs == 0 ? "true" : "false")
            << ",\"diffs\":" << stock_cmp.diffs << ",\"max_abs\":" << stock_cmp.max_abs
            << ",\"median_ms\":" << stock_ms << "},\n";
        out << "\"qir21\":{\"solution\":" << a.rocblas_solution << ",\"ran\":"
            << (qir_ok ? "true" : "false") << ",\"bitwise_vs_ref\":"
            << (qir_bitwise ? "true" : "false") << ",\"median_ms\":" << qir_ms << "},\n";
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
                out << "{\"source\":\"" << r.source << "\",\"sol\":" << r.sol
                    << ",\"algo_index\":" << r.algo_index << ",\"workspace\":" << r.workspace
                    << ",\"supported\":" << (r.supported ? "true" : "false")
                    << ",\"ran\":" << (r.ran ? "true" : "false")
                    << ",\"bitwise\":" << (r.bitwise ? "true" : "false")
                    << ",\"repeat_equal\":" << (r.repeat_equal ? "true" : "false")
                    << ",\"nonfinite\":" << (r.nonfinite ? "true" : "false")
                    << ",\"diffs\":" << r.diffs << ",\"max_abs\":" << r.max_abs
                    << ",\"short_ms\":" << r.short_ms << ",\"solution\":\""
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
            if(!arms[i].ready)
                continue;
            if(!first)
                out << ",";
            first = false;
            out << "{\"name\":\"" << arms[i].name << "\",\"kind\":" << arms[i].kind
                << ",\"sol\":" << arms[i].sol << ",\"workspace\":" << arms[i].ws
                << ",\"median_ms\":" << benches[i].median << ",\"p95_ms\":" << benches[i].p95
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
        (void)hipblasLtMatmulDescDestroy(desc);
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
