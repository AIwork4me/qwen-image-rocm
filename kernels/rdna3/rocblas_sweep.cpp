// QIR-KERNEL-1.0 rocBLAS solution sweep for C_rm[M,N] = A_rm[M,K] * B_rm[N,K]^T.
// rocBLAS is column-major; compute C^T = B * A^T with transA=T, transB=N.
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocblas/internal/rocblas-beta.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define RCK(x) do { auto _s=(x); if(_s!=rocblas_status_success){ \
  printf("ROCBLAS FAIL %s -> %d at line %d\n", #x, (int)_s, __LINE__); return 1;} } while(0)
#define HIPCK(x) do { auto _s=(x); if(_s!=hipSuccess){ \
  printf("HIP FAIL %s -> %d at line %d\n", #x, (int)_s, __LINE__); return 1;} } while(0)

__global__ void fill_bf16(unsigned short* p, size_t n, int seed) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = (unsigned short)(0x3c00 + ((i * 7 + seed) % 13));
}
__global__ void fill_i8(signed char* p, size_t n, int seed) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = (signed char)((int)((i * 13 + seed) % 9) - 4);
}

static float bench(rocblas_handle h, rocblas_operation ta, rocblas_operation tb,
                   int m, int n, int k, const void* alpha, const void* B, int ldb,
                   const void* A, int lda, const void* beta, void* C, int ldc,
                   rocblas_datatype in_t, rocblas_datatype out_t,
                   rocblas_datatype comp_t, rocblas_int sol,
                   hipStream_t stream, int warmup, int iters,
                   hipEvent_t start, hipEvent_t stop, bool* ok) {
    *ok = true;
    auto call = [&]() {
        return rocblas_gemm_ex(h, ta, tb, m, n, k, alpha, B, in_t, ldb, A, in_t, lda,
                               beta, C, out_t, ldc, C, out_t, ldc,
                               comp_t, rocblas_gemm_algo_solution_index, sol, 0);
    };
    for (int i = 0; i < warmup; ++i) if (call() != rocblas_status_success) { *ok=false; return -1.f; }
    if (hipStreamSynchronize(stream) != hipSuccess) { *ok=false; return -1.f; }
    std::vector<float> ts;
    for (int i = 0; i < iters; ++i) {
        hipEventRecord(start, stream);
        if (call() != rocblas_status_success) { *ok=false; return -1.f; }
        hipEventRecord(stop, stream);
        if (hipEventSynchronize(stop) != hipSuccess) { *ok=false; return -1.f; }
        float ms = 0; hipEventElapsedTime(&ms, start, stop); ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end()); return ts[ts.size()/2];
}

int main(int argc, char** argv) {
    if (argc < 5) { printf("usage: %s bf16|int8 M N K [iters]\n", argv[0]); return 1; }
    bool i8 = std::string(argv[1]) == "int8";
    int M = atoi(argv[2]), N = atoi(argv[3]), K = atoi(argv[4]);
    int iters = argc > 5 ? atoi(argv[5]) : 20;
    rocblas_handle h; RCK(rocblas_create_handle(&h));
    hipStream_t stream; HIPCK(hipStreamCreate(&stream));
    RCK(rocblas_set_stream(h, stream));
    size_t esz = i8 ? 1 : 2, osz = i8 ? 4 : 2;
    void *A, *B, *C; HIPCK(hipMalloc(&A, (size_t)M*K*esz)); HIPCK(hipMalloc(&B, (size_t)N*K*esz)); HIPCK(hipMalloc(&C, (size_t)M*N*osz));
    if (i8) {
        fill_i8<<<((size_t)M*K+255)/256,256>>>((signed char*)A, (size_t)M*K, 1);
        fill_i8<<<((size_t)N*K+255)/256,256>>>((signed char*)B, (size_t)N*K, 2);
        HIPCK(hipMemset(C, 0, (size_t)M*N*4));
    } else {
        fill_bf16<<<((size_t)M*K/2+255)/256,256>>>((unsigned short*)A, (size_t)M*K/2, 1);
        fill_bf16<<<((size_t)N*K/2+255)/256,256>>>((unsigned short*)B, (size_t)N*K/2, 2);
        HIPCK(hipMemset(C, 0, (size_t)M*N*2));
    }
    HIPCK(hipDeviceSynchronize());
    rocblas_datatype in_t = i8 ? rocblas_datatype_i8_r : rocblas_datatype_bf16_r;
    rocblas_datatype out_t = i8 ? rocblas_datatype_i32_r : rocblas_datatype_bf16_r;
    rocblas_datatype comp_t = i8 ? rocblas_datatype_i32_r : rocblas_datatype_f32_r;
    int alpha_i = 1, beta_i = 0; float alpha_f = 1.f, beta_f = 0.f;
    const void* alpha = i8 ? (const void*)&alpha_i : (const void*)&alpha_f;
    const void* beta = i8 ? (const void*)&beta_i : (const void*)&beta_f;
    // problem: m=N, n=M, k=K ; A operand = B(weight) [N,K] row-major -> col-major KxN, transA=T; lda=K
    // B operand = A(act) [M,K] row-major -> col-major KxM, transB=N; ldb=K
    // C: N x M col-major = M x N row-major, ldc=N
    int rm = N, rn = M, rk = K;
    rocblas_int list_size = 0;
    RCK(rocblas_gemm_ex_get_solutions(h, rocblas_operation_transpose, rocblas_operation_none,
        rm, rn, rk, alpha, B, in_t, K, A, in_t, K, beta, C, out_t, N, C, out_t, N,
        comp_t, rocblas_gemm_algo_standard, 0, nullptr, &list_size));
    printf("dtype=%s shape M=%d N=%d K=%d solutions=%d\n", i8?"int8":"bf16", M, N, K, list_size);
    std::vector<rocblas_int> sols(list_size);
    RCK(rocblas_gemm_ex_get_solutions(h, rocblas_operation_transpose, rocblas_operation_none,
        rm, rn, rk, alpha, B, in_t, K, A, in_t, K, beta, C, out_t, N, C, out_t, N,
        comp_t, rocblas_gemm_algo_standard, 0, sols.data(), &list_size));
    hipEvent_t start, stop; HIPCK(hipEventCreate(&start)); HIPCK(hipEventCreate(&stop));
    double flops = 2.0 * M * N * K;
    int best = -1; float best_ms = 1e30f;
    for (int s : sols) {
        bool ok = true;
        float ms = bench(h, rocblas_operation_transpose, rocblas_operation_none, rm, rn, rk,
                         alpha, B, K, A, K, beta, C, N, in_t, out_t, comp_t, s,
                         stream, 5, iters, start, stop, &ok);
        if (!ok) { printf("sol %5d runtime failure\n", s); continue; }
        if (ms < best_ms) { best_ms = ms; best = s; }
        printf("sol %5d  median=%8.3f ms  %7.1f TFLOPS\n", s, ms, flops/(ms*1e-3)/1e12);
    }
    if (best >= 0) printf("BEST sol=%d median=%.3f ms %.1f TFLOPS\n", best, best_ms, flops/(best_ms*1e-3)/1e12);
    // layout/numeric check
    {
        int cm=8, cn=5, ck=7;
        std::vector<float> ha(cm*ck), hb(cn*ck); std::vector<unsigned short> qa(cm*ck), qb(cn*ck);
        for (int i=0;i<cm*ck;i++) { float x=((i*37)%19-9)/8.f; unsigned u; memcpy(&u,&x,4); qa[i]=(u>>16)+((u>>15)&1); unsigned v=(unsigned)qa[i]<<16; memcpy(&ha[i],&v,4); }
        for (int i=0;i<cn*ck;i++) { float x=((i*53)%23-11)/8.f; unsigned u; memcpy(&u,&x,4); qb[i]=(u>>16)+((u>>15)&1); unsigned v=(unsigned)qb[i]<<16; memcpy(&hb[i],&v,4); }
        std::vector<float> ref(cm*cn); for(int m=0;m<cm;m++)for(int n=0;n<cn;n++){float a=0;for(int k=0;k<ck;k++)a+=ha[m*ck+k]*hb[n*ck+k];ref[m*cn+n]=a;}
        void *ca,*cb,*cc; hipMalloc(&ca,cm*ck*2);hipMalloc(&cb,cn*ck*2);hipMalloc(&cc,cm*cn*2);
        hipMemcpy(ca,qa.data(),cm*ck*2,hipMemcpyHostToDevice);hipMemcpy(cb,qb.data(),cn*ck*2,hipMemcpyHostToDevice);hipMemset(cc,0,cm*cn*2);
        int one = 1; float zero = 0.f;
        auto st = rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none,
            cn, cm, ck, &alpha_f, cb, rocblas_datatype_bf16_r, ck, ca, rocblas_datatype_bf16_r, ck,
            &zero, cc, rocblas_datatype_bf16_r, cn, cc, rocblas_datatype_bf16_r, cn,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        hipStreamSynchronize(stream);
        // cc holds bf16 values; decoding them as float was the QIR-1.0 layout-check bug.
        std::vector<unsigned short> gotb(cm*cn); hipMemcpy(gotb.data(), cc, cm*cn*2, hipMemcpyDeviceToHost);
        std::vector<float> got(cm*cn); for(int i=0;i<cm*cn;i++){unsigned v=(unsigned)gotb[i]<<16; memcpy(&got[i],&v,4);}
        auto err=[&](const std::vector<float>& r){float e=0;for(int i=0;i<cm*cn;i++)e=std::max(e,std::fabs(got[i]-r[i]));return e;};
        // Column-major C' has m'=N rows, n'=M cols, ld=N, so its raw memory is
        // exactly C_rm[M,N] row-major: got[m*N+n] == C[m,n]. Compare linearly.
        float e_rm=err(ref);
        // Negative control: the transpose must not match.
        std::vector<float> refT(cm*cn); for(int m=0;m<cm;m++)for(int n=0;n<cn;n++)refT[m*cn+n]=ref[n*cm+m];
        float e_neg=err(refT);
        printf("LAYOUT_CHECK status=%d err_C_eq_A_Bt=%.6f err_transpose_control=%.6f\n",(int)st,e_rm,e_neg);
        if (e_rm > 0.05f || e_neg <= 0.05f) { printf("LAYOUT_CHECK FAIL\n"); return 2; }
        printf("LAYOUT_CHECK PASS\n");
        (void)one;
    }
    return 0;
}
