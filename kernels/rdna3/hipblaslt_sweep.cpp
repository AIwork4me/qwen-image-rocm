// QIR-KERNEL-1.0 hipBLASLt algorithm sweep for Qwen-Image 2.1 GEMM shapes.
//
// Computes C[M,N] = A[M,K] * B[N,K]^T with row-major A/B/C (the F.linear(TN)
// layout used by the model). hipBLASLt is column-major, so we compute the
// equivalent C^T = B * A^T:
//   opA=T on B (stored N,K -> column-major K x N)
//   opB=N on A (stored M,K -> column-major K x M)
//   C  stored as column-major N x M = row-major M x N
//
// Build:
//   hipcc -O3 -std=c++17 hipblaslt_sweep.cpp -lhipblaslt -o hipblaslt_sweep
// BF16: ./hipblaslt_sweep bf16 M N K [nalgos] [iters]
// INT8: ./hipblaslt_sweep int8 M N K [nalgos] [iters]   (int32 output)
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { auto _s=(x); if(_s!=HIPBLAS_STATUS_SUCCESS){ \
  printf("FAIL %s -> %d at line %d\n", #x, (int)_s, __LINE__); return 1;} } while(0)
#define HIPCK(x) do { auto _s=(x); if(_s!=hipSuccess){ \
  printf("HIP FAIL %s -> %d at line %d\n", #x, (int)_s, __LINE__); return 1;} } while(0)

__global__ void fill_i8(signed char* p, size_t n, int v) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = (signed char)((i * 131 + v) % 7 - 3);
}
__global__ void fill_bf16(unsigned short* p, size_t n, int v) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = (unsigned short)(0x3c00 + ((i + v) % 17));
}

static float bench(hipblaslt_ext::Gemm& gemm, hipStream_t stream, int warmup,
                   int iters, hipEvent_t start, hipEvent_t stop, bool* ok) {
    *ok = true;
    for (int i = 0; i < warmup; ++i)
        if (gemm.run(stream) != HIPBLAS_STATUS_SUCCESS) { *ok = false; return -1.f; }
    if (hipStreamSynchronize(stream) != hipSuccess) { *ok = false; return -1.f; }
    std::vector<float> ts;
    for (int i = 0; i < iters; ++i) {
        hipEventRecord(start, stream);
        if (gemm.run(stream) != HIPBLAS_STATUS_SUCCESS) { *ok = false; return -1.f; }
        hipEventRecord(stop, stream);
        if (hipEventSynchronize(stop) != hipSuccess) { *ok = false; return -1.f; }
        float ms = 0.f;
        hipEventElapsedTime(&ms, start, stop);
        ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

int main(int argc, char** argv) {
    if (argc < 5) {
        printf("usage: %s bf16|int8 M N K [nalgos] [iters]\n", argv[0]);
        return 1;
    }
    bool int8 = std::string(argv[1]) == "int8";
    int64_t M = atoll(argv[2]), N = atoll(argv[3]), K = atoll(argv[4]);
    int nalgos = argc > 5 ? atoi(argv[5]) : 32;
    int iters = argc > 6 ? atoi(argv[6]) : 20;
    int warmup = 5;

    hipStream_t stream;
    HIPCK(hipStreamCreate(&stream));
    hipblasLtHandle_t handle;
    CK(hipblasLtCreate(&handle));
    hipblaslt_ext::GemmPreference pref;
    pref.setMaxWorkspaceBytes(512ull << 20);

    void *A = nullptr, *B = nullptr, *C = nullptr, *D = nullptr, *ws = nullptr;
    size_t esz = int8 ? 1 : 2;
    size_t osz = int8 ? 4 : 2;
    size_t szA = (size_t)M * K * esz, szB = (size_t)N * K * esz, szC = (size_t)M * N * osz;
    HIPCK(hipMalloc(&A, szA)); HIPCK(hipMalloc(&B, szB));
    HIPCK(hipMalloc(&C, szC)); HIPCK(hipMalloc(&D, szC));
    HIPCK(hipMalloc(&ws, 512ull << 20));
    if (int8) {
        fill_i8<<<(szA + 255) / 256, 256>>>((signed char*)A, szA, 3);
        fill_i8<<<(szB + 255) / 256, 256>>>((signed char*)B, szB, 5);
        HIPCK(hipMemset(C, 0, szC));
    } else {
        fill_bf16<<<(szA / 2 + 255) / 256, 256>>>((unsigned short*)A, szA / 2, 3);
        fill_bf16<<<(szB / 2 + 255) / 256, 256>>>((unsigned short*)B, szB / 2, 5);
        HIPCK(hipMemset(C, 0, szC));
    }
    HIPCK(hipDeviceSynchronize());

    hipDataType ta = int8 ? HIP_R_8I : HIP_R_16BF;
    hipDataType tc = int8 ? HIP_R_32I : HIP_R_16BF;
    hipblasComputeType_t comp = int8 ? HIPBLAS_COMPUTE_32I : HIPBLAS_COMPUTE_32F;
    hipDataType alpha_type = int8 ? HIP_R_32I : HIP_R_32F;

    hipblasLtMatrixLayout_t matA, matB, matC, matD;
    // B (weight) row-major N x K == column-major K x N; opA=T -> logical N x K
    CK(hipblasLtMatrixLayoutCreate(&matA, ta, K, N, K));
    // A (activation) row-major M x K == column-major K x M; opB=N
    CK(hipblasLtMatrixLayoutCreate(&matB, ta, K, M, K));
    // C^T is N x M column-major == M x N row-major
    CK(hipblasLtMatrixLayoutCreate(&matC, tc, N, M, N));
    CK(hipblasLtMatrixLayoutCreate(&matD, tc, N, M, N));
    hipblasLtMatmulDesc_t desc;
    CK(hipblasLtMatmulDescCreate(&desc, comp, alpha_type));
    hipblasOperation_t opN = HIPBLAS_OP_N, opT = HIPBLAS_OP_T;
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    int alpha = 1, beta = 0;
    float alphaf = 1.f, betaf = 0.f;

    hipblaslt_ext::Gemm gemm(handle, desc,
                             int8 ? (const void*)&alpha : (const void*)&alphaf,
                             B, matA, A, matB,
                             int8 ? (const void*)&beta : (const void*)&betaf,
                             C, matC, D, matD);
    std::vector<hipblasLtMatmulHeuristicResult_t> results;
    auto st = gemm.algoGetHeuristic(nalgos, pref, results);
    if (st != HIPBLAS_STATUS_SUCCESS) {
        printf("algoGetHeuristic failed %d\n", (int)st);
        return 1;
    }
    hipEvent_t start, stop;
    HIPCK(hipEventCreate(&start)); HIPCK(hipEventCreate(&stop));
    double flops = 2.0 * M * N * K;
    printf("dtype=%s shape M=%lld N=%lld K=%lld algorithms=%zu\n",
           int8 ? "int8" : "bf16", (long long)M, (long long)N, (long long)K, results.size());
    int best = -1; float best_ms = 1e30f;
    for (size_t i = 0; i < results.size(); ++i) {
        auto& r = results[i];
        size_t need = r.workspaceSize;
        if (need > (512ull << 20)) { printf("algo %2zu needs ws %zu (skip)\n", i, need); continue; }
        auto ist = gemm.initialize(r.algo, ws);
        if (ist != HIPBLAS_STATUS_SUCCESS) { printf("algo %2zu init fail %d\n", i, (int)ist); continue; }
        bool ok = true;
        float ms = bench(gemm, stream, warmup, iters, start, stop, &ok);
        if (!ok) { printf("algo %2zu runtime failure (skip)\n", i); continue; }
        if (ms < best_ms) { best_ms = ms; best = (int)i; }
        printf("algo %2zu ws=%8zu  median=%8.3f ms  %7.1f TFLOPS\n",
               i, need, ms, flops / (ms * 1e-3) / 1e12);
    }
    if (best >= 0)
        printf("BEST algo=%d median=%.3f ms %.1f TFLOPS\n", best, best_ms,
               flops / (best_ms * 1e-3) / 1e12);

    // Numeric layout check on a small independent problem: C_rm = A_rm * B_rm^T
    {
        const int cm = 7, cn = 5, ck = 3;
        std::vector<float> hA(cm * ck), hB(cn * ck), hC(cm * cn, 0.f), ref(cm * cn, 0.f);
        for (int i = 0; i < cm * ck; ++i) hA[i] = ((i * 37) % 19 - 9) / 8.f;
        for (int i = 0; i < cn * ck; ++i) hB[i] = ((i * 53) % 23 - 11) / 8.f;
        for (int m = 0; m < cm; ++m)
            for (int n = 0; n < cn; ++n) {
                float acc = 0.f;
                for (int k = 0; k < ck; ++k) acc += hA[m * ck + k] * hB[n * ck + k];
                ref[m * cn + n] = acc;
            }
        void *cA, *cB, *cC; hipMalloc(&cA, cm * ck * 2); hipMalloc(&cB, cn * ck * 2);
        hipMalloc(&cC, cm * cn * 2);
        hipMemcpy(cA, hA.data(), cm * ck * 2, hipMemcpyHostToDevice);
        hipMemcpy(cB, hB.data(), cn * ck * 2, hipMemcpyHostToDevice);
        hipMemset(cC, 0, cm * cn * 2);
        hipblasLtMatrixLayout_t a, b, c, d;
        hipblasLtMatrixLayoutCreate(&a, HIP_R_16BF, ck, cn, ck);
        hipblasLtMatrixLayoutCreate(&b, HIP_R_16BF, ck, cm, ck);
        hipblasLtMatrixLayoutCreate(&c, HIP_R_16BF, cn, cm, cn);
        hipblasLtMatrixLayoutCreate(&d, HIP_R_16BF, cn, cm, cn);
        hipblasLtMatmulDesc_t dd; hipblasLtMatmulDescCreate(&dd, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        hipblasLtMatmulDescSetAttribute(dd, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        hipblasLtMatmulDescSetAttribute(dd, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        // convert hA/hB to bf16 host storage
        std::vector<unsigned short> qA(cm * ck), qB(cn * ck);
        for (int i = 0; i < cm * ck; ++i) { float x = hA[i]; unsigned u; memcpy(&u, &x, 4);
            qA[i] = (unsigned short)((u >> 16) + ((u >> 15) & 1)); }
        for (int i = 0; i < cn * ck; ++i) { float x = hB[i]; unsigned u; memcpy(&u, &x, 4);
            qB[i] = (unsigned short)((u >> 16) + ((u >> 15) & 1)); }
        // recompute reference from the rounded bf16 values
        std::vector<float> rA(cm * ck), rB(cn * ck);
        for (int i = 0; i < cm * ck; ++i) { unsigned u = (unsigned)qA[i] << 16; memcpy(&rA[i], &u, 4); }
        for (int i = 0; i < cn * ck; ++i) { unsigned u = (unsigned)qB[i] << 16; memcpy(&rB[i], &u, 4); }
        for (int m = 0; m < cm; ++m) for (int n = 0; n < cn; ++n) {
            float acc = 0.f; for (int k = 0; k < ck; ++k) acc += rA[m*ck+k] * rB[n*ck+k];
            ref[m*cn+n] = acc;
        }
        hipMemcpy(cA, qA.data(), cm*ck*2, hipMemcpyHostToDevice);
        hipMemcpy(cB, qB.data(), cn*ck*2, hipMemcpyHostToDevice);
        hipMemcpy(cC, hC.data(), cm*cn*2, hipMemcpyHostToDevice);
        hipblaslt_ext::Gemm g2(handle, dd, &alphaf, cB, a, cA, b, &betaf, cC, c, cC, d);
        std::vector<hipblasLtMatmulHeuristicResult_t> r2;
        hipblasLtMatrixLayout_t tmp;
        (void)tmp;
        if (g2.algoGetHeuristic(1, pref, r2) == HIPBLAS_STATUS_SUCCESS && !r2.empty()) {
            g2.initialize(r2[0].algo, ws);
            g2.run(stream);
            hipStreamSynchronize(stream);
            // cC is bf16; the QIR-1.0 check decoded it as float, which invalidated every sweep result.
            std::vector<unsigned short> hCb(cm*cn); hipMemcpy(hCb.data(), cC, cm*cn*2, hipMemcpyDeviceToHost);
            for (int i = 0; i < cm*cn; ++i) { unsigned v = (unsigned)hCb[i] << 16; memcpy(&hC[i], &v, 4); }
            // col-major N x M with ld=N is C_rm[M,N] in raw memory; compare linearly.
            float maxerr = 0.f;
            for (int i = 0; i < cm*cn; ++i) maxerr = std::max(maxerr, std::fabs(hC[i]-ref[i]));
            float neg = 0.f;
            for (int m = 0; m < cm; ++m) for (int n = 0; n < cn; ++n)
                neg = std::max(neg, std::fabs(hC[m*cn+n]-ref[n*cm+m]));
            printf("LAYOUT_CHECK max_abs_err=%.6f transpose_control=%.6f (%dx%dx%d BF16)\n",
                   maxerr, neg, cm, cn, ck);
            if (maxerr > 0.05f || neg <= 0.05f) { printf("LAYOUT_CHECK FAIL\n"); return 2; }
            printf("LAYOUT_CHECK PASS\n");
        } else {
            printf("LAYOUT_CHECK heuristic failed\n");
        }
        hipFree(cA); hipFree(cB); hipFree(cC);
    }
    return 0;
}
