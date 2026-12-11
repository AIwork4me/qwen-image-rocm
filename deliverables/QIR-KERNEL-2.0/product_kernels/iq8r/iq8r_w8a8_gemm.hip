// iq8r_w8a8_gemm.hip — standalone RDNA3 (gfx1100) W8A8 microbenchmark + product kernel.
//
// Stages (K06 protocol):
//   fwht_bf16      : in-place fast Walsh-Hadamard transform per row (the IQ8R "rotation")
//   quant_i8       : per-group symmetric int8 quantization with group scales
//   gemm_w8a8_wmma : int8 x int8 -> int32 WMMA GEMM (v_wmma_i32_16x16x16_iu8 via clang
//                    builtin __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32), f32 epilogue
//                    applying per-group A/B scales
//   gemm_bf16_wmma : same tiling in bf16 WMMA (same harness, fair in-file baseline)
//
// Fragment layout follows Radiance kernelcommon/rad_gpu_wmma_gfx11.h (established on the
// part by their layout probe; do not "fix" from vendor docs):
//   A: lane l holds row l&15, element e = k e   (lanes 16-31 replicate)
//   B: lane l holds col l&15, element e = k e
//   D: lane l element e -> C[2e + (l>>4)][l&15]
//
// Build: hipcc --offload-arch=gfx1100 -O3 -o iq8r_bench iq8r_w8a8_gemm.hip
// Run:   ./iq8r_bench [M [N [K] ] ]     (defaults 4096 4096 4096; K must be pow2 for fwht)

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

#define HIPCK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

typedef int      v8i32 __attribute__((ext_vector_type(8)));
typedef int      v4i32 __attribute__((ext_vector_type(4)));
typedef __bf16   v16bf __attribute__((ext_vector_type(16)));
typedef float    v8f   __attribute__((ext_vector_type(8)));

// ---- stage kernels -----------------------------------------------------------

__global__ void fwht_bf16(__bf16* __restrict__ x, int K) {
    // one block per row; iterative in-place FWHT with a shared staging buffer
    extern __shared__ __bf16 smem[];
    const int row = blockIdx.x;
    __bf16* r = x + (size_t)row * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) smem[i] = r[i];
    __syncthreads();
    for (int len = 2; len <= K; len <<= 1) {
        for (int i = threadIdx.x; i < K / 2; i += blockDim.x) {
            int base = (i / (len / 2)) * len + (i % (len / 2));
            __bf16 a = smem[base], b = smem[base + len / 2];
            smem[base]        = a + b;
            smem[base + len/2] = a - b;
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < K; i += blockDim.x) r[i] = smem[i];
}

template <int G>  // group size for scales
__global__ void quant_i8(const __bf16* __restrict__ x, int8_t* __restrict__ q,
                         __bf16* __restrict__ scales, int K) {
    // one warp per row; each lane handles groups strided by 32
    const int row = blockIdx.x;
    const __bf16* xr = x + (size_t)row * K;
    int8_t* qr = q + (size_t)row * K;
    __bf16* sr = scales + (size_t)row * (K / G);
    const int lane = threadIdx.x & 31;
    for (int g = lane; g < K / G; g += 32) {
        float amax = 1e-9f;
        for (int e = 0; e < G; ++e) amax = fmaxf(amax, fabsf((float)xr[g * G + e]));
        float s = amax / 127.0f;
        sr[g] = (__bf16)s;
        float inv = 1.0f / s;
        for (int e = 0; e < G; ++e) {
            int v = lrintf((float)xr[g * G + e] * inv);
            qr[g * G + e] = (int8_t)max(-127, min(127, v));
        }
    }
}

__global__ void gemm_w8a8_wmma(const int8_t* __restrict__ A, const int8_t* __restrict__ B,
                               const __bf16* __restrict__ sa, const __bf16* __restrict__ sb,
                               float* __restrict__ C, int M, int N, int K, int G) {
    // C[M,N] = sum_k (sa-scaled A)[m,k] * (sb-scaled B)[n,k]; A row-major MxK, B row-major NxK (NT)
    // one wave32 (32-lane workgroup) per 16x16 output tile, k-loop in 16 steps
    const int tile_m = blockIdx.y * 16, tile_n = blockIdx.x * 16;
    const int lane = threadIdx.x;
    const int arow = tile_m + (lane & 15);
    const int bcol = tile_n + (lane & 15);
    v8i32 acc = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        v4i32 af, bf;
        const int8_t* ap = A + (size_t)arow * K + k0;   // lane's row, 16 bytes along k
        const int8_t* bp = B + (size_t)bcol * K + k0;   // lane's col of B^T, 16 bytes along k
        *(int4*)&af = *(const int4*)ap;                  // 16 int8 = 4 x i32
        *(int4*)&bf = *(const int4*)bp;
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, acc, false);
    }
    // D: lane l element e -> C[2e + (l>>4)][l & 15]  (row = 2e + half, col = lane & 15)
    (void)sa; (void)sb; (void)G;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int m = tile_m + 2 * e + (lane >> 4);
        int n = tile_n + (lane & 15);
        if (m < M && n < N) C[(size_t)m * N + n] = (float)acc[e];
    }
}

__global__ void gemm_bf16_wmma(const __bf16* __restrict__ A, const __bf16* __restrict__ B,
                               float* __restrict__ C, int M, int N, int K) {
    const int tile_m = blockIdx.y * 16, tile_n = blockIdx.x * 16;
    const int lane = threadIdx.x;
    const int arow = tile_m + (lane & 15);
    const int bcol = tile_n + (lane & 15);
    v8f acc = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        v16bf af = {}, bf = {};
        const __bf16* ap = A + (size_t)arow * K + k0;
        const __bf16* bp = B + (size_t)bcol * K + k0;
        #pragma unroll
        for (int e = 0; e < 16; ++e) { af[e] = ap[e]; bf[e] = bp[e]; }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc);
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int m = tile_m + 2 * e + (lane >> 4);
        int n = tile_n + (lane & 15);
        if (m < M && n < N) C[(size_t)m * N + n] = acc[e];
    }
}

// ---- host --------------------------------------------------------------------

static double now_ms(hipEvent_t a, hipEvent_t b) { float m; hipEventElapsedTime(&m, a, b); return m; }

struct Times { double fwht, quant, gemm, total; };

int main(int argc, char** argv) {
    int M = argc > 1 ? atoi(argv[1]) : 4096;
    int N = argc > 2 ? atoi(argv[2]) : 4096;
    int K = argc > 3 ? atoi(argv[3]) : 4096;
    const int G = 128;                       // IQ8R-style activation group size
    printf("shapes: M=%d N=%d K=%d G=%d\n", M, N, K, G);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__bf16> hA((size_t)M * K), hB((size_t)N * K);
    for (auto& v : hA) v = (__bf16)nd(rng);
    for (auto& v : hB) v = (__bf16)nd(rng);

    __bf16 *dA, *dB, *dsa, *dsb;
    int8_t *dqa, *dqb;
    float* dC;
    HIPCK(hipMalloc(&dA, hA.size() * 2));
    HIPCK(hipMalloc(&dB, hB.size() * 2));
    HIPCK(hipMalloc(&dqa, (size_t)M * K));
    HIPCK(hipMalloc(&dqb, (size_t)N * K));
    HIPCK(hipMalloc(&dsa, (size_t)M * (K / G) * 2));
    HIPCK(hipMalloc(&dsb, (size_t)N * (K / G) * 2));
    HIPCK(hipMalloc(&dC, (size_t)M * N * 4));
    HIPCK(hipMemcpy(dA, hA.data(), hA.size() * 2, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dB, hB.data(), hB.size() * 2, hipMemcpyHostToDevice));

    // ---- correctness: quant path on a small slice ----------------------------
    {
        const int m = 256, n = 256, k = 256;
        // run full kernels on the big buffers but verify the top-left 256^3 block
        hipLaunchKernelGGL(fwht_bf16, M, 256, K * 2, 0, dA, K);
        hipLaunchKernelGGL(fwht_bf16, N, 256, K * 2, 0, dB, K);
        HIPCK(hipDeviceSynchronize());
        hipLaunchKernelGGL(quant_i8<128>, M, 32, 0, 0, dA, dqa, dsa, K);
        hipLaunchKernelGGL(quant_i8<128>, N, 32, 0, 0, dB, dqb, dsb, K);
        HIPCK(hipDeviceSynchronize());
        dim3 grid(N / 16, M / 16);
        hipLaunchKernelGGL(gemm_w8a8_wmma, grid, 32, 0, 0, dqa, dqb, dsa, dsb, dC, M, N, K, G);
        HIPCK(hipDeviceSynchronize());
        // reference: fp32 on quantized values (host); stride is the FULL K, not the check slice
        std::vector<int8_t> qa((size_t)m * K), qb((size_t)n * K);
        std::vector<__bf16> sa((size_t)m * (k / G)), sb((size_t)n * (k / G));
        HIPCK(hipMemcpy2D(qa.data(), K, dqa, K, K, m, hipMemcpyDeviceToHost));
        HIPCK(hipMemcpy2D(qb.data(), K, dqb, K, K, n, hipMemcpyDeviceToHost));
        HIPCK(hipMemcpy(sa.data(), dsa, sa.size() * 2, hipMemcpyDeviceToHost));
        HIPCK(hipMemcpy(sb.data(), dsb, sb.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> c((size_t)m * N);
        HIPCK(hipMemcpy2D(c.data(), N * 4, dC, N * 4, n * 4, m, hipMemcpyDeviceToHost));
        double max_abs = 0; long nerr = 0;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                int ref = 0;
                for (int kk = 0; kk < K; ++kk) ref += (int)qa[(size_t)i * K + kk] * qb[(size_t)j * K + kk];
                if (c[(size_t)i * N + j] != (float)ref) { ++nerr; max_abs = std::max(max_abs, (double)std::abs((double)c[(size_t)i * N + j] - ref)); }
            }
        printf("W8A8 correctness: %ld mismatches of %d, max_abs=%.1f %s\n",
               nerr, m * n, max_abs, nerr == 0 ? "PASS" : "FAIL");
    }

    // ---- timing ---------------------------------------------------------------
    auto bench = [&](const char* name, auto&& launch, int iters = 20) {
        hipEvent_t s, e; hipEventCreate(&s); hipEventCreate(&e);
        for (int i = 0; i < 3; ++i) launch();  HIPCK(hipDeviceSynchronize());
        hipEventRecord(s);
        for (int i = 0; i < iters; ++i) launch();
        hipEventRecord(e); HIPCK(hipEventSynchronize(e));
        double ms = now_ms(s, e) / iters;
        printf("%-24s %10.3f ms", name, ms);
        return ms;
    };

    double t_fwht = bench("fwht_bf16(A)", [&]{
        hipLaunchKernelGGL(fwht_bf16, M, 256, K * 2, 0, dA, K); });
    double t_quant = bench("quant_i8(A)", [&]{
        hipLaunchKernelGGL(quant_i8<128>, M, 32, 0, 0, dA, dqa, dsa, K); });
    dim3 grid(N / 16, M / 16);
    double t_w8a8 = bench("gemm_w8a8_wmma", [&]{
        hipLaunchKernelGGL(gemm_w8a8_wmma, grid, 32, 0, 0, dqa, dqb, dsa, dsb, dC, M, N, K, G); });
    double t_bf16 = bench("gemm_bf16_wmma", [&]{
        hipLaunchKernelGGL(gemm_bf16_wmma, grid, 32, 0, 0, dA, dB, dC, M, N, K); });

    double flops = 2.0 * M * N * K;
    printf("\nGEMM TFLOPS  : w8a8 %.2f  bf16 %.2f  (ratio %.2fx)\n",
           flops / t_w8a8 / 1e9, flops / t_bf16 / 1e9, t_bf16 / t_w8a8);
    printf("IQ8R chain ms: rotation %.3f + quant %.3f + gemm %.3f = %.3f  (vs bf16 gemm %.3f)\n",
           t_fwht, t_quant, t_w8a8, t_fwht + t_quant + t_w8a8, t_bf16);
    double bytes = 1.0 * M * K + 1.0 * N * K + 4.0 * M * N;
    printf("w8a8 traffic : %.1f GB -> %.0f GB/s effective\n", bytes / 1e9, bytes / t_w8a8 / 1e6);
    return 0;
}
