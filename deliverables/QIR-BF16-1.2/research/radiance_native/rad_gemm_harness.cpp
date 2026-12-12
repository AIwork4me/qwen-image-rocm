// F05 — Radiance native BF16 GEMM standalone harness (QIR-BF16-1.2-FINAL).
//
// Loads the existing Radiance 2.9.0 gfx1100 code object (ROCm 7.2.4-built, plain ELF
// amdgcn-amd-amdhsa--gfx1100) with the ROCm 10.2 runtime and launches
// vocab_bf16_wmma_kernel directly:
//   y[M,N] = a[M,K] . w[N,K]^T   (NT GEMM == torch F.linear semantics)
//   bf16 in/out, fp32 WMMA accumulate, single rounding at store.
//   grid = (ceil(N/128), ceil(M/128)), block = 256, no dynamic LDS, no workspace.
//   constraints (from r3d_vocab_bf16_wmma host wrapper): K%32==0, 16B-aligned ptrs.
//
// Data: counter-based splitmix32 per element index -> bf16 bits = (state>>16)&0xffff.
//       Bit-reproducible in the Python driver via the same integer ops.
// Safety: refuses to run if estimated device bytes > budget_gib (default 4).
//
// usage: rad_gemm_harness M N K [iters=20] [warmup=5] [seed=7] [budget_gib=4] [dump=0]
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#define CO_PATH_DEFAULT "/home/rocm/qir/src/radiance-2.9.0/build/radiance_home/kernels/libr3d.so.8.hipv4-amdgcn-amd-amdhsa--gfx1100"
#define KNAME "_ZN12_GLOBAL__N_122vocab_bf16_wmma_kernelEPKtS1_Ptiiiiii"

static uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x21f0aaadu;
    x = (x ^ (x >> 15)) * 0x735a2d97u;
    return x ^ (x >> 15);
}

static void fill_bf16_pattern(uint16_t* host, size_t n, uint32_t seed, uint32_t stride_salt) {
    for (size_t i = 0; i < n; ++i) {
        uint16_t s = (uint16_t)(splitmix32((uint32_t)(i * 2654435761u + seed + stride_salt * 0x85ebca6bu)) >> 16);
        host[i] = (uint16_t)((s & 0x8000) | 0x3F00 | (s & 0x00FF));  // finite-only pattern
    }
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s M N K [iters=20 warmup=5 seed=7 budget_gib=4 dump=0 co=path]\n", argv[0]); return 2; }
    const int M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]);
    const int iters = argc > 4 ? atoi(argv[4]) : 20;
    const int warmup = argc > 5 ? atoi(argv[5]) : 5;
    const uint32_t seed = argc > 6 ? (uint32_t)atoi(argv[6]) : 7;
    const double budget_gib = argc > 7 ? atof(argv[7]) : 4.0;
    const int dump = argc > 8 ? atoi(argv[8]) : 0;
    const char* co_path = argc > 9 ? argv[9] : CO_PATH_DEFAULT;

    if (K % 32) { printf("{\"error\":\"K%%32!=0 (kernel constraint)\"}\n"); return 3; }
    const double bytes = ((double)M*K + (double)N*K + (double)M*N) * 2.0 + (64 << 20);
    if (bytes > budget_gib * (1 << 30)) { printf("{\"error\":\"budget\",\"need_gib\":%.2f}\n", bytes / (1 << 30)); return 4; }

    hipError_t e;
#define CHECK(cmd, tag) do { e = (cmd); if (e) { printf("{\"error\":\"%s:%s\"}\n", tag, hipGetErrorString(e)); return 5; } } while (0)
    CHECK(hipSetDevice(0), "setdev");
    size_t free0 = 0, total0 = 0;
    hipMemGetInfo(&free0, &total0);

    uint16_t *da = nullptr, *dw = nullptr, *dy = nullptr;
    CHECK(hipMalloc(&da, (size_t)M*K*2), "malloc_a");
    CHECK(hipMalloc(&dw, (size_t)N*K*2), "malloc_w");
    CHECK(hipMalloc(&dy, (size_t)M*N*2), "malloc_y");
    {
        std::vector<uint16_t> hbuf;
        hbuf.resize((size_t)M*K); fill_bf16_pattern(hbuf.data(), hbuf.size(), seed, 1);
        CHECK(hipMemcpyHtoD(da, hbuf.data(), hbuf.size()*2), "h2d_a");
        hbuf.resize((size_t)N*K); fill_bf16_pattern(hbuf.data(), hbuf.size(), seed, 2);
        CHECK(hipMemcpyHtoD(dw, hbuf.data(), hbuf.size()*2), "h2d_w");
        hbuf.clear(); hbuf.shrink_to_fit();
        CHECK(hipMemset(dy, 0, (size_t)M*N*2), "memset_y");
    }

    hipModule_t mod; hipFunction_t fn;
    CHECK(hipModuleLoad(&mod, co_path), "moduleload");
    CHECK(hipModuleGetFunction(&fn, mod, KNAME), "getfunction");

    int32_t ald = K, wld = K, yld = N;
    void* params[] = { (void*)&da, (void*)&dw, (void*)&dy,
                       (void*)&M, (void*)&N, (void*)&K,
                       (void*)&ald, (void*)&wld, (void*)&yld };

    dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + 127) / 128));
    dim3 block(256);

    for (int i = 0; i < warmup; ++i) {
        CHECK(hipModuleLaunchKernel(fn, grid.x, grid.y, 1, block.x, block.y, block.z,
                                    0, nullptr, params, nullptr), "launch");
    }
    CHECK(hipDeviceSynchronize(), "sync_warmup");

    std::vector<float> ts;
    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0); hipEventCreate(&ev1);
    for (int i = 0; i < iters; ++i) {
        hipEventRecord(ev0);
        CHECK(hipModuleLaunchKernel(fn, grid.x, grid.y, 1, block.x, block.y, block.z,
                                    0, nullptr, params, nullptr), "launch");
        hipEventRecord(ev1); hipEventSynchronize(ev1);
        float ms = 0; hipEventElapsedTime(&ms, ev0, ev1); ts.push_back(ms);
    }
    CHECK(hipDeviceSynchronize(), "sync_end");
    std::sort(ts.begin(), ts.end());
    double mean_ts = 0; for (float t : ts) mean_ts += t; mean_ts /= ts.size();

    size_t free1 = 0; hipMemGetInfo(&free1, &total0);

    if (dump) {
        std::vector<uint16_t> out((size_t)M*N);
        hipMemcpyDtoH(out.data(), dy, out.size()*2);
        std::ofstream f(dump == 1 ? "/tmp/rad_gemm_out.bin"
                                  : (std::string("/tmp/rad_gemm_out_") + std::to_string(dump) + ".bin"),
                        std::ios::binary);
        f.write((const char*)out.data(), (long)out.size()*2);
    }

    const double flop = 2.0 * M * N * (double)K;
    printf("{\"op\":\"gemm\",\"M\":%d,\"N\":%d,\"K\":%d,\"iters\":%d,\"grid\":[%u,%u],\"block\":256,"
           "\"p50_ms\":%.4f,\"min_ms\":%.4f,\"mean_ms\":%.4f,\"p95_ms\":%.4f,\"tflops_p50\":%.2f,"
           "\"device_bytes\":%.0f,\"free_before_mib\":%zu,\"free_after_mib\":%zu,\"seed\":%u,"
           "\"co\":\"%s\",\"data\":\"splitmix32>>(16)&0xffff bf16\"}\n",
           M, N, K, iters, grid.x, grid.y,
           ts[ts.size()/2], ts[0], mean_ts, ts[(size_t)(ts.size()*0.95)],
           flop / (ts[ts.size()/2] * 1e-3) / 1e12,
           bytes - (64 << 20), free0 >> 20, free1 >> 20, seed, co_path);
    hipModuleUnload(mod);
    hipFree(da); hipFree(dw); hipFree(dy);
    return 0;
}
