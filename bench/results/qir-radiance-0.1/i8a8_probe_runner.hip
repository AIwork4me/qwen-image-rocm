// QIR-RADIANCE-0.1 kernel-level probe: run radiance's actual libr3d i8a8 WMMA GEMM
// (libr3d/r3d_gemm_i8a8.hip as shipped at the locked commit) on gfx1100 through HIP.
//
// This does NOT run the radiance engine (Linux-only). It links the exact kernel translation
// unit and drives its own RadArgs shim, so the dispatch, ISA and timing measured here are the
// kernel's, not a re-implementation.
#include "r3d_gemm_i8a8.hip"

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// The tuned-key reader lives in r3d_rows.cpp (the host registry, which pulls in the whole row
// table). The probe supplies the untuned defaults directly: nt=0 (streaming load off), impl=1
// (the wave-matrix arm), one wave-group split, no K slab.
extern "C" void r3d_cfg_gemm(const RadArgs*, struct R3dGemmCfg* c) {
    const char* nt = std::getenv("R3D_NT");
    c->wv = 8; c->sk = 1; c->kb = 0; c->nt = (nt && nt[0] == '1') ? 1 : 0; c->impl = 1;
}

static uint16_t host_f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float host_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Case { int M, N, K; const char* tag; };

static bool run_case(const Case& c, int iters, bool check) {
    const int G = c.K / 128;
    size_t a_bytes = (size_t)c.M * c.K;
    size_t as_bytes = (size_t)c.M * G * 4;
    size_t b_bytes = (size_t)c.N * c.K;
    size_t bs_bytes = (size_t)c.N * G * 2;
    size_t y_bytes = (size_t)c.M * c.N * 2;

    std::vector<int8_t> hA(a_bytes), hB(b_bytes);
    std::vector<float> hAS(c.M * G);
    std::vector<uint16_t> hBS(c.N * G), hY((size_t)c.M * c.N);

    srand(1234 + c.M + c.N + c.K);
    for (auto& v : hA) v = (int8_t)((rand() % 255) - 127);
    for (auto& v : hB) v = (int8_t)((rand() % 255) - 127);
    for (auto& v : hAS) v = 0.0005f + (float)(rand() % 1000) * 1e-6f;
    for (auto& v : hBS) v = host_f32_to_bf16_rn(0.0005f + (float)(rand() % 1000) * 1e-6f);

    void *dA = nullptr, *dAS = nullptr, *dB = nullptr, *dBS = nullptr, *dY = nullptr;
    if (hipMalloc(&dA, a_bytes) != hipSuccess || hipMalloc(&dAS, as_bytes) != hipSuccess ||
        hipMalloc(&dB, b_bytes) != hipSuccess || hipMalloc(&dBS, bs_bytes) != hipSuccess ||
        hipMalloc(&dY, y_bytes) != hipSuccess) {
        std::printf("{\"tag\":\"%s\",\"error\":\"hipMalloc\"}\n", c.tag);
        return false;
    }
    hipMemcpy(dA, hA.data(), a_bytes, hipMemcpyHostToDevice);
    hipMemcpy(dAS, hAS.data(), as_bytes, hipMemcpyHostToDevice);
    hipMemcpy(dB, hB.data(), b_bytes, hipMemcpyHostToDevice);
    hipMemcpy(dBS, hBS.data(), bs_bytes, hipMemcpyHostToDevice);
    hipMemset(dY, 0, y_bytes);

    RadTensor t[7] = {};
    t[0] = {dA, RAD_I8, 2, {c.M, c.K}, {c.K, 1}};
    t[1] = {dAS, RAD_F32, 2, {c.M, G}, {G, 1}};
    t[2] = {dB, RAD_I8, 2, {c.N, c.K}, {c.K, 1}};
    t[3] = {dBS, RAD_BF16, 2, {c.N, G}, {G, 1}};
    t[4] = {dY, RAD_BF16, 2, {c.M, c.N}, {c.N, 1}};
    t[5] = {};
    t[6] = {};

    RadParam p[4];
    p[0] = RAD_STR("dtype", "i8a8");
    p[1] = RAD_INT("N", c.N);
    p[2] = RAD_INT("K", c.K);
    p[3] = RAD_INT("group", 128);

    RadArgs args = {};
    args.t = t;
    args.n_t = 7;
    args.p = p;
    args.n_p = 4;
    args.rank = 0;
    args.world_size = 1;
    args.kv_used_max_h = -1;
    args.wgp_count = 0;

    hipStream_t stream;
    hipStreamCreate(&stream);
    int rc = r3d_rad_gemm_nt_q_i8a8(&args, (RadStream)stream);
    if (rc != RAD_OK) {
        std::printf("{\"tag\":\"%s\",\"error\":\"shim\",\"rc\":%d}\n", c.tag, rc);
        return false;
    }
    hipStreamSynchronize(stream);
    hipError_t he = hipGetLastError();
    hipMemcpy(hY.data(), dY, y_bytes, hipMemcpyDeviceToHost);

    double max_abs = 0.0, max_rel = 0.0, ref_abs = 0.0;
    int bad = 0, checked = 0;
    if (check) {
        int mrows = c.M < 8 ? c.M : 8;
        int ncols = c.N < 8 ? c.N : 8;
        for (int m = 0; m < mrows; ++m) {
            for (int n = 0; n < ncols; ++n) {
                float acc = 0.f;
                for (int g = 0; g < G; ++g) {
                    int32_t sub = 0;
                    for (int k = 0; k < 128; ++k)
                        sub += (int32_t)hA[(size_t)m * c.K + g * 128 + k] *
                               (int32_t)hB[(size_t)n * c.K + g * 128 + k];
                    float t1 = (float)sub * hAS[(size_t)m * G + g];
                    float t2 = t1 * host_bf16_to_f32(hBS[(size_t)n * G + g]);
                    acc = acc + t2;
                }
                float want = host_bf16_to_f32(host_f32_to_bf16_rn(acc));
                float got = host_bf16_to_f32(hY[(size_t)m * c.N + n]);
                double d = std::fabs((double)got - (double)want);
                double r = want != 0.f ? d / std::fabs((double)want) : d;
                if (d > max_abs) max_abs = d;
                if (r > max_rel) max_rel = r;
                if (std::fabs((double)want) > ref_abs) ref_abs = std::fabs((double)want);
                if (r > 5e-3) ++bad;
                ++checked;
            }
        }
    }

    // timing
    for (int i = 0; i < 3; ++i) r3d_rad_gemm_nt_q_i8a8(&args, (RadStream)stream);
    hipStreamSynchronize(stream);
    hipEvent_t e0, e1;
    hipEventCreate(&e0);
    hipEventCreate(&e1);
    hipEventRecord(e0, stream);
    for (int i = 0; i < iters; ++i) r3d_rad_gemm_nt_q_i8a8(&args, (RadStream)stream);
    hipEventRecord(e1, stream);
    hipEventSynchronize(e1);
    float ms = 0.f;
    hipEventElapsedTime(&ms, e0, e1);
    double per = (double)ms / iters;
    double ops = 2.0 * (double)c.M * (double)c.N * (double)c.K;
    double tops = ops / (per * 1e-3) / 1e12;

    std::printf("{\"tag\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"ms\":%.4f,\"tops\":%.2f,"
                "\"check\":%s,\"checked\":%d,\"bad\":%d,\"max_abs\":%.3e,\"max_rel\":%.3e,"
                "\"ref_abs_max\":%.3e,\"hip_err\":%d}\n",
                c.tag, c.M, c.N, c.K, per, tops, check ? "true" : "false", checked, bad,
                max_abs, max_rel, ref_abs, (int)he);

    hipEventDestroy(e0);
    hipEventDestroy(e1);
    hipStreamDestroy(stream);
    hipFree(dA); hipFree(dAS); hipFree(dB); hipFree(dBS); hipFree(dY);
    return rc == RAD_OK;
}

int main(int argc, char** argv) {
    hipDeviceProp_t prop;
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess) {
        std::printf("{\"error\":\"no HIP device\"}\n");
        return 2;
    }
    std::printf("{\"device\":\"%s\",\"gcnArchName\":\"%s\",\"cu\":%d,\"clock_khz\":%d,"
                "\"mem_GiB\":%.2f}\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.clockRate,
                prop.totalGlobalMem / 1073741824.0);

    const Case cases[] = {
        {1, 128, 256, "smoke_m1"},
        {16, 256, 512, "smoke_m16"},
        {17, 256, 512, "smoke_m17"},
        {128, 256, 512, "smoke_m128"},
        {512, 1024, 1024, "smoke_m512"},
        {1024, 6144, 4096, "te_qkv_1024"},
        {4096, 12288, 4096, "dit_qkv_1024"},
        {4096, 24576, 4096, "dit_gateup_1024"},
        {4096, 4096, 12288, "dit_down_1024"},
        {4096, 4096, 4096, "dit_attnout_1024"},
        {16384, 12288, 4096, "dit_qkv_2048"},
        {16384, 24576, 4096, "dit_gateup_2048"},
        {16384, 4096, 12288, "dit_down_2048"},
        {16384, 4096, 4096, "dit_attnout_2048"},
    };
    int iters = argc > 1 ? atoi(argv[1]) : 10;
    int fails = 0;
    for (const auto& c : cases) {
        bool check = c.M <= 128;
        if (c.M >= 1024) { check = false; }
        if (!run_case(c, iters, check)) ++fails;
        std::fflush(stdout);
    }
    std::printf("{\"done\":true,\"fails\":%d}\n", fails);
    return fails ? 1 : 0;
}


