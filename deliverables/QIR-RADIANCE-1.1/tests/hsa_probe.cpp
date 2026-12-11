// hsa_probe.cpp -- physical capability probe for ROCr/HSA on WSL2 (ROCDXG).
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_signal.h>

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <string>
#include <chrono>

static const char* st(hsa_status_t s) { const char* r = ""; hsa_status_string(s, &r); return r; }
#define OK(x) do { hsa_status_t _s = (x); if (_s != HSA_STATUS_SUCCESS && _s != HSA_STATUS_INFO_BREAK) { \
    std::printf("FAIL %s -> %s\n", #x, st(_s)); return 1; } } while (0)

static hsa_agent_t g_gpu{}, g_cpu{};
static hsa_amd_memory_pool_t g_vram{}, g_host{};

static hsa_status_t on_agent(hsa_agent_t a, void*) {
    hsa_device_type_t t{};
    hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_GPU && !g_gpu.handle) g_gpu = a;
    if (t == HSA_DEVICE_TYPE_CPU && !g_cpu.handle) g_cpu = a;
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t on_pool(hsa_amd_memory_pool_t p, void*) {
    hsa_amd_segment_t seg{};
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    uint32_t flags = 0;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    bool alloc = false;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
    if (!alloc) return HSA_STATUS_SUCCESS;
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !g_vram.handle) g_vram = p;
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && !g_host.handle) g_host = p;
    return HSA_STATUS_SUCCESS;
}
static const char* map_perm(const void* p, char* out, size_t cap) {
    FILE* f = std::fopen("/proc/self/maps", "r");
    if (!f) return "?";
    unsigned long long a = 0, b = 0; char perm[8] = {0}; char line[512];
    const unsigned long long want = (unsigned long long)(uintptr_t)p;
    out[0] = 0;
    while (std::fgets(line, sizeof line, f)) {
        if (std::sscanf(line, "%llx-%llx %7s", &a, &b, perm) == 3 && want >= a && want < b) {
            std::snprintf(out, cap, "%s", perm);
            break;
        }
    }
    std::fclose(f);
    return out;
}
static void* alloc_pool(hsa_amd_memory_pool_t p, size_t n, const char* what, bool gpu_access) {
    void* ptr = nullptr;
    hsa_status_t s = hsa_amd_memory_pool_allocate(p, n, 0, &ptr);
    if (s != HSA_STATUS_SUCCESS) { std::printf("FAIL %-24s alloc -> %s\n", what, st(s)); return nullptr; }
    if (gpu_access) {
        s = hsa_amd_agents_allow_access(1, &g_gpu, nullptr, ptr);
        if (s != HSA_STATUS_SUCCESS) { std::printf("FAIL %-24s allow_access -> %s\n", what, st(s)); return nullptr; }
    }
    char perm[8];
    std::printf("PASS %-24s alloc %8zu @ %p  host_perm=%s\n", what, n, ptr, map_perm(ptr, perm, sizeof perm));
    return ptr;
}

int main(int argc, char** argv) {
    const char* hsaco = argc > 1 ? argv[1] : "./vadd.co";
    OK(hsa_init());
    std::printf("PASS hsa_init\n");
    OK(hsa_iterate_agents(on_agent, nullptr));
    if (!g_gpu.handle) { std::printf("FAIL no GPU agent\n"); return 1; }
    char name[64] = {0}; uint32_t ncu = 0, wave = 0;
    hsa_agent_get_info(g_gpu, HSA_AGENT_INFO_NAME, name);
    hsa_agent_get_info(g_gpu, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT, &ncu);
    hsa_agent_get_info(g_gpu, HSA_AGENT_INFO_WAVEFRONT_SIZE, &wave);
    std::printf("PASS agent %s  %u CU  wave%u\n", name, ncu, wave);
    uint32_t bdf = 0, dom = 0;
    hsa_agent_get_info(g_gpu, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf);
    hsa_agent_get_info(g_gpu, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &dom);
    std::printf("PASS bdf %04x:%02x:%02x.%x\n", dom, (bdf >> 8) & 0xff, (bdf >> 3) & 0x1f, bdf & 7);
    OK(hsa_amd_agent_iterate_memory_pools(g_gpu, on_pool, nullptr));
    OK(hsa_amd_agent_iterate_memory_pools(g_cpu, on_pool, nullptr));
    std::printf("%s vram pool=%llx host pool=%llx\n", (g_vram.handle && g_host.handle) ? "PASS" : "FAIL",
                (unsigned long long)g_vram.handle, (unsigned long long)g_host.handle);
    if (!g_vram.handle || !g_host.handle) return 1;

    hsa_signal_t sig{}, sig2{};
    OK(hsa_signal_create(1, 0, nullptr, &sig));
    OK(hsa_signal_create(1, 0, nullptr, &sig2));
    std::printf("%s signal events: #1 mailbox=%llx id=%u | #2 mailbox=%llx id=%u\n",
                reinterpret_cast<amd_signal_t*>(sig.handle)->event_mailbox_ptr ? "PASS" : "NO_EVENT",
                (unsigned long long)reinterpret_cast<amd_signal_t*>(sig.handle)->event_mailbox_ptr,
                reinterpret_cast<amd_signal_t*>(sig.handle)->event_id,
                (unsigned long long)reinterpret_cast<amd_signal_t*>(sig2.handle)->event_mailbox_ptr,
                reinterpret_cast<amd_signal_t*>(sig2.handle)->event_id);

    hsa_queue_t* q = nullptr;
    hsa_status_t qs = hsa_queue_create(g_gpu, 64, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr,
                                       UINT32_MAX, UINT32_MAX, &q);
    std::printf("%s hsa_queue_create -> %s\n", qs == HSA_STATUS_SUCCESS ? "PASS" : "FAIL", st(qs));
    if (qs != HSA_STATUS_SUCCESS) return 2;
    std::printf("PASS queue size=%u doorbell=%llx\n", q->size, (unsigned long long)q->doorbell_signal.handle);

    const int n = 1024, nblk = 16;
    size_t bytes = (size_t)n * sizeof(float);
    float* a = (float*)alloc_pool(g_vram, bytes, "vram a", true);
    float* b = (float*)alloc_pool(g_vram, bytes, "vram b", true);
    float* c = (float*)alloc_pool(g_vram, bytes, "vram c", true);
    float* rb = (float*)alloc_pool(g_host, bytes, "host readback", true);
    float* hsrc = (float*)alloc_pool(g_host, bytes * 2, "host source", true);
    void* kargs = alloc_pool(g_host, 1024, "kernarg(host)", true);
    if (!a || !b || !c || !rb || !hsrc || !kargs) return 3;

    for (int i = 0; i < n; ++i) { hsrc[i] = 1.0f + i; hsrc[n + i] = 2.0f * i; rb[i] = 0.0f; }

    auto timed_copy = [&](void* dst, const void* src, size_t sz, const char* what) {
        hsa_signal_store_relaxed(sig, 1);
        auto t0 = std::chrono::steady_clock::now();
        hsa_status_t cs = hsa_amd_memory_async_copy(dst, g_gpu, src, g_gpu, sz, 0, nullptr, sig);
        hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_LT, 1, 10000000000ull, HSA_WAIT_STATE_BLOCKED);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("%s async_copy %s %zu B in %.3f ms (%.1f GB/s)\n", cs == HSA_STATUS_SUCCESS ? "PASS" : "FAIL",
                    what, sz, ms, sz / ms / 1e6);
        return cs == HSA_STATUS_SUCCESS;
    };
    if (!timed_copy(a, hsrc, bytes, "H2D a")) return 4;
    if (!timed_copy(b, hsrc + n, bytes, "H2D b")) return 4;

    FILE* f = std::fopen(hsaco, "rb");
    if (!f) { std::printf("FAIL open %s\n", hsaco); return 5; }
    std::fseek(f, 0, SEEK_END); long sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> co((size_t)sz);
    if (std::fread(co.data(), 1, co.size(), f) != co.size()) { std::printf("FAIL read\n"); return 5; }
    std::fclose(f);
    hsa_code_object_reader_t rd{};
    OK(hsa_code_object_reader_create_from_memory(co.data(), co.size(), &rd));
    hsa_executable_t ex{};
    OK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &ex));
    hsa_status_t ls = hsa_executable_load_agent_code_object(ex, g_gpu, rd, nullptr, nullptr);
    std::printf("%s load code object (%ld B) -> %s\n", ls == HSA_STATUS_SUCCESS ? "PASS" : "FAIL", sz, st(ls));
    if (ls != HSA_STATUS_SUCCESS) return 6;
    OK(hsa_executable_freeze(ex, nullptr));
    hsa_executable_symbol_t sym{};
    hsa_status_t ss = hsa_executable_get_symbol_by_name(ex, "vadd.kd", &g_gpu, &sym);
    std::printf("%s symbol vadd.kd -> %s\n", ss == HSA_STATUS_SUCCESS ? "PASS" : "FAIL", st(ss));
    if (ss != HSA_STATUS_SUCCESS) return 7;
    uint64_t kobj = 0, ksize = 0, gsize = 0, psize = 0;
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kobj);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &ksize);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &gsize);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &psize);
    std::printf("PASS kernel object=%llx kernarg=%llu group=%llu private=%llu\n",
                (unsigned long long)kobj, (unsigned long long)ksize,
                (unsigned long long)gsize, (unsigned long long)psize);

    struct Args { const float* a; const float* b; float* c; int n; } args{ a, b, c, n };
    std::memcpy(kargs, &args, sizeof args);

    auto dispatch = [&](hsa_signal_t done) {
        const uint64_t widx = hsa_queue_add_write_index_acq_rel(q, 1);
        const uint32_t slot = (uint32_t)(widx & (q->size - 1));
        hsa_kernel_dispatch_packet_t* p = (hsa_kernel_dispatch_packet_t*)((uint8_t*)q->base_address +
                                                                        slot * sizeof(*p));
        std::memset(p, 0, sizeof(*p));
        p->setup = 1;  /* dimensions only; reserved bits must be zero */
        p->workgroup_size_x = 64; p->workgroup_size_y = 1; p->workgroup_size_z = 1;
        p->grid_size_x = 64 * nblk; p->grid_size_y = 1; p->grid_size_z = 1;
        p->private_segment_size = (uint16_t)psize; p->group_segment_size = (uint16_t)gsize;
        p->kernel_object = kobj; p->kernarg_address = kargs; p->completion_signal = done;
        __atomic_store_n((uint16_t*)p, (uint16_t)(HSA_PACKET_TYPE_KERNEL_DISPATCH |
            (1u << HSA_PACKET_HEADER_BARRIER) | (1u << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
            (1u << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE)), __ATOMIC_RELEASE);
        hsa_signal_store_relaxed(q->doorbell_signal, (hsa_signal_value_t)slot);
        return hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 10000000000ull,
                                         HSA_WAIT_STATE_BLOCKED);
    };

    hsa_signal_store_relaxed(sig, 1);
    auto w0 = std::chrono::steady_clock::now();
    if (dispatch(sig) != 0) { std::printf("FAIL dispatch timeout\n"); return 8; }
    auto w1 = std::chrono::steady_clock::now();
    std::printf("PASS AQL dispatch completed in %.2f ms\n", std::chrono::duration<double, std::milli>(w1 - w0).count());

    if (!timed_copy(rb, c, bytes, "D2H c")) return 9;
    int bad = 0;
    for (int i = 0; i < n; ++i) { float want = (1.0f + i) + 2.0f * i; if (rb[i] != want) ++bad; }
    std::printf("%s D2H verify: %d/%d mismatched\n", bad ? "FAIL" : "PASS", bad, n);
    if (bad) std::printf("  got[0..3]=%.1f %.1f %.1f %.1f want 1 4 7 10\n", rb[0], rb[1], rb[2], rb[3]);

    int ok = 0;
    auto r0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 1000; ++r) { hsa_signal_store_relaxed(sig, 1); if (dispatch(sig) != 0) break; ++ok; }
    auto r1 = std::chrono::steady_clock::now();
    std::printf("%s 1000 repeat dispatches (%d ok, %.1f us/launch)\n", ok == 1000 ? "PASS" : "FAIL", ok,
                std::chrono::duration<double, std::micro>(r1 - r0).count() / (ok ? ok : 1));

    hsa_queue_destroy(q);
    std::printf("PASS hsa_queue_destroy\n");
    hsa_executable_destroy(ex);
    hsa_code_object_reader_destroy(rd);
    std::printf("RESULT: %s\n", bad ? "HSA_AQL_NUMERIC_FAIL" : "HSA_AQL_PHYSICAL_PASS");
    return bad ? 10 : 0;
}