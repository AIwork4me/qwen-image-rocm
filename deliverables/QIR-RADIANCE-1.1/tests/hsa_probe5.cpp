#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_signal.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <vector>
static hsa_agent_t g_gpu{}, g_cpu{};
static hsa_amd_memory_pool_t g_vram{}, g_host{};
static hsa_status_t on_agent(hsa_agent_t a, void*) {
    hsa_device_type_t t{}; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_GPU && !g_gpu.handle) g_gpu = a;
    if (t == HSA_DEVICE_TYPE_CPU && !g_cpu.handle) g_cpu = a;
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t on_pool(hsa_amd_memory_pool_t p, void*) {
    hsa_amd_segment_t seg{}; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    uint32_t f = 0; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &f);
    if ((f & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !g_vram.handle) g_vram = p;
    if ((f & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && !g_host.handle) g_host = p;
    return HSA_STATUS_SUCCESS;
}
static void* A(hsa_amd_memory_pool_t p, size_t n) {
    void* q = nullptr; if (hsa_amd_memory_pool_allocate(p, n, 0, &q) != HSA_STATUS_SUCCESS) return nullptr;
    hsa_amd_agents_allow_access(1, &g_gpu, nullptr, q); return q;
}
static hsa_queue_t* g_q;
static uint64_t g_kobj; static uint32_t g_psize;
static void dispatch(uint16_t hdr_extra, hsa_signal_t cs, void* ka) {
    const uint64_t w = hsa_queue_add_write_index_acq_rel(g_q, 1);
    const uint32_t slot = (uint32_t)(w & (g_q->size - 1));
    hsa_kernel_dispatch_packet_t* p = (hsa_kernel_dispatch_packet_t*)((uint8_t*)g_q->base_address + slot * 64);
    std::memset(p, 0, 64);
    p->setup = 1;
    p->workgroup_size_x = 64; p->workgroup_size_y = 1; p->workgroup_size_z = 1;
    p->grid_size_x = 1024; p->grid_size_y = 1; p->grid_size_z = 1;
    p->private_segment_size = g_psize;
    p->kernel_object = g_kobj;
    p->kernarg_address = ka;
    p->completion_signal = cs;
    uint16_t hdr = (uint16_t)(HSA_PACKET_TYPE_KERNEL_DISPATCH | hdr_extra);
    __atomic_store_n((uint16_t*)p, hdr, __ATOMIC_RELEASE);
    hsa_signal_store_release(g_q->doorbell_signal, (hsa_signal_value_t)slot);
}
static void barrier(hsa_signal_t cs) {
    const uint64_t w = hsa_queue_add_write_index_acq_rel(g_q, 1);
    const uint32_t slot = (uint32_t)(w & (g_q->size - 1));
    hsa_barrier_and_packet_t* b = (hsa_barrier_and_packet_t*)((uint8_t*)g_q->base_address + slot * 64);
    std::memset(b, 0, 64);
    b->completion_signal = cs;
    __atomic_store_n((uint16_t*)b, (uint16_t)(HSA_PACKET_TYPE_BARRIER_AND |
        (1u << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) | (1u << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE)), __ATOMIC_RELEASE);
    hsa_signal_store_release(g_q->doorbell_signal, (hsa_signal_value_t)slot);
}
static bool copy(void* dst, const void* src, size_t n, hsa_signal_t s) {
    hsa_signal_store_relaxed(s, 1);
    if (hsa_amd_memory_async_copy(dst, g_gpu, src, g_gpu, n, 0, nullptr, s) != HSA_STATUS_SUCCESS) return false;
    return hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_LT, 1, 5000000000ull, HSA_WAIT_STATE_BLOCKED) == 0;
}
int main(int argc, char** argv) {
    const char* hsaco = argc > 1 ? argv[1] : "./vadd.co";
    hsa_init(); hsa_iterate_agents(on_agent, nullptr);
    hsa_amd_agent_iterate_memory_pools(g_gpu, on_pool, nullptr);
    hsa_amd_agent_iterate_memory_pools(g_cpu, on_pool, nullptr);
    FILE* f = std::fopen(hsaco, "rb"); std::fseek(f, 0, SEEK_END); long sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> co((size_t)sz); if (std::fread(co.data(), 1, co.size(), f) != co.size()) return 1; std::fclose(f);
    hsa_code_object_reader_t rd{}; hsa_code_object_reader_create_from_memory(co.data(), co.size(), &rd);
    hsa_executable_t ex{}; hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &ex);
    hsa_executable_load_agent_code_object(ex, g_gpu, rd, nullptr, nullptr); hsa_executable_freeze(ex, nullptr);
    hsa_executable_symbol_t sym{}; hsa_executable_get_symbol_by_name(ex, "vadd.kd", &g_gpu, &sym);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &g_kobj);
    uint64_t ps = 0; hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &ps);
    g_psize = (uint32_t)ps;
    hsa_queue_create(g_gpu, 256, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, ps, UINT32_MAX, &g_q);

    const int n = 1024; const size_t bytes = n * sizeof(float);
    float* a = (float*)A(g_vram, bytes); float* b = (float*)A(g_vram, bytes); float* c = (float*)A(g_vram, bytes);
    float* hs = (float*)A(g_host, bytes * 2); float* rb = (float*)A(g_host, bytes);
    void* ka = A(g_host, 512);
    hsa_signal_t done{}, bar{}; hsa_signal_create(1, 0, nullptr, &done); hsa_signal_create(1, 0, nullptr, &bar);
    for (int i = 0; i < n; ++i) { hs[i] = 1.0f + i; hs[n + i] = 2.0f * i; }
    struct Args { const float* a; const float* b; float* c; int n; } args{ a, b, c, n };
    std::memcpy(ka, &args, sizeof args);
    auto check = [&](const char* what) {
        int bad = 0, first = -1, last = -1;
        for (int i = 0; i < n; ++i) if (rb[i] != (1.0f + i) + 2.0f * i) { ++bad; if (first < 0) first = i; last = i; }
        std::printf("%-46s mismatched=%d/%d first=%d last=%d rb0=%.1f want0=1\n", what, bad, n, first, last, rb[0]);
        return bad == 0;
    };
    auto settle = []() { struct timespec ts{0, 100 * 1000 * 1000}; nanosleep(&ts, nullptr); };
    copy(a, hs, bytes, done); copy(b, hs + n, bytes, done);
    for (int rep = 1; rep <= 20; ++rep) {
        /* pattern 1: dispatch carries the completion signal */
        hsa_signal_store_relaxed(done, 1);
        dispatch((uint16_t)((1u << HSA_PACKET_HEADER_BARRIER) | (1u << 9) | (1u << 10)), done, ka);
        hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 5000000000ull, HSA_WAIT_STATE_BLOCKED);
        settle();
        copy(rb, c, bytes, done);
        char tag[96]; std::snprintf(tag, sizeof tag, "rep %d: dispatch cs only +100ms", rep);
        if (!check(tag)) break;
        /* pattern 2: dispatch (no cs) + barrier carrying the signal */
        hsa_signal_store_relaxed(bar, 1);
        dispatch(0, hsa_signal_t{0}, ka);
        barrier(bar);
        hsa_signal_wait_scacquire(bar, HSA_SIGNAL_CONDITION_LT, 1, 5000000000ull, HSA_WAIT_STATE_BLOCKED);
        settle();
        copy(rb, c, bytes, done);
        std::snprintf(tag, sizeof tag, "rep %d: dispatch + barrier +100ms", rep);
        if (!check(tag)) break;
    }
    hsa_queue_destroy(g_q);
    return 0;
}