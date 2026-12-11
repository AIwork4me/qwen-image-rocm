#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_signal.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <vector>
static const char* st(hsa_status_t s) { const char* r = ""; hsa_status_string(s, &r); return r; }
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
static void dump(const char* tag, const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*)p; std::printf("%s @%p:", tag, p);
    for (size_t i = 0; i < n && i < 32; ++i) std::printf(" %02x", b[i]);
    std::printf("\n");
    const uint16_t* h = (const uint16_t*)p;
    std::printf("   header=%04x setup=%04x wx=%u wy=%u wz=%u gx=%u ps=%u gs=%u ko=%llx ka=%p cs=%llx\n",
                h[0], h[1], h[2], h[3], h[4], *(const uint32_t*)(b+12), *(const uint32_t*)(b+24),
                *(const uint32_t*)(b+28), *(const uint64_t*)(b+32), *(void* const*)(b+40),
                *(const uint64_t*)(b+56));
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
    hsa_executable_symbol_t sym{}; hsa_executable_get_symbol_by_name(ex, "smark.kd", &g_gpu, &sym);
    uint64_t kobj = 0, psize = 0; uint32_t ksize = 0;
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kobj);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &psize);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &ksize);

    hsa_queue_t* q = nullptr;
    hsa_queue_create(g_gpu, 64, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, psize, UINT32_MAX, &q);
    unsigned* out = (unsigned*)A(g_vram, 256);
    void* ka = A(g_host, 512);
    struct Args { unsigned* out; unsigned v; } args{ out, 0xC0FFEEu };
    std::memcpy(ka, &args, sizeof args);
    hsa_signal_t done{}; hsa_signal_create(1, 0, nullptr, &done);

    const uint64_t widx = hsa_queue_add_write_index_acq_rel(q, 1);
    const uint32_t slot = (uint32_t)(widx & (q->size - 1));
    uint8_t* ring = (uint8_t*)q->base_address + slot * 64;
    hsa_kernel_dispatch_packet_t* p = (hsa_kernel_dispatch_packet_t*)ring;
    std::memset(p, 0, 64);
    p->setup = 1;
    p->workgroup_size_x = 64; p->workgroup_size_y = 1; p->workgroup_size_z = 1;
    p->grid_size_x = 64; p->grid_size_y = 1; p->grid_size_z = 1;
    p->private_segment_size = (uint32_t)psize;
    p->group_segment_size = 0;
    p->kernel_object = kobj;
    p->kernarg_address = ka;
    p->completion_signal = done;
    dump("before header write", ring, 64);
    __atomic_store_n((uint16_t*)p, (uint16_t)(HSA_PACKET_TYPE_KERNEL_DISPATCH |
        (1u << HSA_PACKET_HEADER_BARRIER) | (1u << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
        (1u << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE)), __ATOMIC_RELEASE);
    dump("after header write", ring, 64);
    std::printf("widx=%llu slot=%u ringbase=%p kobj=%llx ka=%p psize=%llu ksize=%u\n",
                (unsigned long long)widx, slot, q->base_address, (unsigned long long)kobj, ka,
                (unsigned long long)psize, ksize);
    hsa_signal_store_release(q->doorbell_signal, (hsa_signal_value_t)slot);
    hsa_signal_value_t v = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 2000000000ull, HSA_WAIT_STATE_BLOCKED);
    std::printf("wait -> %lld\n", (long long)v);
    dump("after failure", ring, 64);
    return 0;
}