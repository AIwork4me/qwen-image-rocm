// hsa_probe2.cpp -- AQL dispatch variants on WSL2/ROCDXG.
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
    bool al = false; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &al);
    if (!al) return HSA_STATUS_SUCCESS;
    if ((f & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !g_vram.handle) g_vram = p;
    if ((f & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && !g_host.handle) g_host = p;
    return HSA_STATUS_SUCCESS;
}
static void* A(hsa_amd_memory_pool_t p, size_t n) {
    void* q = nullptr; if (hsa_amd_memory_pool_allocate(p, n, 0, &q) != HSA_STATUS_SUCCESS) return nullptr;
    hsa_amd_agents_allow_access(1, &g_gpu, nullptr, q); return q;
}

int main(int argc, char** argv) {
    const char* hsaco = argc > 1 ? argv[1] : "./vadd.co";
    if (hsa_init() != HSA_STATUS_SUCCESS) { std::printf("hsa_init fail\n"); return 1; }
    hsa_iterate_agents(on_agent, nullptr);
    hsa_amd_agent_iterate_memory_pools(g_gpu, on_pool, nullptr);
    hsa_amd_agent_iterate_memory_pools(g_cpu, on_pool, nullptr);
    uint32_t qt = 0, qmax = 0;
    hsa_agent_get_info(g_gpu, HSA_AGENT_INFO_QUEUE_TYPE, &qt);
    hsa_agent_get_info(g_gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &qmax);
    std::printf("agent queue_type=%u max_size=%u\n", qt, qmax);

    FILE* f = std::fopen(hsaco, "rb");
    std::fseek(f, 0, SEEK_END); long sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> co((size_t)sz); std::fread(co.data(), 1, co.size(), f); std::fclose(f);
    hsa_code_object_reader_t rd{}; hsa_code_object_reader_create_from_memory(co.data(), co.size(), &rd);
    hsa_executable_t ex{}; hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &ex);
    hsa_status_t ls = hsa_executable_load_agent_code_object(ex, g_gpu, rd, nullptr, nullptr);
    std::printf("load -> %s\n", st(ls));
    hsa_executable_freeze(ex, nullptr);
    hsa_executable_symbol_t sym{};
    std::printf("sym -> %s\n", st(hsa_executable_get_symbol_by_name(ex, "smark.kd", &g_gpu, &sym)));
    uint64_t kobj = 0, psize = 0; uint32_t ksize = 0;
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kobj);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &psize);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &ksize);
    std::printf("smark kobj=%llx private=%llu kernarg=%u\n", (unsigned long long)kobj,
                (unsigned long long)psize, ksize);

    hsa_queue_t* q = nullptr;
    hsa_status_t qs = hsa_queue_create(g_gpu, 64, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, psize,
                                       UINT32_MAX, &q);
    std::printf("queue -> %s\n", st(qs));
    if (qs) return 2;

    unsigned* out = (unsigned*)A(g_vram, 256);
    unsigned* rb = (unsigned*)A(g_host, 256);
    void* ka = A(g_host, 512);
    void* ka_dev = A(g_vram, 512);
    void* stg = A(g_host, 512);
    struct Args { unsigned* out; unsigned v; } args{ out, 0xC0FFEEu };
    std::memcpy(ka, &args, sizeof args);
    std::memcpy(stg, &args, sizeof args);
    { hsa_signal_t cp{}; hsa_signal_create(1, 0, nullptr, &cp);
      hsa_amd_memory_async_copy(ka_dev, g_gpu, stg, g_gpu, 512, 0, nullptr, cp);
      hsa_signal_wait_scacquire(cp, HSA_SIGNAL_CONDITION_LT, 1, 2000000000ull, HSA_WAIT_STATE_BLOCKED);
      std::printf("staged kernarg into VRAM %p\n", ka_dev); }
    hsa_signal_t done{}, bar{};
    hsa_signal_create(1, 0, nullptr, &done);
    hsa_signal_create(1, 0, nullptr, &bar);

    auto put = [&](hsa_signal_t cs, uint16_t hdr) {
        const uint64_t w = hsa_queue_add_write_index_acq_rel(q, 1);
        const uint32_t slot = (uint32_t)(w & (q->size - 1));
        hsa_kernel_dispatch_packet_t* p = (hsa_kernel_dispatch_packet_t*)((uint8_t*)q->base_address + slot * sizeof(*p));
        std::memset(p, 0, sizeof(*p));
        p->setup = 1;
        p->workgroup_size_x = 64; p->workgroup_size_y = 1; p->workgroup_size_z = 1;
        p->grid_size_x = 64; p->grid_size_y = 1; p->grid_size_z = 1;
        p->private_segment_size = (uint32_t)psize;
        p->kernel_object = kobj; p->kernarg_address = ka;
        p->completion_signal = cs;
        __atomic_store_n((uint16_t*)p, (uint16_t)(HSA_PACKET_TYPE_KERNEL_DISPATCH | hdr), __ATOMIC_RELEASE);
        hsa_signal_store_relaxed(q->doorbell_signal, (hsa_signal_value_t)slot);
    };
    auto barrier = [&](hsa_signal_t cs) {
        const uint64_t w = hsa_queue_add_write_index_acq_rel(q, 1);
        const uint32_t slot = (uint32_t)(w & (q->size - 1));
        hsa_barrier_and_packet_t* b = (hsa_barrier_and_packet_t*)((uint8_t*)q->base_address + slot * sizeof(*b));
        std::memset(b, 0, sizeof(*b));
        b->completion_signal = cs;
        __atomic_store_n((uint16_t*)b, (uint16_t)(HSA_PACKET_TYPE_BARRIER_AND |
            (1u << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) | (1u << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE)), __ATOMIC_RELEASE);
        hsa_signal_store_relaxed(q->doorbell_signal, (hsa_signal_value_t)slot);
    };

    std::printf("--- variant C: kernarg in VRAM, dispatch cs=0 + barrier ---\n");
    { void* save = ka; ka = ka_dev;
      put(hsa_signal_t{0}, (uint16_t)((1u << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) | (1u << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE)));
      barrier(done);
      hsa_signal_value_t vc = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 3000000000ull, HSA_WAIT_STATE_BLOCKED);
      std::printf("wait(C) -> %lld\n", (long long)vc);
      if (vc == 0) {
          hsa_signal_store_relaxed(done, 1);
          hsa_amd_memory_async_copy(rb, g_gpu, out, g_gpu, 8, 0, nullptr, done);
          hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 3000000000ull, HSA_WAIT_STATE_BLOCKED);
          std::printf("readback(C)=0x%x (want 0xc0ffee)\n", rb[0]);
          return rb[0] == 0xC0FFEEu ? 0 : 3;
      }
      ka = save; }
    std::printf("--- variant B: dispatch completion_signal=0, barrier carries done ---\n");
    put(hsa_signal_t{0}, (uint16_t)((1u << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) | (1u << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE)));
    barrier(done);
    hsa_signal_value_t vb = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 3000000000ull, HSA_WAIT_STATE_BLOCKED);
    std::printf("wait(B) -> %lld\n", (long long)vb);
    if (vb == 0) {
        hsa_signal_store_relaxed(done, 1);
        hsa_amd_memory_async_copy(rb, g_gpu, out, g_gpu, 8, 0, nullptr, done);
        hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 3000000000ull, HSA_WAIT_STATE_BLOCKED);
        std::printf("readback(B)=0x%x (want 0xc0ffee)\n", rb[0]);
        return rb[0] == 0xC0FFEEu ? 0 : 3;
    }
    std::printf("--- variant A: dispatch completion_signal=done ---\n");
    put(done, (uint16_t)((1u << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) | (1u << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE)));
    hsa_signal_value_t v = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 2000000000ull, HSA_WAIT_STATE_BLOCKED);
    std::printf("wait -> %lld\n", (long long)v);
    if (v == 0) {
        hsa_signal_store_relaxed(done, 1);
        hsa_amd_memory_async_copy(rb, g_gpu, out, g_gpu, 8, 0, nullptr, done);
        hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 2000000000ull, HSA_WAIT_STATE_BLOCKED);
        std::printf("readback=0x%x (want 0xc0ffee)\n", rb[0]);
        return rb[0] == 0xC0FFEEu ? 0 : 3;
    }
    return 4;
}