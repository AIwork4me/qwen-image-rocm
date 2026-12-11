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
static hsa_status_t on_agent(hsa_agent_t a, void*) {
    hsa_device_type_t t{}; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_GPU && !g_gpu.handle) g_gpu = a;
    if (t == HSA_DEVICE_TYPE_CPU && !g_cpu.handle) g_cpu = a;
    return HSA_STATUS_SUCCESS;
}
int main() {
    if (hsa_init() != HSA_STATUS_SUCCESS) return 1;
    hsa_iterate_agents(on_agent, nullptr);
    uint32_t qmin = 0, qmax = 0;
    hsa_agent_get_info(g_gpu, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &qmin);
    hsa_agent_get_info(g_gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &qmax);
    std::printf("queue min=%u max=%u sizeof(dispatch)=%zu sizeof(barrier)=%zu\n", qmin, qmax,
                sizeof(hsa_kernel_dispatch_packet_t), sizeof(hsa_barrier_and_packet_t));
    uint32_t sizes[] = {64, 1024, qmin};
    for (uint32_t sz : sizes) {
        if (sz < qmin) continue;
        hsa_queue_t* q = nullptr;
        hsa_status_t qs = hsa_queue_create(g_gpu, sz, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr,
                                           UINT32_MAX, UINT32_MAX, &q);
        std::printf("queue(%u) -> %s size=%u base=%p\n", sz, st(qs), q ? q->size : 0,
                    q ? q->base_address : nullptr);
        if (qs != HSA_STATUS_SUCCESS) continue;
        hsa_signal_t s{}; hsa_signal_create(1, 0, nullptr, &s);
        uint64_t w = hsa_queue_add_write_index_screlease(q, 1);
        uint32_t slot = (uint32_t)(w & (q->size - 1));
        hsa_barrier_and_packet_t* b = (hsa_barrier_and_packet_t*)((uint8_t*)q->base_address +
                                                                 slot * sizeof(*b));
        std::memset(b, 0, sizeof(*b));
        b->completion_signal = s;
        __atomic_store_n((uint32_t*)b, (uint32_t)(HSA_PACKET_TYPE_BARRIER_AND |
            (1u << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
            (1u << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE)), __ATOMIC_RELEASE);
        hsa_signal_store_release(q->doorbell_signal, (hsa_signal_value_t)slot);
        hsa_signal_value_t v = hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_LT, 1, 2000000000ull, HSA_WAIT_STATE_BLOCKED);
        std::printf("  barrier-only wait -> %lld %s\n", (long long)v, v == 0 ? "PASS" : "FAIL");
        hsa_queue_destroy(q);
    }
    return 0;
}
