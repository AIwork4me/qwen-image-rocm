// QIR-KERNEL-2.0 HIP Event timer (header-only, HIP C++).
//
// Measures GPU time on a chosen stream with hipEventCreate / hipEventRecord /
// hipEventElapsedTime / hipEventSynchronize.  A timer owns a small pre-created
// event pair; no allocation happens in the hot path.
//
// Build selftest:
//   hipcc -std=c++17 -O2 -DQIR_HIP_TIMER_SELFTEST hip_event_timer.hpp -o qir_timer
//   ./qir_timer
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace qir {

class HipEventTimer {
 public:
  explicit HipEventTimer(hipStream_t stream = nullptr) : stream_(stream) {
    if (hipEventCreate(&start_) != hipSuccess || hipEventCreate(&stop_) != hipSuccess) {
      throw std::runtime_error("hipEventCreate failed");
    }
  }
  ~HipEventTimer() {
    if (start_) hipEventDestroy(start_);
    if (stop_) hipEventDestroy(stop_);
  }
  HipEventTimer(const HipEventTimer&) = delete;
  HipEventTimer& operator=(const HipEventTimer&) = delete;

  void start() {
    if (hipEventRecord(start_, stream_) != hipSuccess) {
      throw std::runtime_error("hipEventRecord(start) failed");
    }
  }
  // Records the stop event and synchronizes only that event, not the device.
  float stop_ms() {
    if (hipEventRecord(stop_, stream_) != hipSuccess) {
      throw std::runtime_error("hipEventRecord(stop) failed");
    }
    if (hipEventSynchronize(stop_) != hipSuccess) {
      throw std::runtime_error("hipEventSynchronize failed");
    }
    float ms = 0.0f;
    if (hipEventElapsedTime(&ms, start_, stop_) != hipSuccess) {
      throw std::runtime_error("hipEventElapsedTime failed");
    }
    return ms;
  }

 private:
  hipStream_t stream_ = nullptr;
  hipEvent_t start_ = nullptr;
  hipEvent_t stop_ = nullptr;
};

// Benchmarks fn() with pre-created events; returns median milliseconds.
template <typename Fn>
float bench_median_ms(Fn&& fn, int warmup = 10, int iters = 30, hipStream_t stream = nullptr) {
  for (int i = 0; i < warmup; ++i) fn();
  if (hipStreamSynchronize(stream) != hipSuccess) {
    throw std::runtime_error("hipStreamSynchronize failed");
  }
  std::vector<hipEvent_t> starts(static_cast<size_t>(iters));
  std::vector<hipEvent_t> stops(static_cast<size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    hipEventCreate(&starts[static_cast<size_t>(i)]);
    hipEventCreate(&stops[static_cast<size_t>(i)]);
  }
  for (int i = 0; i < iters; ++i) {
    hipEventRecord(starts[static_cast<size_t>(i)], stream);
    fn();
    hipEventRecord(stops[static_cast<size_t>(i)], stream);
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    throw std::runtime_error("hipStreamSynchronize failed");
  }
  std::vector<float> times(static_cast<size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    hipEventElapsedTime(&times[static_cast<size_t>(i)], starts[static_cast<size_t>(i)],
                        stops[static_cast<size_t>(i)]);
    hipEventDestroy(starts[static_cast<size_t>(i)]);
    hipEventDestroy(stops[static_cast<size_t>(i)]);
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

}  // namespace qir

#ifdef QIR_HIP_TIMER_SELFTEST
__global__ void qir_timer_burn(float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float x = static_cast<float>(i % 97) * 0.001f;
    for (int k = 0; k < 512; ++k) x = x * 1.0001f + 0.5f;
    out[i] = x;
  }
}

int main() {
  int n = 1 << 20;
  float* out = nullptr;
  if (hipMalloc(&out, static_cast<size_t>(n) * sizeof(float)) != hipSuccess) {
    std::printf("FAIL: hipMalloc\n");
    return 1;
  }
  int dev = 0;
  hipDeviceProp_t prop{};
  hipGetDeviceProperties(&prop, dev);
  std::printf("device=%s gfx=%s\n", prop.name, prop.gcnArchName);
  qir::HipEventTimer timer;
  timer.start();
  qir_timer_burn<<<(n + 255) / 256, 256>>>(out, n);
  float once = timer.stop_ms();
  float med = qir::bench_median_ms(
      [&]() { qir_timer_burn<<<(n + 255) / 256, 256>>>(out, n); }, 5, 20);
  std::printf("once_ms=%.4f median_ms=%.4f\n", once, med);
  hipFree(out);
  if (!(med > 0.0f)) {
    std::printf("FAIL\n");
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
#endif
