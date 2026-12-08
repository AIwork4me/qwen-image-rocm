# 稳定性与显存报告

## 混合队列（Combined 专用 Worker）

- planned: 30
- completed: 30
- failures: 0
- wall p50/p95: 53.45 s / 159.34 s
- 分辨率: 1024x1024, 1536x1152, 1536x2048, 1920x1088, 2048x1536, 896x1152
- steps: 24, 40
- duplicate pixel exact: True
- reloads: 3；worker restarts: 1
- peak sampled: 29335.0 MiB
- 16h long-window: PRODUCT_LONG_WINDOW_PENDING（30 请求不能替代 16h 门禁）

## 显存

- 测量方式：PCI BDF 绑定的 sysfs `mem_info_vram_used`，20 ms 采样，
  只能声明 SAMPLED_OBSERVED_PEAK。
- BF16 权重 14 GiB；没有复用 INT8 的 16G/22G 结果。
- W7900 在 1024²/1536×1152/1920×1088 的 whole-pipeline 峰值约 20.3/22.8/24.5 GB；
  2048×1536/2048²/2752×1536 的峰值见 CSV。
- RX 7900 XTX 24GB：TARGET_HARDWARE_PENDING，未用 W7900 容量模拟冒充实机。
