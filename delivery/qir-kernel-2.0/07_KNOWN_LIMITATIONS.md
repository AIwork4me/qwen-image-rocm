# 已知限制（必须随交付一起阅读）

## 1. 基线与产品差异

- 产品指定的 BF16 F0 基线（`qwen_f0.py`）无法访问；本轮性能数字全部相对
  `QIR20-REF-BF16-SDPA-W7900`（ComfyUI 0.43.0 + PyTorch SDPA/AOTriton）。
- 不能把本报告的百分比直接写成“F0 产品上的百分比”。需要在真实 F0 环境
  做一次 A/B。GEMM 的绝对毫秒收益与 attention 后端无关，但百分比会变。

## 2. 硬件

- RX 7900 XTX 24GB 未物理验证：`TARGET_HARDWARE_PENDING`。
- W7900 48GB 不能代理 24GB 显存验证；2752x1536 sampled peak 33.5GB。
- GPU 频率/功耗未锁定；使用中位数、同 seed、独立进程和交错 A/B。

## 3. 性能矩阵完整性

- 已执行：1024x1024 24/40；1536x1152 24；1920x1088 24；12288-token 24；
  2752x1536 24。
- 未执行：两个最大分辨率在 40 steps 的完整 A/B；六分辨率 × 40 步全矩阵。
- 40 步的高分辨率结果不能从 24 步外推。

## 4. 数值/质量

- 已测量点：解码像素逐位一致（1024 24/40、1536x1152 24、2752x1536 24）。
- DiT 全轨迹逐位证据只覆盖 1024x1024 24 步 trace（见
  `DIT_TRAJECTORY_BITWISE` 证据）；其他分辨率只做了最终像素。
- 人工盲测：`HUMAN_REVIEW_PENDING`。
- 未做 72/108 组扩展质量集；未做编辑语义物理验证。
- OCR/文字质量：像素一致时自动继承；未做非一致候选的独立 OCR 统计。

## 5. 功能

- 原生编辑 F0：`INTEGRATION_NOT_PHYSICALLY_VERIFIED`。
- F0 attention autotune：`BLOCKED_DEPENDENCY`（flash_attn/AITER 未安装）。
- K/V 连续化布局：`NO_ESTABLISHED_GAIN_IN_MODEL`。独立 attention 微基准在
  16512 token 有 30% cliff 且输出 bitwise，但 fresh 2752 A/B 中布局增量
  与时钟噪声不可区分；不进入交付默认。
- MLP 融合：`NO_GO_LOW_ROI`（Qwen 2.1 已融合 gate/up + SwiGLU）。
- KV cache 改造：未启用（原生精确前缀 cache 已存在，本轮未做内存策略变更）。
- HIP Graph / torch.compile：未作为候选（历史 1024² GPU busy 98.9%，上限不足）。

## 6. 稳定性

- 已计划的 30 条混合请求 Soak 若在 `evidence/STABILITY_*` 中标记 PASS，
  仅代表该窗口。
- 16 小时长稳：`PRODUCT_LONG_WINDOW_PENDING`。
- 取消、OOM 恢复、模型切换的完整产品回归未在真实 Runtime 上执行。

## 7. 集成

- 只提供 Adapter/自定义节点；未修改孟总 Runtime 源码。
- 安装可逆；但生产集成仍需孟总在真实产品分支上复核。
