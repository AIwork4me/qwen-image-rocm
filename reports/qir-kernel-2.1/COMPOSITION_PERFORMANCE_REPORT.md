# Q24/Q25 组合性能报告（2026-12-09 证据纠错版）

所有数字来自真实 W7900 + ComfyUI BF16 + 冻结 conditioning 的 A/B/C/D 实验。
A=Stock，B=EXACT GEMM，C=Conv2D VAE，D=Combined。时间为同步墙钟（秒）。

> **纠错声明**：旧版“所有分辨率交互项绝对值 < 0.25 s”的说法已撤回。
> 逐配置交互状态见 `COMPOSITION_INTERACTION_ANALYSIS.md` 和
> `reports/qir-closure-2.2/RECOMPUTED_COMPOSITION_SCOREBOARD.csv`。
> 2048×2048/24 的 14.398% 是带顺序/allocator 混杂的 A/D 观测；
> 2.507% 是用 B+C−D 重构 baseline 的估计值，不是独立测量。
> 2048×2048/24 不作为商品化收益宣传，状态为
> `NOT_ESTABLISHED_CONTROLLED_REMEASUREMENT_REQUIRED`。

## Q24 分辨率矩阵

| Resolution | Steps | A Stock | B GEMM | C VAE | D Combined | Reduction | Interaction | Interaction status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1024x1024 | 24 | 38.7566 | 32.9395 | 38.3721 | 32.3872 | 16.434% | 0.1678 s | NEAR_ADDITIVE_OBSERVATION |
| 1024x1024 | 40 | 63.9391 | 53.7584 | 63.2939 | 53.3598 | 16.546% | -0.2466 s | NEAR_ADDITIVE_OBSERVATION |
| 1536x1152 | 24 | 75.8565 | 66.9872 | 75.2956 | 66.4619 | 12.385% | -0.0356 s | NEAR_ADDITIVE_OBSERVATION |
| 1920x1088 | 24 | 96.4021 | 86.8640 | 95.6404 | 86.1391 | 10.646% | -0.0368 s | NEAR_ADDITIVE_OBSERVATION |
| 2048x1536 | 24 | 172.5267 | 160.4204 | 171.7728 | 161.8582 | 6.184% | -2.1917 s | NEGATIVE_INTERACTION_OBSERVATION |
| 1536x2048 | 24 | 172.5312 | 160.3480 | 175.3483 | 159.7953 | 7.382% | +3.3698 s | POSITIVE_INTERACTION_OBSERVATION |
| 2048x2048 | 24 | 319.8335* | 278.2938 | 276.3141 | 273.7837 | 14.398%* | -39.0093 s | CONFOUNDED_MEASUREMENT_ORDER_ALLOCATOR |
| 2752x1536 | 24 | 279.1725 | 264.1100 | 277.4120 | 265.9081 | 4.751% | -3.5586 s | NEGATIVE_INTERACTION_OBSERVATION |

\* 2048×2048 的 A 有两份原始记录：C07=323.2156 s，C07b-clean=319.8335 s。
14.398% 使用 clean A；2.507% 使用 B+C−D=280.8242 s 的重构 baseline。两者均
受顺序/allocator 敏感性影响，不是受控商品化收益。

- 8 个分辨率/步数配置的最终图像像素与 latent 均为 256-bit 精确一致
  （历史 Q24/Q26 receipts；见 `delivery/qir-kernel-2.1/evidence/`）。
- 这些是 W7900 冻结 BF16 SDPA 参考路径的 GPU pipeline 结果，不是孟总真实 F0
  的端到端收益，也不是完整用户 E2E。
- 2048×2048/24 的 GEMM 为 stock fallback（16384 tokens 不在 15-shape 表内），
  该点主要体现 VAE 收益；不得把 14.398% 或 2.507% 作为宣传数字。

## Q25 高分辨率 40 步

| Resolution | Steps | A Stock | D Combined | Reduction | Peak MiB | Pixel exact | Latent exact |
|---|---:|---:|---:|---:|---:|---|---|
| 1920x1088 | 40 | 154.62 | 141.58 | 8.434% | 23541.3 | True | True |
| 2048x1536 | 40 | 280.44 | 262.78 | 6.297% | 27941.3 | True | True |
| 2048x2048 | 40 | 523.44 | 511.87 | 2.211% | 32361.2 | True | True |

- 40 步数据为实际 40 步运行，不是 24 步外推。
- 显存为 20 ms sysfs 采样观测峰值（SAMPLED_OBSERVED_PEAK），不是硬件精确峰值；
  2048 级配置超过 24 GiB，因此不能据此宣称 RX 7900 XTX 24GB 准入。
