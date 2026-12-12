# PERFORMANCE — 正式 25/40 Steps 数据（全部真实测量）

更新：2026-12-12（随通宵批次滚动更新；最终版以 MENG_EXECUTIVE_SUMMARY_CN 为准）

## 1. Radiance（R0 Frozen，IQ8R，WSL2）— Phase A 完整

| 配置 | cold | warm | hot p50 | denoise p50 | n(hot) | PNG SHA（全程一致） |
|---|---:|---:|---:|---:|---:|---|
| 1024²/25 | 23.740 s | 23.848 s | **23.817 s** | 23.361 s | 2 | b562366a57bf6640 |
| 1024²/40 | 37.709 s | 37.776 s | **38.092 s** | 37.669 s | 2 | 9de9c9181311459d |
| 2048²/25 | 137.321 s | 137.686 s | **137.500 s** | 135.900 s | 2 | f34c541b0352212f |
| 2048²/40 | 217.673 s | 218.208 s | **219.179 s** | 216.897 s | 2 | 90612f4f024aab30 |

- Phase B 扩样（3 cold/2 warm/10 hot）进行中；1024²/40 的 B 阶段 cold 37.8/37.9 s、SHA 不变。
- 阶段分解（p50）：COND 0.05–0.06 s；DECODE 0.30–0.31 s（1024²）/1.26–1.32 s（2048²）；其余为 denoise。
- 冷启动结构：进程→health 15.5 s（含模型加载 8.7–11.6 s）→首图；模型加载时间单独记录于 cold_detail.jsonl。
- 峰值驻留：24,222–24,225 MiB ≈ 23.66 GiB（= 24,536 − vfree_min 311–314）。

## 2. ComfyUI C1（int8_convrot，同 25 步 euler/simple/cfg1）

| 配置 | cold wall | 其中 KSampler | 其中 TE 装载 | 其中 TE 编码 | 状态 |
|---|---:|---:|---:|---:|---|
| 1024²/25 | 44.2 s | 28.6 s | 8.7 s | 1.3 s | ✓（warm/hot 由 chain2 补全中） |
| 1024²/40、2048²/25、2048²/40 | — | — | — | — | 排队 |

- 首轮 warm/hot 因 ComfyUI 图缓存陷阱失效（同 seed=缓存命中秒回），已改偏移 seed 重测 — 数据以重测为准。

## 3. ComfyUI C0（bf16 全精度）

- **全驻留在 24 GB 卡上不可行**：bf16 DiT 16.7 GB + TE 装载后 VRAM 剩 334 MiB，采样中服务器硬中止（无 traceback 的 abort；客户端 ConnectionReset）。这是真实产品约束，非测试错误。
- --lowvram 重试由 chain3 排队（该配置才是 24 GB 卡上的"标准"bf16 路径）。

## 4. 初步加速比（1024²/25，cold 对 cold，补全后以 hot p50 对 hot p50 更新）

- Radiance 23.7 s vs ComfyUI C1 44.2 s（cold 含各自模型装载）→ **≈1.86×**
- 稳态口径待 chain2 完成后计算（Radiance hot 23.8 s vs ComfyUI C1 hot 待测）。

## 5. 附加性能事实

- 步数线性：denoise 比值 0.624/0.627（理论 25/40=0.625）。
- 分辨率：tokens ×3.85 → 每步 ×5.82（attention 二次项贡献，见 K03 §3）。
- 有效吞吐：76.2 TOPS（1024²）/ 72.4 TOPS（2048²），int8 峰值利用率 40%。
- Host 提交间隙 0.06–0.41% — Runtime 非瓶颈。
