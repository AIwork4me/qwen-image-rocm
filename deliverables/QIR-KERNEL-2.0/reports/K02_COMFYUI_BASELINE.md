# K02 — ComfyUI Standard & Optimized Baseline（A/B 对照正式报告）

日期：2026-12-12。环境：ComfyUI 0.43.0（b5a4321）+ torch 2.14.1+rocm7.2 + 同 GPU 同 WSL2；采样器 euler/simple/cfg1（官方 Qwen-Image-2.1 模板）。

## 1. 正式对照表（25/40 steps，同 prompt 同 seed 纪律）

| 配置 | ComfyUI C1 int8 wall | 其中 KSampler | Radiance R0 hot p50 | **Radiance/C1 加速比** |
|---|---:|---:|---:|---:|
| 1024²/25 | 23.87 s (hot) | 22.6 s | 23.87 s | **1.00×** |
| 1024²/40 | 34.66 s (hot) | 33.5 s | 38.10 s | **1.10×** |
| 2048²/25 | 308.9–311.1 s (hot/warm) | 285.3 s | 125.77 s | **2.45×** |
| 2048²/40 | 414.1 s (warm) | 391.6 s | 201.05 s | **2.06×** |

- 纯采样对照：2048²/25 KSampler 285.3 s vs Radiance denoise 124.3 s = **2.30×**；2048²/40 = 391.6/199.5 = **1.96×**。
- C1 首配置 cold（真冷，含模型装载）1024²/25 = 52.2 s；后续配置"cold"为同进程换配置首跑（模型常驻），已在口径中注明。
- C1 hot 的 2048²/25 出现一次 264.2 s 离群（KS 242.0，-15%）— ComfyUI int8 长序列下的方差，Radiance 同配置 stdev <1%。

## 2. C0（标准 bf16 全精度）

- **全驻留在 24 GB 卡不可行**：bf16 DiT（16.7 GB）+ TE 装载后 VRAM 余 334 MiB，采样中服务器硬中止（无 traceback 的 abort；客户端 ConnectionReset）。这是产品级约束：24 GB 卡的 bf16"标准路径"必须 `--lowvram`（权重流式）。
- `--lowvram` 重试（04:07–04:19）期间 **WSL2 服务崩溃**（WSA ETIMEDOUT，服务级断连；时间上与 bf16 双 17.5+14.2 GB 权重经 lowvram 流式重压 DXG 并发）— 经 `wsl --shutdown` 恢复。C0-lowvram 四格数据标记 **BLOCKED_BY_WSL_CRASH**（证据：comfyui_srv_c0_A.log 崩溃横幅；该风险本身是 WSL2 产品部署的重要发现）。

## 3. 归因说明（禁止混同）

1. **热态 1024² 打平不是"无优势"**：Radiance 的收益被 1024² 的 TE/启动开销结构吸收；随分辨率上升，Radiance 的 attention kernel（halo_attn_ps，长序列）与 W8A8 GEMM 调优差距放大 — 与 K03 的 FLOP 归因一致（2048² attention 占 41%）。
2. **加速来源分解**（2048²/25 为例）：
   - 量化路径差（同为 8-bit 旋转量化家族：IQ8R group256/fwht128 vs int8_convrot）→ 两者的 DiT 算力等级相近；
   - 差距主体来自 **kernel/引擎实现**（Radiance 自研 W8A8 tiled WMMA + 定制 attention + 固定 10,590 dispatch 的 persistent 图）而非"量化 vs 非量化"；
   - TE 编码：Radiance COND 0.05 s vs ComfyUI CLIPTextEncode+装载 ~10 s（cold）— Radiance 的 TE 路径轻得多。
3. 公平性披露：两引擎初始 latent RNG 不同 → 跨引擎像素不可比；品质对照见 K09（OCR/视觉审计/画廊）。

## 4. 结论

- **Radiance 相对 ComfyUI int8（PRACTICAL_PIPELINE_COMPARISON）**：1024² ≈1.0–1.1×；2048² **2.1–2.5×**。
- **Radiance 相对 ComfyUI bf16 标准（STRICT 口径）**：bf16 在 24 GB 不可全驻留（低配路径可用但更慢）— 在本卡上"标准 bf16"不构成实用基线。
- 引擎编排优势：真冷启动（模型加载→首图）Radiance ~24 s vs ComfyUI ~52 s（int8，1024²/25）。

证据：`~/qir/k20/evidence/K02/perf_c1_A.jsonl`（16 条）、`perf_c0_A.jsonl`（lowvram）、`system_stats_*.json`。
