# 孟总需要提供 / 确认的输入（PRODUCT_OWNER_REQUIRED_INPUTS）

本文件只记录真实阻塞项，不用来掩盖已完成的工作。

## 1. 产品源码访问（阻塞 F0 / 编辑集成）

任务下发的两个仓库在本环境无法读取：

| 仓库 | 结果 |
|---|---|
| `https://github.com/9zzg/Hardwear-Station-AMDTest` | `remote: Repository not found.` |
| `https://github.com/9zzg/moduoduo-Runtime-Image` | `remote: Repository not found.`（更早一次经出口代理返回 HTTP 503） |

历史证据版本需要的文件：

- `74b9cb36adb295304930b9ab1a37fd77f02f4acd : workers/comfy_nodes/qwen_f0.py`
- 三参考编辑工作流 JSON（Runtime 当前实际使用的那一份）
- `q21_target_fa` 独立实验源码（或其 commit）

**影响：**

- 无法对 F0 真实分派、`ref_latents` guard、Prefix/Reference Mask 做源码级
  RCA。
- 无法产出可直接应用到真实 Runtime 文件的 patch；当前只交付独立 Adapter
  契约，标记 `INTEGRATION_NOT_PHYSICALLY_VERIFIED`。
- 无法用真实 F0 基线重跑本轮的 GEMM 收益；本轮百分比全部相对
  `QIR20-REF-BF16-SDPA-W7900`（ComfyUI 0.43.0 + PyTorch SDPA）。

## 2. 目标硬件

- 一台真实的 AMD Radeon RX 7900 XTX 24GB Linux 机器（gfx1100）。
- 需要提供：GPU VBIOS、PCI BDF、VRAM、ROCm/torch/ComfyUI 版本、散热/功耗条件。

当前状态：`TARGET_HARDWARE_PENDING`。已交付
`scripts/qualify_rx7900xtx_linux.sh`，在该机器上自动重枚举 rocBLAS
solution、重跑 A/B 与像素门禁。**W7900 的 48GB 结果不能复制成 XTX 结论。**

## 3. F0 / AITER / Triton 冻结件

需要孟总提供产品实际使用的：

- F0（`FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`）的源码 commit、wheel 或
  Docker 内路径；
- `AITER_TRITON_ONLY`、`FLASH_ATTENTION_TRITON_AMD_AUTOTUNE` 的实际最终配置；
- Triton 版本。

本环境未安装 `flash_attn`，ROCm flash-attention 的 Triton 后端依赖 bundled
aiter，安装可能替换 Triton；为避免破坏已冻结的基线环境，本轮没有在产品
路径上安装。`configs/flash_attention_tuned.json` 状态为
`BLOCKED_DEPENDENCY`，没有伪造调优结果。

## 4. 原生编辑语义

需要孟总确认/提供：

- “原生编辑”使用的 checkpoint（Qwen-Image 2.1 本体还是 Edit 2511）；
- 参考图数量上限、Reference Token 放置顺序、RoPE id 规则；
- CFG=1 下编辑工作流的实际节点图；
- `ref_latents` 回退 SDPA 的保护条件存在原因（代码或说明）。

## 5. 产品级验收

- 人工盲测：当前 `HUMAN_REVIEW_PENDING`；
- 16 小时长稳：本轮未执行（GPU 资源与窗口限制），
  `PRODUCT_LONG_WINDOW_PENDING`；
- 72/108 组扩展质量集：仅完成本轮实际执行的分辨率组合；
- 24GB 显存策略：需要在真实 XTX 上验证（本卡 48GB，2752x1536 峰值
  33.5GB，不代表 24GB 可运行）。

## 6. 决策项

1. 是否批准 EXACT rocBLAS solution 表（bitwise、已物理验证）进入
   Runtime 默认路径。当前交付默认 `QIR20_EXACT_GEMM=auto`：仅在
   W7900-class 指纹匹配时启用，其他硬件 fail-closed。
2. 是否接受“相对 SDPA 基线”的收益，还是必须在 F0 基线上重测后再决策。
