# AQ02 — 同机同栈 F0 对照（QIR-BF16-1.2-M2）

**日期**: 2026-12-12　**裁决**: `SAME_STACK_F0_GATE = BLOCKED_BY_ASSET_ACCESS`

## 1. 门禁要求回顾

在 WSL2 / RX 7900 XTX / ROCm 10.2 / 相同 BF16 Q/K/V / 相同布局 / 相同掩码语义 /
相同计时边界下复现孟总 F0，产出同机同栈 A/B。禁止用普通 FlashAttention 冒充 F0，
禁止用跨平台历史数据填补本门禁。

## 2. F0 源码获取尝试（本轮实测）

| 尝试 | 结果 |
|---|---|
| `git clone https://github.com/9zzg/moduoduo-Runtime-Image` | **Repository not found**（私有；GitHub 连通性本身正常——远端有应答） |
| `git clone https://github.com/9zzg/Hardwear-Station-AMDTest` | **Repository not found**（私有） |
| 本机产品侧副本（`Desktop/image/phase2-comfyui`） | 原版 ComfyUI 0.43.0，custom_nodes 为空——无 qwen_f0.py / QwenImage21Cache |
| 本仓库历史交付 | `delivery/qir-kernel-2.1/F0_INTEGRATION_CONTRACT.md`：`F0_PRODUCT_BASELINE_PENDING`——F0 commit、qwen_f0.py、私有依赖、产品基线**从未物理获得**（2.0/2.1 任务即如此） |
| gh CLI（AIwork4me 账号） | 已登录，但对 9zzg 私有仓无授权 |

## 3. F0 已知信息与环境清单（全部标注证据等级）

| 项 | 值 | 证据等级 |
|---|---|---|
| F0 定义 | 孟总产品 worker 的 Triton/AITER FlashAttention 路径 | 历史任务书转述，**未读源码** |
| 历史性能（Native Linux） | BDU 4.164 / UPL 17.278 / BDA 36.202 / RLG 84.661 ms | 孟总历史数据（跨平台参考，非同机） |
| Autotune 设置 / Tensor Layout / Scale / Mask / 派发条件 | 未知 | **未核实**（无源码） |
| AITER / FlashAttention commit | 未知 | **未核实** |
| BF16 Probability 舍入位置 | 未知（AQ06 需此项做 E0/E1 判定） | **未核实** |

完整机器可读清单：`F0_ENVIRONMENT_MANIFEST.json`。

## 4. 对照组状态

| 组 | 状态 | 原因 |
|---|---|---|
| F0-EXACT | **NOT_RUN** | 源码不可得（私有仓库 + 无授权） |
| F0-10.2 | **NOT_RUN** | 同上（无源码可做兼容适配） |
| F0-TUNED | **NOT_RUN** | 同上 |
| A7-V1 / A7-V2 | 已测（E0007/E0008/E0009/E0010） | 自研路线完整推进 |

源码级根因分析、最小兼容补丁等步骤均以**拥有源码**为前提；当前阻塞点在最上游的
资产访问，非技术兼容性。按任务书：保留 BLOCKED 状态，不阻塞其他任务，
不用跨平台数据冒充同机结论。

## 5. 解锁路径（按优先级）

1. **孟总授权只读访问**：给 AIwork4me 账号加 9zzg 两仓 collaborator，或提供
   qwen_f0.py + 依赖清单 + F0 commit hash 的压缩包；
2. **孟总自测**：M2 交付的 `native_linux_benchmark.sh`（PT05）在其 Native Linux
   产品机上直接跑 F0 vs A7 v2 同机 A/B（最终正式路径，本任务书 N02 阶段）；
3. 退而求其次：孟总提供 F0 的 kernel 配置与 AITER commit，本侧重建等价环境复现
   （仍需标注 F0-10.2 而非 F0-EXACT）。

## 6. 对其余任务的影响与隔离

- 历史F0参考线（4.164/17.278/36.202/84.661ms）继续仅作**跨平台量级参考**标注，
  不进入任何"同机加速比"结论；
- AQ03/AQ04/AQ05/AQ06 的同机结论全部以 **v1↔v2 内部配对**为基准，不依赖 F0；
- 表 A（最终汇报）F0 同机列将标 `BLOCKED`，不填历史数据。
