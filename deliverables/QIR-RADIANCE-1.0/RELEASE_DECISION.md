# QIR-RADIANCE-1.0 — 发布与准入决策

日期：2026-12-11
决策：**Decision C — RDNA3 / 平台移植 + 原生 Linux 验证（RDNA3_PORT_REQUIRED）**

---

## 1. Gate 结果

| Gate | 内容 | 结果 | 依据 |
|---|---|---|---|
| **G0** | WSL GPU Qualification | **PASS** | R00：gfx1100 识别、HIP kernel、H2D/D2H、BF16/FP16 GEMM、event timing、数值校验 |
| **G1** | Radiance Build Qualification | **PASS** | R02：2.9.0 gfx1100 构建，608 步，libr3d 80 个 / libgeneric 59 个 gfx1100 bundle |
| **G2** | Full GPU Compute Qualification | **BLOCKED** | R03：AQL `open("/dev/kfd")` 失败；libr3d `rad_plugin_open` 返回 -18 |
| **G3** | Numerical Qualification | **PARTIAL** | R00 GEMM 与 rocBLAS 数值通过；R04 的 `attn_prefix_self` row 数值 NOT_RUN |
| **G4** | Performance Qualification | **NOT_RUN** | R05：无引擎级生成；B01–B08 全部未执行 |
| **G5** | Quality Qualification | **NOT_RUN** | R07：无图、无中间张量、无配对比较 |
| **G6** | Technology Transfer Qualification | **PARTIAL** | R08：源码级矩阵、R04 补丁、脚本/文档；无独立产品 A/B |
| **G7** | Native Linux Production Qualification | **NOT_RUN** | 本机只有 WSL2，没有原生 Linux + amdgpu 环境 |

不得把 G2/G4/G5/G7 标为 PASS；本包没有这样做。

---

## 2. 为什么是 Decision C，而不是 A/B/D

### 不是 A（RADIANCE_ENGINE_CANDIDATE）
- 引擎没有完成一次图像生成；
- 没有性能、没有品质、没有原生 Linux；
- 24 GB 是否容纳 1024²/2048² 未验证。

### 不是 B（KERNEL_TRANSFER_CANDIDATE）
- 没有一项技术完成独立产品基线 A/B；
- 不能把“源码存在”当作“可迁移收益”；
- 只有候选（VAE NHWC conv2d、gemm_nt_bias、conditioning KV cache），但未验证。

### 不是 D（NO_PRODUCT_ADVANTAGE_ESTABLISHED）
- 还不能断定没有优势：GPU 准入 PASS、上游 16/17 算子已解决、最后 1 个 row 已补；
- 阻塞是平台层，不是产品价值层；
- 正确结论是“需要移植/原生验证”，不是“没有价值”。

### 是 C（RDNA3_PORT_REQUIRED）
- 存在明确的平台相关缺失：
  1. AQL 设备后端依赖 KFD（WSL 不可用）；
  2. libr3d 能力探测依赖 KFD sysfs；
  3. `attn_prefix_self` 注册缺口（已补）。
- 剩余工作可枚举、可估算、可验收；
- 技术价值仍在，但当前不能形成完整产品候选。

---

## 3. 决策 C 的工作包

### C0（P0）原生 Linux 准入
- 目标机：原生 Linux + amdgpu 驱动 + RX 7900 XTX；
- 验收：`/dev/kfd` 存在；`rocminfo` 识别 gfx1100；Radiance 构建；`debug-graph` 不 abort；
- 这直接回答“是不是 WSL 独有问题”。

### C1（P0）算子注册与 dispatch
- 应用 `patches/0001-libr3d-register-attn-prefix-self.patch`；
- `debug-graph` 检查 17/17 → device row；
- 若有其他 host fallback，逐个记录 op/dtype/shape。

### C2（P1）24 GB 显存可行性
- IQ8R 1024²/20 步先跑通；
- 记录峰值 VRAM、OOM、swap、host RSS；
- 2048² 若 OOM，记录 UNSUPPORTED，不降分辨率。

### C3（P1）数值与品质
- R04 的 row 数值测试（selftest case）；
- 24 prompts × 3 seeds × 2 分辨率；
- 冻结阈值与统计方法。

### C4（P1）公平 A/B
- 同 WSL/原生环境的 ComfyUI Baseline A/B；
- 同初始 latent；无法对齐则标 `CROSS_ENGINE_COMPARISON_WITH_CONFOUNDERS`。

### C5（P2）WSL HSA 后端（可选）
- 仅当产品需要 WSL 研发/演示时；
- 替换 KFD 队列/显存/事件为 HSA；
- 改 libr3d 能力探测为 HIP gcnArchName；
- 风险高，不应阻塞原生 Linux 产品。

---

## 4. 发布建议

- **不发布“Radiance 在 7900 XTX 上可替代 ComfyUI”的结论。**
- **可以发布**：
  - R00 GPU 准入数据；
  - R01 上游 16/17 算子覆盖复审；
  - R02 gfx1100 构建/模型冻结；
  - R03 KFD 根因；
  - R04 一行注册补丁；
  - R08 技术候选矩阵（全部标注 NOT_RUN 收益）。
- **产品分支不合并 main**；保留本分支与补丁供评审。

---

## 5. 重新评估条件

满足以下全部后，可把 Decision C 升级为 A/B：
1. 原生 Linux G7 PASS；
2. G2 PASS（17/17 device dispatch，无静默 CPU fallback）；
3. G3 PASS（每个修改 kernel 有数值报告）；
4. G4 有可重复的公平加速比；
5. G5 品质非劣效；
6. 24 GB 下 1024²/2048² 至少一个产品配置可交付。

在此之前，任何“加速”“无损”“可替代”表述都不成立。
