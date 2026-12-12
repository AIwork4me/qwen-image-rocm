# QAF03–QAF05 — F0 身份验证与 GPU Dispatch 真实性（裁决记录）

日期：2026-12-12 · 任务书 §4（Phase 1，本 Mission 最重要前置门禁）

## QAF03 真实 F0 身份 — 终态：BLOCKED_BY_ASSET_ACCESS（复核维持）

复核行动（2026-12-12 18:31–18:33 +08:00）：

| 检查项 | 结果 |
|---|---|
| `gh api repos/9zzg/moduoduo-Runtime-image` | HTTP 404（私有/不可见，与 M2 AQ02 一致） |
| `gh api repos/Hardwear-Station-AMDTest` | HTTP 404（私有/不可见） |
| `gh api repos/AIwork4me/qwen-image-rocm` | 存在，admin/push 权限（交付仓，非 F0 源） |
| 本地磁盘 F0 资产搜索（Meng/image 目录树） | 仅命中本方任务脚本（F01=产品安全任务编号，非 F0 资产）；无 F0 kernel/binary/commit |
| 历史记录 | M2 AQ02 结论：F0 源码从未物理获得（合同状态 F0_PRODUCT_BASELINE_PENDING） |

**F0 的确切实现名称 / Source repository / commit / tile / wavefront / stages / 精度 / autotune / dispatch 条件 / 二进制 SHA-256：全部 UNKNOWN（资产未获得，无法审计）。**

按任务书 §4 处理规则执行：
- `F0_HEAD_TO_HEAD = BLOCKED`。
- 继续全部独立可执行的 A7 科研验证（本 Mission 其余全部任务）。
- 统一 benchmark adapter 已存在并复核：`deliverables/QIR-BF16-1.2/release/native_linux/f0ab_compare.py`
  （F0 经 `QIR_F0_HOOK` 环境变量注入 `f0_attention(q,k,v)`；无 F0 时 --self-test 显式标注 NOT_F0）。
- 公开参考实现引入并显式命名：`F0_PROXY_PUBLIC_SUBQUAD`（=R0，ComfyUI 0.43.0 b5a4321 sub_quad
  忠实移植）。**R0 不是 F0**；对 R0 的一切加速比不得被表述为"优于孟总 F0"。
- 历史跨平台 F0 参考线（Native Linux）仅作上下文引用，明确标注 CROSS_PLATFORM_REFERENCE。
- 解除阻塞最小条件：孟总授权 F0 源码访问，或在产品机执行
  `release/native_linux/native_linux_benchmark.sh f0ab`（含 QIR_F0_HOOK 注入）自测。

## QAF04 F0 WSL2 移植资格 — NOT_APPLICABLE

无 F0 二进制/源码 → 无移植对象。若未来获得：优先原样运行；兼容性修复须独立 patch +
算法/精度/tile 不变性证明；任何性能参数改动降级 F0-PORT。

## QAF05 GPU Kernel Dispatch 真实性 — PASS（非注入证据链，E0022）

Profiler 限制声明：rocprof 注入在本机有 hipErrorIllegalAddress 前科（attrib_run），
SAFETY_POLICY v2 规定 `rocprof_default: disabled`、独立门禁方可启用 → 本 Mission 采用
非注入交叉证据，满足任务书"Profiler 不可用时，记录具体限制，采用其他独立证据交叉验证"。

证据（E0022 pilot，全部落盘 `~/qir/a7_f0/evidence/E0022_*` + 镜像 repo raw_results）：

1. **R0 路径真实性（torch op 计数探针）**：monkeypatch 计数 baddbmm/bmm/SDPA：
   BDU 3/3/0、UPL 9/9/0、BDA 19/19/0、RLG 37/37/0 —— 计数随 KV 分块数线性增长
   （KV/1024 + 1），**SDPA 恒 0 → 无 flash/efficient 静默回退，确为分块物化路径**。
2. **A7 路径真实性（反向计数 + 编译缓存）**：A7 调用期间 baddbmm=0、bmm=0、SDPA=0
   → 不调用任何 torch attention 算子；Triton 编译缓存出现 `_fa_fact_fwd` 条目，
   冷 JIT T0=1.33s / T4=1.84s / T7=5.10s（三配置独立编译，.hsaco SHA-256 留档）。
3. **后端互不串扰**：R0 运行不产生 Triton kernel 缓存增长；A7 运行不触发 torch
   attention 原子操作。两者时间签名量级不同（R0 RLG 187ms vs A7 75-89ms）。
4. **CPU fallback 排除**：全部张量与输出驻留 CUDA（torch.cuda 语义 + 计时用 HIP Event）；
   Triton kernel 无法在 CPU 执行（编译目标 gfx1100，E0011 ISA 证据在案）。
5. **T0/T4/T7 配置互异**：编译缓存三入口（constexpr USE_EXP2/MASK_ELIM/stages 不同），
   与 E0011 静态资源证据（VGPR/LDS/spill 差异）互相印证。

结论：无 silent fallback、无 CPU fallback、无后端互调。**正式 PASS**（证据等级：
非注入计数 + 缓存 + ISA + 时间签名四方交叉）。
