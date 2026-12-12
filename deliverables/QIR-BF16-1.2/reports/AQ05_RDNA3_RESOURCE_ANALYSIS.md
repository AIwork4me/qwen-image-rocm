# AQ05 — RDNA3 编译器与资源悬崖分析（QIR-BF16-1.2-M2，E0011）

**日期**: 2026-12-12　**性质**: **STATIC_RESOURCE_ESTIMATE**（编译产物 + ISA 反汇编；非 GPU Hardware Counter）　**产物**: `aq05_compile.jsonl` + `aq05_artifacts/`（ttir/ttgir/llir/hsaco/isa 全层级）+ `KERNEL_RESOURCE_MATRIX.csv`

## 1. 方法

- `JITFunction.warmup()` 纯编译（不执行内核）——含 stages=4/5 危险配置的静态分析，
  严守 §3.2"不重跑"红线；
- Triton 3.9 → ttir/ttgir/llir → hsaco（ELF amdgpu）→ `/opt/rocm/llvm/bin/llvm-objdump`
  ISA 反汇编；
- 资源指标：`n_regs`（VGPR）、`n_spills`、`metadata.shared`（LDS）+ ISA 指令计数
  （`aq05_isa_analyze.py` 归并编码后缀）。

## 2. 资源曲线（因子 × num_stages）

| 配置 | VGPR | Spill | LDS | scratch 指令 | s_waitcnt |
|---|---:|---:|---:|---:|---:|
| E0M0 s1 | 256 | 9 | 32KB | 4 | 79 |
| E0M0 s2(=v1) | 256 | 140 | 32KB | 196 | 154 |
| E0M0 s3 | 256 | 66 | **64KB** | 242 | 334 |
| E0M0 s4 | 256 | **469** | 32KB | **1050** | 630 |
| E0M0 s5 | — | — | — | **COMPILE_RESOURCE_REJECTION: LDS 128KB > 64KB hw limit** | |
| E1M1 s2 | 256 | 168 | 32KB | 537 | 501 |
| **E1M1 s3(冠军)** | 256 | 139 | **64KB** | 610 | 782 |
| E1M1 s4 | 256 | **538** | 32KB | **1760** | 1354 |
| E1M1 s5 | — | — | — | COMPILE_RESOURCE_REJECTION（同上） | |

## 3. §3.2 stages=4 悬崖根因（正式闭环）

1. **所有配置 VGPR=256 = RDNA3 每 wave 硬上限**——寄存器压力已经顶格；
2. stages=3 → LDS staging 64KB（恰好 = gfx1100 工作组 LDS 上限，双缓冲满配），
   spill 139–168（可控）；
3. stages=4 → 编译器放弃部分 LDS staging（回落 32KB），改用**寄存器+scratch 溢出**：
   spill 469–647（3.3–4.7×）、scratch 指令 1050–1945 条（2.3–3.2×）；
4. scratch 往返 = 显存级延迟 → 实测 3.9× 性能劣化（E0008）——**静态证据与实测吻合**；
5. stages=5 → LDS 需求 128KB 直接超硬件上限，编译期拒绝。

**分类学落位**：stages=4 = `PERFORMANCE_CLIFF`（资源压力型）；stages=5 =
`COMPILE_RESOURCE_REJECTION`。均非设备故障（AQ01 时间线：E0008 rc=0、VRAM 正常恢复）。

## 4. 三因子的 ISA 证据（AQ04 归因的指令级验证）

**E 因子（exp2）**——E0M0s2 vs E1M0s2：

| 指标 | E=0 | E=1 | 差异 |
|---|---:|---:|---|
| v_mul_f32 | 237 | 191 | **−46**（log2e 预乘消失） |
| v_cndmask_b32 | 679 | 456 | −223（选择路径简化） |
| 总指令 | 4827 | 4279 | −11% |

机制确认：**AMD `v_exp_f32` 硬件指令本身就是 2^x**——`tl.exp` 下降低为
mul(log2e)+v_exp_f32，`tl.math.exp2` 直接 v_exp_f32。E 因子收益 = 每个 softmax
元素省一次向量乘 → 实测 −3.1%（小而真实）。**exp2 不改变指数计算指令本身**，只改
输入缩放路径——这也是 E 因子只影响舍入位级（AQ06 逐位矩阵）而非数值量级的根源。

**P 因子（流水）**——循环按 stages 完全展开：v_wmma = 128×stages（s1:64→s4:256，
E1M1: 128→512），ds_load 相应倍增。收益来自 loads-WMMA 重叠（s_waitcnt 增多但
等待发生在计算覆盖下）。s3 为甜点：LDS 双缓冲满配 + spill 未失控。

**M 因子（免掩码）**——E0M0 vs E0M1 同 stages：总指令近乎翻倍（两个循环体），
但全块循环体内无边界掩码选择；收益 = 主循环每 tile 省掩码比较/选择与更紧的调度。

## 5. Tile 扫描（AQ08 注册表资源列，BM×BN×warps @ E1M1s3）

| 配置 | Spill | LDS | 备注 |
|---|---:|---:|---|
| 128×64×8（冠军） | 139 | 64KB | 唯一 LDS 满配 + spill 可控 |
| 128×32×8 | 86 | 32KB | 次优（E0008 75.5ms） |
| 128×64×4 | 623 | 64KB | 4 warps 寄存器饥荒 |
| 256×64×8 | 513 | 64KB | BM256 spill 失控（E0008 144ms） |
| 256×128×4 | — | — | COMPILE_RESOURCE_REJECTION（LDS>64KB） |
| （全表见 KERNEL_RESOURCE_MATRIX.csv） | | | |

**注册表规则（写入 dispatcher）**：LDS>64KB 的配置编译即拒；spill>300 静态预判为
劣化配置，永不选择；stages=4 同列。

## 6. 裁决

```
AQ05_RESOURCE_ANALYSIS_GATE = PASS
- stages=4 悬崖根因闭环：VGPR 256 饱和 → spill/scratch 3-5× （静态证据与 3.9× 实测吻合）
- stages=5 = COMPILE_RESOURCE_REJECTION（LDS 128KB > 64KB）
- E/P/M 三因子的 ISA 级机制全部实证（v_exp_f32=2^x；wmma=128×stages 展开；免掩码省选择）
- 全部指标标注 STATIC_RESOURCE_ESTIMATE；IR/ISA 产物存档 aq05_artifacts/
```
