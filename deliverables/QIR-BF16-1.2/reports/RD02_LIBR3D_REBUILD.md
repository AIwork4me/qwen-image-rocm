# RD02 — libr3d 重建与独立内核提取（QIR-BF16-1.2-M2 状态）

**日期**: 2026-12-12　**状态**: `RADIANCE_STANDALONE_KERNELS = INVENTORY_COMPLETE / EXTRACTION_PENDING`

## 1. 环境事实（本轮实测复核）

- WSL 系统 ROCm = **7.2.4**（`/opt/rocm` → rocm-7.2.4）；torch 2.14 的 10.2 栈为 wheel 自带；
- Radiance 2.9.0 源码树（~/qir/src/radiance-2.9.0）**已应用 1.1 时期的
  attn_prefix_self 注册补丁**（r3d_rows.cpp 含 halo_rad_attn_prefix_self 行）；
- 既有构建产物完好：`build/radiance_home/kernels/` 下 **80 个 libr3d gfx1100 设备
  code object**（`libr3d.so.N.hipv4-amdgcn-amd-amdhsa--gfx1100`）+ 59 个 host 桩 +
  libgeneric 139 个 hipv4 fatbin + radiance/r3d_selftest/rad-info 二进制。

## 2. "ROCm 10.2 重建"的诚实评估

- 任务书设想的 10.2 工具链在 WSL 不存在（10.2 仅存在于 torch wheel 内，无独立
  hipcc/clang 工具链）；
- 可行路径 A：**7.2.4 官方工具链重建**（Radiance 官方支持栈，E0002 已证明可编译
  gfx1100 ISA）——重建非瓶颈，产物与现存 build 等价；
- 可行路径 B：**code object 直接提取**——radiance_home/kernels 的独立 fatbin 本身
  就是"独立 Code Object"（无需重建即可 dlopen/hipModuleLoad）；torch-10.2 进程加载
  gfx1100 code object v4 的兼容性需一次实验确认（HIP 运行时向前兼容通常成立）；
- **G7（Radiance 原生 BF16 GEMM 同机基准）= NOT_RUN**：需上述加载路径打通 +
  RadArgs ABI 编组（r3d_plugin.h 已审阅）。

## 3. 已完成 / 待办

| 项 | 状态 |
|---|---|
| 源码 + 补丁状态核验 | ✅ |
| 构建产物盘点（80+59 libr3d 对象） | ✅ |
| fatbin 符号级定位（哪个 .N 含 attn_prefix_self / vocab_bf16_wmma） | ⏳ llvm-objdump --syms 对 hipv4 fatbin 不直接可读，需 hip 文档化工具或 rocr 装载后枚举 |
| 独立 HIP 调用 harness（G7/A5/A6） | 未开始（下一步：hipModuleLoad 一个 fatbin + RadArgs 编组） |
| /dev/kfd 专属服务依赖 | WSL 走 /dev/dxg（1.1 三补丁既证）；不伪造 kfd |

## 4. 裁决

```
RADIANCE_NATIVE_GEMM_GATE (G7)     = NOT_RUN（加载路径与 ABI 编组已明确，无技术死锁）
RD02 交付                           = 产物盘点 + 双路径评估 + 精确待办清单
```
