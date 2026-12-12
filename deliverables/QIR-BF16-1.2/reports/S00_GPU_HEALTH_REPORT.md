# S00 — GPU Health Report（QIR-BF16-1.2）

**日期**: 2026-12-12 11:42–11:55 (+08:00)　**前置**: S01 安全监督器全门禁通过后执行（任务书 §7 顺序要求）
**执行方式**: 受监督实验 E0001（torch 电池）+ E0002（hipcc/ISA 电池），单 GPU Worker 串行，宿主机侧 1Hz 观察者在档

## 门禁记录（两项实验均先过 8 项预检门禁）

```
CIRCUIT_BREAKER / SINGLE_WORKER / HEARTBEAT / EVIDENCE_PERSISTENCE /
WORKSPACE_BOUND(64MiB,0MiB) / MEMORY_PREFLIGHT(增量 239MiB,23MiB ≤ 256MiB；
总量 828MiB,317MiB ≤ min(设备余量, headroom)) / LOAD_BOUNDARY / HOST_MEMORY — 全 PASS
```

## 七项电池结果

| # | 任务书项目 | 实验 | 结果 | 关键数值 |
|---|---|---|---|---|
| 1 | 低显存 HIP Allocation/Free | E0001 | **PASS** | 8×32MiB 分配/释放，同步正常 |
| 2 | 小型 BF16 Elementwise | E0001 | **PASS** | 1MiB 元素，逐步 BF16 舍入参考逐位一致（mismatch=0） |
| 3 | 小型 BF16 GEMM | E0001 | **PASS** | 512³ vs CPU 参考 rel_l2=1.66e-3（BF16 舍入量级），max_abs=0.2495 |
| 4 | HIP Event 计时 | E0001 | **PASS** | 2048³ bf16 mm 均值 0.47ms = 36.55 TFLOPS（小阵非峰值口径） |
| 5 | GPU Code Object 加载 | E0002 | **PASS** | hipcc gfx1100 编译→链接→加载→`SMOKE_KERNEL_RUN rc=0 (no error)` |
| 6 | GPU ISA 反汇编 | E0002 | **PASS** | `.amdgcn_target gfx1100`；BF16 数据通路实证：`global_load_u16`×2 + `global_store_d16_hi_b16` + 4 条 bf16 相关指令 |
| 7 | 重复小型 GPU 请求 | E0001 | **PASS** | 32 次分配/计算/释放循环零错误 |

## ISA 证据摘录（smoke_kernel.isa.txt）

```asm
.amdgcn_target "amdgpu-amd-amdhsa-unknown-gfx1100"
global_load_u16   v2, v[2:3], off        // BF16 加载（16-bit）
global_load_u16   v3, v[4:5], off
global_store_d16_hi_b16 v[0:1], v2, off  // BF16 打包存储（d16 通道）
```

## 过程中发现的工程事实（已固化）

1. **venv 环境配方强制**：`ROCPROFILER_REGISTER_ENABLED=0` 缺失时 rocprofiler 注册路径加载 /opt/rocm(7.2.4) 旧栈 → 段错误（S00.2 实测两向验证）。已写入 SAFETY_POLICY env_recipe，gpu_worker 强制注入。
2. **wheel 版 SDK 编译配方**：hipcc 需 `--rocm-path=$CORE --rocm-device-lib-path=$CORE/lib/llvm/amdgcn/bitcode`；一次性补 `libamdhip64.so → libamdhip64.so.7` 符号链接（惠及 S05 全部自研 Kernel 构建）。
3. **ISA 反汇编两步法**：先 `llvm-objdump --offloading` 解包 gfx1100 设备段，再 `--disassemble`（直接反汇编 fat object 只会得到 host x86 段）。
4. **BF16 舍入语义校验的正确写法**：逐步舍入参考（每算子一次 BF16 舍入）才是正确基线；FP32 单次舍入参考与 BF16 逐算子语义存在合法双重舍入差异（冒烟第 2 项首跑 FAIL 的教训，正是任务书 §S08.1 要求保留原始舍入点的实例）。

## 安全性回看

- 增量显存 ≤256MiB/实验，运行峰值 free ≥23522MiB（远离死亡域三个数量级）。
- 心跳/超时/VRAM 恢复等待全程生效（`vram_recovered: true`）。
- 宿主观察者 1Hz 日志在档：`evidence_index/host_observer/20261212_114249_S00-smoke.jsonl`。

## 裁决

```
GPU_HEALTH_GATE = PASS
ROCM_10_2_GATE  = PASS（活体复核 + B00 manifest 继承）
```

后续 S04+ 实验按阶段预算 2GiB 起步，继续走本监督器。
