# Native Linux XTX 验收 Runbook

> **状态：未在 Linux 上执行。** 本文件中的命令全部存在且可运行，但只有 CPU 阶段
> （`--help`、参数校验、无 GPU 拒绝、失败状态）在 Windows 开发机上执行过。
> GPU/Linux 物理验收 **未执行**，产品准入保持 `PRODUCT_ADMISSION_NOT_ESTABLISHED`。
> CPU 阶段证据见 `DELIVERY_CPU_ACCEPTANCE.json`。

## 0. 前置
- RX 7900 XTX（gfx1100），≥24 GB
- ROCm **10.2**（官方安装）
- PyTorch ROCm 构建（与冻结版本一致）
- 模型权重 SHA-256 与 Windows 一致

## 1. 环境冻结
```bash
rocminfo | head -40
hipconfig --version
python -c "import torch;print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))"
sha256sum $(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/lib/libtorch_hip.so
```
记录：ROCm SDK 版本（`/opt/rocm/.info/version`）、HIP 版本、rocBLAS/hipBLASLt/MIOpen
soname 与 SHA-256、gfx1100 code object。SDK 身份必须来自 SDK 元数据，不能用 HIP 推断。

## 2. 预检
```bash
python scripts/preflight.py --json --require-sdk 10.2
```
失败即停，不得绕过。`SDK_IDENTITY_NOT_ESTABLISHED` 表示证据不足（不是"HOST 不好"），
应按 `SDK_IDENTITY_CONTRACT.json` 补齐 SDK/库版本与哈希后重跑。

## 3. 几何与数值（CLI 已实现，GPU 路径未实现）
```bash
python -m qir_xtx.qualify --help
python -m qir_xtx.qualify --profile PERFORMANCE \
    --shapes configs/gemm_shapes.json \
    --solutions configs/gemm_solutions.csv \
    --out qualify.json
```
- 参数非法 → 退出码 2；无 GPU/`--device cpu` → 4；SDK 身份不足 → 5；无准入签名 → 3。
- 所有前置条件通过时返回 `QUALIFICATION_NOT_IMPLEMENTED`（10）——本构建**没有**验收运行时，
  不会输出"合格"结论。实现该运行时之前不得声称已完成第 3 步。

要求（未来运行时实现后）：每形状相对**本机 Stock**位级一致；否则 `NOT_ADMITTED_EXACT`。

## 4. 性能
```bash
python scripts/benchmark_ab.py --out baseline.json
```
门槛：单算子 ≥3% 且多批可重复；整 DiT ≥2%。当前只产出 Stock 基线，`qualified=false`。

## 5. 显存
采集进程级 dedicated/shared；不得用 allocator 统计冒充设备占用。
判定按 `src/qir_xtx/memory.py`：硬件容量 / 运行时预算 / 模型显存资格 / 采样峰值 / 真实负载结果
五项分别记录；只有五项齐全且峰值在预算内、无共享溢出、负载完成才可 `MEMORY_PROFILE_PASS`。
没有模型运行 → `MEMORY_PROFILE_NOT_ESTABLISHED`。

## 6. 回执与激活
只有 solution 表存在完整签名且每行都有：形状、候选、位级哈希、时延、显存、派发证据，
才允许尝试激活：
```bash
python scripts/activate_profile.py --profile PERFORMANCE --enable \
    --solutions configs/gemm_solutions.csv
```
本构建即使全部条件满足也只返回 `ACTIVATION_NOT_IMPLEMENTED`（退出码 10）并写入
`CONFIG_VALIDATED`；`state.json` 中 `optimization_live=false`。`ACTIVE` 需要运行时实现。

## 7. 回退验证
```bash
python scripts/activate_profile.py --rollback
```
`state.json` 变为 `OFF`。**`OFF` 不等于 Stock 已恢复**：只有附上
`--stock-restore-evidence <已校验的对比产物>` 才能把 `stock_restored` 置为 true。

## 8. 验收产物
- `qualify.json`、`baseline.json`、`vram.jsonl`、`dispatch.jsonl`
- 与 Windows 证据分开存放，不得复用 Solution ID
- 每次运行附 `python scripts/verify_manifest.py --manifest ARTIFACT_MANIFEST.json --scan` 的输出
