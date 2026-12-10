# Native Linux XTX 验收 Runbook

> 本流程**尚未在 Linux 上执行**。在完成前，产品准入保持 `PRODUCT_ADMISSION_NOT_ESTABLISHED`。

## 0. 前置
- RX 7900 XTX（gfx1100），≥24 GB
- ROCm **10.2**（官方安装）
- PyTorch ROCm 构建（与 Windows 同版本优先）
- 模型权重 SHA-256 与 Windows 一致

## 1. 环境冻结
```bash
rocminfo | head -40
hipconfig --version
python -c "import torch;print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))"
sha256sum $(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/lib/libtorch_hip.so
```
记录：HIP、rocBLAS/hipBLASLt soname 与 SHA-256、gfx1100 code object。

## 2. 预检
```bash
python scripts/preflight.py --json --require-rocm-major 10
```
失败即停，不得绕过。

## 3. 几何与数值
```bash
python -m qir_xtx.qualify --shapes configs/gemm_shapes.json --out qualify.json
```
要求：每形状相对**本机 Stock**位级一致；否则 `NOT_ADMITTED_EXACT`。

## 4. 性能
```bash
python scripts/benchmark_ab.py --out baseline.json
```
门槛：单算子 ≥3% 且多批可重复；整 DiT ≥2%。

## 5. 显存
采集进程级 dedicated/shared；不得用 allocator 统计冒充设备占用。

## 6. 回执与激活
只有 solution 表非空且每行都有：形状、候选、位级哈希、时延、显存、派发证据，才允许：
```bash
python scripts/activate_profile.py --profile PERFORMANCE --enable --solutions configs/gemm_solutions.csv
```

## 7. 回退验证
```bash
python scripts/activate_profile.py --rollback
```
确认 `state.json` 为 OFF，Stock 输出与冻结参考一致。

## 8. 验收产物
- `qualify.json`、`baseline.json`、`vram.jsonl`、`dispatch.jsonl`
- 与 Windows 证据分开存放，不得复用 Solution ID
