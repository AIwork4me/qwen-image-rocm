# F02 — Tuning API 笔记（本机 torch 2.14.0+rocm10.2.0 实测源码取证）

来源：venv `torch/cuda/tunable.py`、`torch/backends/cuda/__init__.py`（行号见文内）、E0013 运行时探针。访问日期 2026-12-12。

## 1. TunableOp（`torch.cuda.tunable`，API 已在 E0013 确认存在）

| API | 作用 | 源码位置 |
|---|---|---|
| `tunable.enable(True/False)` | 启用结果查找（有 DB 命中即用最优算法） | tunable.py:227 |
| `tunable.tuning_enable(True/False)` | 现场调优（未命中形状时实测选优） | tunable.py:237 |
| `tunable.read_file(path)` / `set_filename(path)` / `get_filename()` | 结果数据库读写 | tunable.py:333/308/318 |
| `tunable.set_max_tuning_duration(ms)` | 单 GEMM 调优时长上界（**有界调优**，红线友好） | tunable.py:264 |
| `tunable.set_max_tuning_iterations(n)` | 调优迭代上界 | tunable.py:278 |
| `tunable.set_cublaslt_requested_algo_count(n)` | hipBLASLt 候选算法数（默认 8） | tunable.py:292 |
| `tunable.get_results()` / `get_validators()` | 结果与校验器（PT/HIP/HIPBLASLT/ROCBLAS 版本+GCN_ARCH） | tunable.py:323/328 |
| `tunable.tune_gemm_in_file(csv)` | 离线批量调优（读 untuned 记录文件） | tunable.py:363 |

环境变量等价物：`PYTORCH_TUNABLEOP_ENABLED / _TUNING / _VERBOSE / _RECORD_UNTUNED / _FILENAME / _CUBLASLT_REQUESTED_ALGO_COUNT`（tunable.py:116/138-152/416）。

**调优算法族**：DB（product/tuning_database/TUNABLEOP_WSL2_2026-12-12.csv）中胜者同时出现 `Gemm_Rocblas_*` 与 `Gemm_Hipblaslt_*` → TunableOp 在 rocBLAS 与 hipBLASLt 两族算法间统一选优。Validator 绑定 PT_VERSION/HIP_VERSION/HIPBLASLT_VERSION/ROCBLAS_VERSION/GCN_ARCH_NAME（跨环境 DB 不适用，需重调优——AQ08 结论一致）。

**推荐配方**（本轮 E0014 实际采用）：
```python
t = torch.cuda.tunable
t.enable(True); t.tuning_enable(False); t.read_file(db_path)      # 热启动：只查不调
t.tuning_enable(True); t.set_max_tuning_duration(3000)            # 缺形状补调，3s/GEMM 有界
# 正式计时前 tuning_enable(False) 并重跑 warmup（首调过程会污染计时）
```

## 2. BLAS 后端选择（`torch.backends.cuda.preferred_blas_library`）

- 合法值（E0013 运行时报错原文）：`default, cublas, hipblas, cublaslt, hipblaslt, ck`。
- `default` = 启发式选择（backends/cuda/__init__.py:311）；恢复默认用 `pl("default")`（**不是** "rocblas"——E0013 实测踩坑）。
- `ck` 在本机被运行时拒绝：`Cannot set preferred blas backend to CK since ... architecture supported for CK GEMM: 0`（gfx1100 不在 CK GEMM 支持列表；E0013 实测）→ **G5/CK 路线 = UNSUPPORTED（运行时证据）**。
- 文档注意（源码 docstring）：偏好库不实现该算子时会回落到其它库；env `TORCH_BLAS_PREFER_CUBLASLT=1` 仅设初值。

## 3. Origami

liborigami.so.1（10.2，rocm-sdk-libibraries）已加载进 torch 进程（E0013 maps）。无公开 python 直调 API；可达路径 = hipBLASLt heuristic/算法搜索内部 + TunableOp 的 hipBLASLt 候选。** Origami 不作为独立候选 T02 直测，并入 hipBLASLt 族评测（E0014）**。

## 4. 与产品的对应

产品 GEMM 路径 = `torch.nn.functional.linear`（默认后端）→ E0014 的 `default` 锚即 R0 基线定义。
