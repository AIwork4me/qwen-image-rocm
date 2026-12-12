# F02 — ROCm 10.2 工具链收官报告（QIR-BF16-1.2-FINAL）

日期：2026-12-12　证据：E0013（受监督运行时探针）+ ROCM_COMPONENT_PROVENANCE.json + S00 既有审计 + E0016（代码对象跨版本执行）

## 七门禁终局

| 门禁 | 裁决 | 证据 |
|---|---|---|
| ROCM102_PYTORCH_RUNTIME_GATE | **PASS** | E0013：torch 2.14.0+rocm10.2.0 进程 /proc/self/maps 全部 GPU 库来自 venv `_rocm_sdk_core/_rocm_sdk_libraries`（libamdhip64.so.7=HIP 7.17.26434、librocblas.so.5=5.8、libhipblaslt.so.1=1.5、liborigami、librocdxg 桥）；零回落 /opt/rocm-7.2.4 |
| ROCM102_TRITON_GATE | **PASS** | triton 3.9.0+git0a6e13e6.rocm10.2.0（E0001–E0020 全部 Triton 内核经此编译执行） |
| ROCM102_NATIVE_HIP_TOOLCHAIN_GATE | **PASS** | TheRock 原生发行版 `~/qir/bf16/rocm102`（.info=10.2.0，hipcc "HIP 7.17.26434"、AMD clang 24.0.0git）：E0016 harness 以它编译 gfx1100 目标并链接成功（build.log）；LLVM 工具（llvm-objdump/readelf/cxxfilt/clang-offload-bundler）用于 F05 清单 |
| ROCM102_ROCBLAS_GATE | **PASS** | E0013/E0014：rocBLAS 5.8.0 承载默认 GEMM 路径（4096³ 96 TFLOPS 级），DB validator 串 `ROCBLAS_VERSION 5.8.0.8faffed0f` |
| ROCM102_HIPBLASLT_GATE | **PASS** | hipBLASLt 1.5（`HIPBLASLT_VERSION 100500-8faffed0f`）；TunableOp DB 胜者含 Gemm_Hipblaslt_* 条目（E0014） |
| ROCM102_RADIANCE_BUILD_GATE | **NOT_APPLICABLE（无需重建）** | E0016 证明 7.2.4 编译的 gfx1100 code object 在 10.2 运行时下 hipModuleLoad+执行+数值正确（bitwise 99.98% vs torch、rel2 1.65e-3）；重编译不改变结论且非必要 |
| ROCM102_RADIANCE_EXECUTION_GATE | **PASS**（GEMM 域） | E0016：vocab_bf16_wmma 直接执行（性能 2.1–2.8× 慢于 rocBLAS——研究结论，非工具链故障）；注意力域 ABI 语义不匹配（分页 KV），见 F05 |

## 混合版本局面（精确表述）

- **运行时全部 10.2.0**（TheRock pip 分发：rocm-sdk-core / rocm-sdk-libraries / amd-torch-device-gfx1100）。
- **原生工具链 10.2.0**（TheRock dist tarball，stable.repo.amd.com）。
- **遗留 7.2.4**（apt /opt/rocm-7.2.4）：仅旧 Radiance 构建的链接期产物使用；运行时不触达。
- **已知缺口**：torch SDPA FLASH/EFFICIENT 因 10.2 wheel 缺 aotriton.images 报 hipErrorInvalidImage（S00 定源：打包缺口）；**CK GEMM 后端在 gfx1100 运行时拒绝**（E0013 实测报错原文，"architecture supported for CK GEMM: 0"）→ G5=UNSUPPORTED。
- roc-obj-ls/roc-obj-extract 缺失 → 以 llvm-objdump/llvm-readelf/clang-offload-bundler 替代（F05 清单给出可用命令）。

## 排行榜统一出处串（正式成绩必须携带）

```
compiler: hipcc 7.17.26434 (TheRock ROCm 10.2.0 dist, AMD clang 24.0.0git)
runtime : libamdhip64.so.7 = 7.17.26434 from rocm-sdk-core 10.2.0 (venv)
BLAS    : rocBLAS 5.8.0 / hipBLASLt 1.5 from rocm-sdk-libraries 10.2.0 (venv)
python  : torch 2.14.0+rocm10.2.0 + triton 3.9.0+git0a6e13e6.rocm10.2.0
device  : AMD Radeon RX 7900 XTX (gfx1100, 24536 MiB) @ WSL2 Ubuntu 24.04
```

## 交付物

- `research/final_campaign/ROCM_COMPONENT_PROVENANCE.json`（逐组件：路径/版本/提供者/尺寸/哈希）
- `reports/F02_OFFICIAL_REFERENCES.md`（AMD 官方文档引证；gfx1100 在 10.2 兼容矩阵 Radeon RX 7000 列）
- `reports/F02_TUNING_API_NOTES.md`（TunableOp API/env 全表；preferred_blas_library 合法值与 ck 拒绝；调优配方）
