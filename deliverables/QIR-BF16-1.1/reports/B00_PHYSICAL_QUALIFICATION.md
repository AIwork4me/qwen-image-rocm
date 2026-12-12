# B00 — ROCm 10.2 WSL2 物理准入报告

日期：2026-12-12（Asia/Shanghai）
平台：Windows 11 Pro 10.0.26300 + WSL2 (Ubuntu 24.04.3, kernel 6.18.58.1-microsoft-standard-WSL2) + AMD Radeon RX 7900 XTX (gfx1100, 24536 MiB)
结论：**ROCM_10_2_WSL2_GATE = PASS**，**GPU_EXECUTION_GATE = PASS**（真实 GPU 执行建立）

---

## 1. 执行摘要

本任务在 WSL2 上从零建立了 **AMD ROCm Core SDK 10.2.0** 真实 GPU 研发环境并完成全部准入测试：

- 官方发行物：`therock-dist-linux-gfx110X-all-10.2.0.tar.gz`（stable.repo.amd.com，2.85GB，2026-11-18 构建）——**apt 源最高仅 7.2.4，无 10.x apt 通道**，这是 Linux 10.2 的唯一官方途径。
- Python 栈：`torch 2.14.0+rocm10.2.0` / `triton 3.9.0+git0a6e13e6.rocm10.2.0` 等 10 个包，来自 `stable.repo.amd.com/rocm/{core,pytorch}/whl-next/`（与 Windows 10.2 科研环境同版本，可交叉对照）。
- 全部 GPU 库经进程级审计确认加载自 10.2 发行物（零回落到 /opt/rocm-7.2.4）。
- **librocdxg.so.1 由 10.2 发行物内置**——WSL2 DXG 桥无需单独 rocdxg-roct 包（ROCm ≥7.13 自动 DXG 检测，仍设 HSA_ENABLE_DXG_DETECTION=1 保险）。

## 2. 版本身份（SDK Identity）

| 项 | 值 | 证据 |
|---|---|---|
| SDK | **10.2.0** | `rocm102/.info/version`；venv `rocm-sdk-core==10.2.0` |
| HIP | 7.17.26434 | hipcc --version（同 Windows 10.2 环境，HIP 独立版本号，不得由 HIP 主版本推 SDK） |
| 编译器 | AMD clang 24.0.0git (bdc35841c97f) | hipcc --version |
| HSA Runtime | 1.21 / Ext 1.35 | rocminfo（"WSL environment detected."） |
| rocBLAS | 5.x（10.2 配套，TensileLite 后端） | 库审计 |
| hipBLASLt | 100500 | r00_rocblas 探测 |
| torch | 2.14.0+rocm10.2.0 (cp312) | venv |
| triton | 3.9.0+git0a6e13e6.rocm10.2.0 | venv，实测编译+运行 PASS |
| 保留旧栈 | /opt/rocm-7.2.4 + rocdxg-roct 1.2.2 原样保留 | 供 7.2 基线复测 |

## 3. 准入测试结果（HIP 原生，r00 电池 + 10.2 工具链重编）

| 测试 | 结果 | 数值 |
|---|---|---|
| 设备枚举 | PASS | RX 7900 XTX / gfx1100 / 48 SM(HIP口径) / warp 32 |
| gfx1100 kernel dispatch | PASS | RDNA3_KERNEL_DISPATCH_OK 标记回读一致 |
| 向量加正确性 | PASS | max_abs = 0 |
| HIP Event 计时 | PASS | 0.0146 ms（50 次均值口径） |
| H2D / D2H 256MiB | PASS | 12.91 / 14.95 GB/s（WSL2 路径，较 7.2.4 的 10.92/13.69 略升） |
| BF16 朴素 GEMM 数值 | PASS | max_abs=0, rel_l2=0（128³ 对 CPU 参考） |
| rocBLAS BF16 4096³ | PASS | **94.60 TFLOPS**（7.2.4：94.39） |
| rocBLAS FP16 4096³ | PASS | **100.28 TFLOPS**（7.2.4：92.24） |
| hipBLASLt | PASS | 版本 100500，可创建 |
| GPU Code Object | PASS | llvm-objdump --offloading 确认 gfx1100 bundle（evidence_index/B00/） |
| 显存预算 | PASS | 23830 MiB free / 24536 MiB |

## 4. PyTorch 栈（10.2）冒烟

| 测试 | 结果 | 数值 |
|---|---|---|
| torch.cuda 可用性 | PASS | device_count=1, gfx1100, 23.96 GiB |
| BF16 matmul 数值 | PASS | 1024³ rel_l2=2.9e-3（BF16 舍入噪声量级） |
| BF16 GEMM 4096³ (torch.mm) | PASS | 78–87 TFLOPS（多进程正式协议留待 B03） |
| SDPA MATH | PASS | EXECUTED |
| SDPA FLASH/EFFICIENT | **FAIL（已知缺陷）** | `hipErrorInvalidImage`：10.2 wheel 缺 aotriton.images（与 Windows 10.2 同根因，SOURCE_CONFIRMED_PACKAGING_GAP）。产品 F0 等价路径走 Triton FA，不受影响 |
| SDPA CUDNN | FAIL | 未编译 cuDNN attention（预期） |
| triton 3.9 编译+执行 | PASS | axpy max_abs=9.5e-7 |
| 进程库审计 | PASS | 全部来自 venv `_rocm_sdk_core/_rocm_sdk_libraries`（含 librocdxg、liborigami、libMIOpen） |

## 5. 端到端复验

- **ComfyUI 0.43.0（10.2 venv）**：int8 convrot DiT+TE + bf16 VAE，512²/4 步全流程 **PASS**（15.2s 含模型加载，PNG sha16 8839b4e279f89c80）。启动日志确认：flash attention 优雅回退（aotriton 缺失警告，与根因一致）、NORMAL_VRAM、异步权重 offload 2 流。
- **Radiance 2.9.0（保留 7.2 栈）**：健康检查 11s，512²/4 步 0.96s，sha16 f7612e3a9f4c4950，**PASS**——上一轮基线可随时复测。

## 6. Profiler 能力矩阵（WSL2 特殊要求逐项探测）

| 能力 | 状态 |
|---|---|
| rocprofv3 执行 | **可用**（`--kernel-trace --stats` rc=0；被测程序正常完成） |
| rocprofv3 输出捕获 | PARTIAL（`.rocprofv3` 输出目录为空，捕获方式待修——B01 用真实工作负载重试） |
| rocprof-sys / amdsmi 指标 | 初始化成功，busy/temp/power/mem_usage 可用（满足 §19.6 温度/功耗记录） |
| 硬件 PMC 计数器 | NOT_TESTED（B01 交叉验证时探测） |
| rocm-smi | UNAVAILABLE（WSL 无 amdgpu 模块，预期） |
| 计时策略 | 主 = HIP Event；辅 = wall clock + rocprofv3（待捕获修复）；Radiance 侧 = AQL census（host 提交时间，不冒充 GPU 时间） |

## 7. 已知缺陷与限制

1. SDPA 融合后端不可用（aotriton.images 缺失）——产品路径不受影响；若上游修复可复测。
2. rocprofv3 输出捕获 PENDING。
3. H2D/D2H 为 WSL2 翻译路径，低于原生 Linux，不作产品性能。
4. GPU 温度/频率/功耗经 amdsmi（rocprof-sys）路径，rocm-smi 不可用。
5. 7.2.4 旧栈保留未动；后续若磁盘紧张可再评估。

## 8. 环境复现

```bash
# 1) ROCm 10.2 发行物
aria2c -x8 'https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx110X-all-10.2.0.tar.gz'
mkdir -p ~/qir/bf16/rocm102 && tar xzf therock-dist-*.tar.gz -C ~/qir/bf16/rocm102
# 2) venv（wheel 清单见 ROCM_10_2_ENVIRONMENT_MANIFEST.json，全部来自 stable.repo.amd.com）
python3 -m venv ~/qir/bf16/venv
# 3) 运行环境变量
export HSA_ENABLE_DXG_DETECTION=1 ROCPROFILER_REGISTER_ENABLED=0
# 4) HIP 工具链
export ROCM_PATH=~/qir/bf16/rocm102 PATH=$ROCM_PATH/bin:$PATH LD_LIBRARY_PATH=$ROCM_PATH/lib:$ROCM_PATH/llvm/lib
```

证据：`evidence_index/B00/`（identity/compile/库审计/r00 输出/torch_smoke/两图/server log）+ `~/qir/bf16/evidence/B00/`（WSL 持久盘全量）。
