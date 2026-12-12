# R00 — WSL2 ROCm 物理准入报告（Radeon RX 7900 XTX / gfx1100）

日期：2026-12-11（Asia/Shanghai）
平台：Windows 11 Pro 10.0.26300.10248 + WSL 3.0.5.0 + Ubuntu 24.04.3 LTS
GPU：AMD Radeon RX 7900 XTX，gfx1100，24536 MiB
结论：**G0 = PASS**（WSL2 GPU 计算准入通过；G7 原生 Linux 仍为 NOT_RUN）

---

## 1. 执行摘要

- 真实设备被 ROCm 识别为 **gfx1100 / AMD Radeon RX 7900 XTX**，没有使用 `HSA_OVERRIDE_GFX_VERSION`。
- HIP kernel 在 GPU 上真实执行：设备端写入的 `RDNA3_KERNEL_DISPATCH_OK` 标记被回读校验通过。
- 1M float 向量加法结果与 CPU 参考**逐元素完全一致**（max_abs = 0）。
- H2D / D2H 256 MiB 传输成功，带宽分别约 **10.9 / 13.7 GB/s**（WSL2 路径，含 ROCDXG 翻译开销）。
- BF16/FP16 自写 GEMM 与 CPU 参考逐元素一致（max_abs = 0）。
- rocBLAS BF16 GEMM（4096³）实测 **94.39 TFLOPS**；FP16 **92.24 TFLOPS**；数值误差在 BF16/FP16 量化噪声量级。
- hipBLASLt 可创建并报告版本 **100202（1.2.2）**。
- WSL GPU 路径为 **ROCDXG（librocdxg）**，不是 legacy roc4wsl；`/dev/kfd` 不存在是预期现象，**不影响**本次 GPU 计算。
- `rocm-smi` 报 “amdgpu not found in modules”，这是 WSL 的预期限制（Windows 驱动不导出 amdgpu 内核模块），不能据此判定 GPU 不可用。

---

## 2. 主机与 WSL 环境

| 项 | 值 | 证据 |
|---|---|---|
| Windows | Microsoft Windows 11 Pro，10.0.26300，Build 26300.10248 | `evidence/R00/win_os.txt` |
| 主板/CPU | Gigabyte B760M AORUS ELITE；13th Gen Intel Core i7-13700K，24 线程 | `win_os.txt` / `lscpu.txt` |
| 内存 | 32 GiB（WSL 默认上限 15 GiB） | `win_os.txt` / `free_h.txt` |
| WSL | 3.0.5.0，内核 6.18.58.1-1，WSLg 1.0.79 | `wsl_version.txt` |
| 发行版 | Ubuntu-24.04，WSL2，Running | `wsl_list.txt` |
| Ubuntu | 24.04.3 LTS Noble | `os_release.txt` |
| 磁盘 | 根分区 1007G，可用 956G | `df_h.txt` |

### 2.1 GPU 与驱动

| 项 | 值 |
|---|---|
| 型号 | AMD Radeon RX 7900 XTX |
| PNP ID | `PCI\VEN_1002&DEV_744C&SUBSYS_0E3B1002&REV_C8` |
| 驱动版本 | 32.0.32029.2010（2026-11-18） |
| Windows 设备状态 | OK |
| ROCm 设备名 | gfx1100 |
| HSA UUID | GPU-06746517f66f915e |
| HSA Compute Unit | 96 |
| HIP device props | 48 multiProcessorCount（HIP 对 gfx11 的 dual-CU 口径），warpSize 32，clock 2.304 GHz，memory clock 1.25 GHz，bus 384-bit |
| VRAM | 24536 MiB（HIP）；25125100 KB（HSA） |
| 当前空闲 VRAM | 23354 MiB |

证据：`evidence/R00/win_gpu.txt`、`win_gpu_driver.txt`、`rocminfo.txt`、`r00_core.out`。

---

## 3. WSL GPU 路径判定：B. ROCDXG / librocdxg

判定依据：

1. `/dev/dxg` 存在：`crw-rw-rw- 1 root root 10, 258`；`/dev/kfd` 不存在。
2. `/opt/rocm/lib/librocdxg.so.1.2.2` 存在，并由动态链接器解析（`ldconfig_rocm.txt`）。
3. `rocminfo` 开头打印 `WSL environment detected.`，随后枚举出 gfx1100 GPU agent。
4. ROCm 7.2.4 属于 AMD 官方 ROCDXG 兼容矩阵（librocdxg 1.2.0 / 7.2.x；本机使用 1.2.2，实测可用）。
5. 没有安装任何 `amdgpu-dkms` / 原生 Linux 内核驱动；没有 `/sys/module/amdgpu`。

因此这是 **B. 新版 ROCDXG/librocdxg 路径**，不是 A. legacy roc4wsl。ROCm 7.2 < 7.13，运行时需要 `HSA_ENABLE_DXG_DETECTION=1`；所有 R00 测试均显式设置该变量。

没有使用 `HSA_OVERRIDE_GFX_VERSION`（`NO_HSA_OVERRIDE` 证据）。

---

## 4. 安装的 ROCm 组件

为避免把 24 GB 显存/时间浪费在无关组件上，本轮采用**最小 HIP 工具链**，而不是完整 `rocm` 元包：

| 组件 | 版本 | 用途 |
|---|---|---|
| ROCm core | 7.2.4.70204-93~24.04 | 基础 |
| HIP runtime | 7.2.53211.70204 | HIP |
| hipcc / rocm-llvm | 1.1.1 / LLVM 22.0.0git | 编译 |
| rocminfo | 1.0.0 | 设备枚举 |
| hsa-rocr | 1.18.0 | HSA/ROCr |
| rocBLAS | 5.2.0 | GEMM |
| hipBLASLt | 1.2.2 | GEMM 备选 |
| librocdxg | 1.2.2 | WSL DXG 桥 |
| cmake / ninja / g++ | 3.28.3 / 1.11.1 / 13.3.0 | 构建 |

完整包清单：`evidence/R00/dpkg_rocm_full.txt`。

安装方式：
- `amdgpu-install_7.2.4` 配置 repo.radeon.com/rocm/apt/7.2.4；
- `apt-get install hipcc rocminfo rocblas rocm-smi-lib rocm-device-libs hip-dev`；
- `dpkg -i rocdxg-roct_1.2.2_amd64.deb`（GitHub ROCm/librocdxg release）。

没有安装 `amdgpu-dkms`，没有修改 Windows 驱动，没有重启主机。

---

## 5. 物理测试与结果

所有测试源码与二进制在 `evidence/R00/`，输出如下。

### T1 设备枚举

```
device_count = 1
name = AMD Radeon RX 7900 XTX
gcnArchName = gfx1100
totalGlobalMemMiB = 24536
multiProcessorCount = 48
warpSize = 32
clockRateKHz = 2304000
memoryBusWidth = 384
pciBusID = 3, pciDeviceID = 0
target_identity: gfx1100=true, rx7900xtx=true → PASS
```

### T2 gfx1100 Kernel Dispatch

GPU 内核对 `char*` 写入 `RDNA3_KERNEL_DISPATCH_OK`，D2H 回读逐字节一致。**PASS**。

### T3 向量加法与数值正确性

| 项 | 值 |
|---|---|
| N | 1,048,576 float |
| max_abs_err | **0** |
| H2D（两次 4 MiB） | 9.342 ms |
| kernel 热运行 | 0.019671 ms |
| 有效带宽 | 639.7 GB/s |
| 结果 | **PASS** |

### T4 显存分配 / H2D / D2H

| 项 | 值 |
|---|---|
| 传输大小 | 256 MiB |
| H2D | 24.577 ms，10.92 GB/s |
| D2H | 19.604 ms，13.69 GB/s |
| hipHostMalloc（pinned） | **PASS**（1 MiB） |
| hipMemGetInfo | free 23354 MiB / total 24536 MiB |

说明：WSL2 的 H2D/D2H 经过 ROCDXG/DXCore 翻译，10–14 GB/s 低于原生 Linux 的 PCIe 4.0 期望值，属于平台限制，不作为产品性能。

### T5 BF16 / FP16 GEMM（自写 kernel，数值门禁）

| dtype | 尺寸 | max_abs | rel_l2 | 512³ 热运行 | 结果 |
|---|---|---:|---:|---:|---|
| BF16 | 128³ | 0 | 0 | 0.2240 ms / 1.198 TFLOPS | PASS |
| FP16 | 128³ | 0 | 0 | 0.2285 ms / 1.175 TFLOPS | PASS |

这是逐元素 CPU 参考的严格校验；自写 kernel 是朴素实现，性能数字只证明“能算对”，不代表硬件峰值。

### T6 rocBLAS / hipBLASLt

| 测试 | 尺寸 | max_abs | rel_l2 | 时间 | TFLOPS | 结果 |
|---|---|---:|---:|---:|---:|---|
| rocBLAS BF16 | 256³ | 0.0624 | 1.667e-3 | — | — | PASS |
| rocBLAS FP16 | 256³ | 0.00781 | 2.069e-4 | — | — | PASS |
| rocBLAS BF16 | 1024³ | — | — | 0.0980 ms | 21.92 | PASS |
| rocBLAS BF16 | 4096³ | — | — | 1.4561 ms | **94.39** | PASS |
| rocBLAS FP16 | 1024³ | — | — | 0.0541 ms | 39.73 | PASS |
| rocBLAS FP16 | 4096³ | — | — | 1.4900 ms | **92.24** | PASS |
| hipBLASLt | — | — | — | — | 版本 100202 | PASS |

- 256³ 的误差来自 BF16/FP16 输入量化与 f32 累加后的输出舍入，不是布局错误；修正 column-major 参考后 rel_l2 在 1e-3 / 1e-4 量级。
- 4096³ 是本轮唯一可与其他平台比较的 GEMM 吞吐数字；它是 WSL2 研究数据，**不能直接当作原生 Linux 产品性能**。

### T7 GPU Event 计时

`hipEventRecord/ElapsedTime` 在 vector add 上返回 0.019671 ms，重复 50 次取平均；事件计时可用。**PASS**。

---

## 6. R00 通过标准逐项核对

| 标准 | 结果 | 证据 |
|---|---|---|
| ROCm 识别真实 gfx1100 | PASS | rocminfo / device_props |
| 目标设备是 RX 7900 XTX | PASS | name + PNP ID |
| HIP kernel 成功执行 | PASS | dispatch marker |
| GPU 回读结果正确 | PASS | vector add max_abs 0 |
| GEMM 数值验证通过 | PASS | 自写 GEMM 0 误差；rocBLAS rel_l2 1.7e-3 / 2.1e-4 |
| GPU 计时可用 | PASS | event timing |
| 未伪装架构 | PASS | NO_HSA_OVERRIDE |
| 未安装原生 DKMS | PASS | 无 amdgpu 模块 |

**G0 = PASS。**

---

## 7. WSL2 限制（不是 GPU 故障）

1. `/dev/kfd` 不存在；ROCm 走 `/dev/dxg` + librocdxg。
2. `rocm-smi` 失败：`Driver not initialized (amdgpu not found in modules)`。WSL 下没有 amdgpu 内核模块，属预期。
3. `rocprof` / 硬件性能计数器 / GPU 时钟/温度/功耗的可靠性未建立；本报告不伪造这些数据。
4. H2D/D2H 带宽低于原生 Linux。
5. WSL 内存默认 15 GiB，模型加载时可能成为瓶颈；这是后续 R02 的风险项。
6. 所有结果仅代表 WSL2 研发环境，**G7 原生 Linux = NOT_RUN**。

---

## 8. 对 Radiance 的直接影响

- Radiance 使用 HSA AQL 队列（`core/device/aql.cpp`），不是纯 HIP stream。R00 证明了 HSA agent/queue 存在（Queue Max Size 131072，Max Queue 128），但**尚未**证明引擎的 AQL 提交路径在 ROCDXG 上可用；这必须在 R03 用真实引擎验证。
- 24 GB 显存中约 23.35 GB 可用；IQ8R 容器 16.13 GiB，理论上可容纳，但 KV/activation/arena 需要实测。
- `hipHostMalloc` 可用，Radiance 的 pinned host pool 路径有基础。
- rocBLAS/hipBLASLt 可用，但 Radiance 的设备 kernel 是自研 libr3d/libgeneric，不依赖 rocBLAS；rocBLAS 数据仅作为硬件基线。

---

## 9. 复现命令

```bash
# 依赖：ROCm 7.2.4 最小 HIP 工具链 + rocdxg-roct 1.2.2
export HSA_ENABLE_DXG_DETECTION=1
export PATH=/opt/rocm/bin:$PATH
export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH

rocminfo | head -80
hipcc --version
hipconfig --full

cd /home/rocm/qir/r00
hipcc -O2 -std=c++17 --offload-arch=gfx1100 r00_core.hip -o r00_core
./r00_core

hipcc -O2 -std=c++17 --offload-arch=gfx1100 r00_rocblas.hip -o r00_rocblas -lrocblas -lhipblaslt
./r00_rocblas
```

证据目录：`evidence/R00/`。
