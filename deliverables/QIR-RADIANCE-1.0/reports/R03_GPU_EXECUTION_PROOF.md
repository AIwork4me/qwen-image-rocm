# R03 — Radiance GPU 执行与 CPU Fallback 调查报告

日期：2026-12-11
状态：**ENGINE-LEVEL GPU EXECUTION = BLOCKED（P0，WSL2 平台层）；HIP 层 GPU kernel = PASS**
结论：Radiance 2.9.0 在当前 WSL2 环境**无法启动引擎**，原因不是算子缺失，而是其 AQL 设备后端硬依赖 `/dev/kfd`；WSL2 只提供 `/dev/dxg`（ROCDXG）。因此本阶段没有首张图、没有 denoising step、没有 CPU fallback 计数。

---

## 1. 一句话结论

**Qwen-Image 2.1 的容器可以被 Radiance 解析，libr3d 的 kernel 也可以在 gfx1100 上通过 HIP 真实执行；但 Radiance 引擎在 WSL2 上启动时 100% 在 `init_devices()` 处 abort，因为 `open("/dev/kfd")` 失败。** 这是平台/后端层阻塞，不是 RDNA3 算子层阻塞。

---

## 2. 已执行的实验

| # | 实验 | 命令 | 结果 |
|---:|---|---|---|
| 1 | 容器解析 | `rad-info qwen-image-2.1-iq8r.rad` | PASS（RAD2 / qwenimage21 / 16.13 GiB） |
| 2 | 配置校验 | `radiance --config radiance-debug.yaml --check` | PASS（rc=0） |
| 3 | 引擎 graph/selection | `radiance --config radiance-debug.yaml`（debug-graph: true） | **ABORT**：`/dev/kfd could not be opened` |
| 4 | 插件装载 | `rad_plugin_open()` 直接调用 | libr3d **-18 DECLINED**；libavx OPEN；libgeneric/libref 无该符号 |
| 5 | GPU kernel（HIP 路径） | `r3d_selftest libr3d.so --case gemm_bf16_nt_bias_tiled` | PASS（GPU 上运行，输出有限） |
| 6 | 无 GPU 对照 | 同上 + `HIP_VISIBLE_DEVICES=-1` | skip `no device visible`（证明实验 5 依赖真实 GPU） |

证据目录：`evidence/R03/`。

---

## 3. 引擎启动失败：原始日志与源码

### 3.1 原始日志

```
E device: the AQL backend cannot start: /dev/kfd could not be opened: No such file or directory
timeout: the monitored command dumped core
```

文件：`evidence/R03/debug_graph_aql_failure.log`。

### 3.2 源码位置

`core/device/aql.cpp:386-387`：

```cpp
g.kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
if (g.kfd < 0) { g.why = fmt("/dev/kfd could not be opened: %s", std::strerror(errno)); return false; }
```

失败后 `aql_backend_if_present()` 在 `core/device/aql.cpp:4866` 附近执行：

```cpp
if (!init_devices()) {
    RAD_ERR("device: the AQL backend cannot start: %s", G().why.c_str());
    std::abort();
}
```

也就是说：**没有降级到 host backend 的路径**。只要构建时带 HIP，引擎就选择 AQL，并在 KFD 缺失时直接 abort。

### 3.3 KFD 在该后端中的用途（不是“只检查一下”）

`aql.cpp` 对 `g.kfd` 的使用包括：

| 行 | ioctl / 用途 |
|---|---|
| 1685 | `AMDKFD_IOC_WAIT_EVENTS`：CPU 等待 GPU 信号 |
| 3035-3038 | `AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU` / `FREE_MEMORY_OF_GPU` |
| 3064-3075 | `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` / `MAP_MEMORY_TO_GPU` |
| 3126-3163 | `kKfdCreateQueue`、doorbell `mmap`、`AMDKFD_IOC_DESTROY_QUEUE` |
| 3838 | `AMDKFD_IOC_AVAILABLE_MEMORY` |
| 4047 | `drm_version(...) == "amdgpu"` 校验 |

这不是“WSL 下某个 profiling 工具不可用”，而是引擎的**队列提交、显存管理、事件等待**全部建立在 KFD ioctl 上。ROCDXG 只把 HSA/HIP 调用翻译到 DXCore，不暴露 KFD ioctl。

### 3.4 第二个独立阻塞：libr3d 的 KFD topology 检查

`libr3d/r3d_rows.cpp:3283-3310` 的 `rad_plugin_open()` 读取：

```
/sys/class/kfd/kfd/topology/nodes/*/properties
```

并检查 `gfx_target_version` 是否在 110000..119999（gfx11 家族）。WSL 没有这个 sysfs，于是返回 `RAD_E_UNSUPPORTED`。

本次直接调用 `rad_plugin_open()` 的结果：

```
{"plugin":"libr3d.so","rad_plugin_open":-18,"verdict":"DECLINED"}
{"plugin":"libavx.so","rad_plugin_open":0,"verdict":"OPEN"}
{"plugin":"libgeneric.so","symbol":"missing"}
{"plugin":"libref.so","symbol":"missing"}
```

含义：
- 即使把 AQL 后端替换成 HSA/HIP 后端，**libr3d 仍会拒绝加载**，`attn_dense`、`conv2d_nhwc`、`gemm_nt_bias`、`qk_norm_rope` 会失去 device row；
- libgeneric 没有 `rad_plugin_open` 符号，按 ABI 这是“无机器级拒绝”，会正常加载；
- 因此 WSL 移植至少需要两处改动：设备后端 + libr3d 的能力探测。

---

## 4. 引擎级执行链：逐阶段状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| Model Loading | **NOT_RUN（引擎）** | `rad-info` 能解析容器，但引擎在加载前 abort；没有完成一次引擎级 load |
| Tokenization | NOT_RUN | 引擎未启动 |
| Text Encoder | NOT_RUN | 未进入 declare/run |
| DiT Denoising | NOT_RUN | 未进入 declare/run |
| VAE Decode | NOT_RUN | 未进入 declare/run |
| Image Post-processing | NOT_RUN | 未进入 |
| Image Serialization | NOT_RUN | 未进入 |
| GPU Kernel Dispatch（引擎） | **BLOCKED** | 无 selection table、无 dispatch 记录 |
| CPU Fallback 计数 | NOT_RUN | 连 graph 都没有 declare，无法统计 |
| 峰值显存 | NOT_RUN（引擎） | 只有 R00 的空闲 23,354 MiB 和容器大小 |
| 每 step 时间 | NOT_RUN | 没有 denoising |

---

## 5. 是否可以把 CPU 结果冒充 GPU？——不能，也没有这样做

- 本报告没有把任何 CPU 生成结果标记为 GPU 结果；因为**根本没有生成图像**。
- `libavx`（host）只在插件打开测试中被证明可用，未参与任何图像生成。
- 没有运行 hybrid 模式，也没有运行 strict 模式；因此不存在“Hybrid 结果被标成 Strict PASS”的风险。

### 5.1 Strict GPU 模式现状

引擎当前只有 `--debug-accept-reference-kernels`（允许 libref 兜底），**没有**“禁止 libavx 计算”的 strict 模式。要实现任务要求的 Strict GPU Compute，需要：
1. 在 selection 之后检查每个 compute op 的 `domain`；
2. 若为 host domain，报错并打印 op/dtype/shape/backend；
3. 允许 tokenization/HTTP/IO 等控制面继续在 CPU。

本轮没有实现该诊断模式，因为引擎在 selection 之前就 abort 了；实现一个无法被调用的模式没有验证价值。该补丁应在原生 Linux 或 WSL HSA 后端可用后再做。

---

## 6. HIP 层 GPU kernel 证据（不是引擎 dispatch）

为了证明“WSL GPU 计算本身可用、libr3d 的 kernel 能在 gfx1100 上跑”，执行了 libr3d 自带的 selftest：

```
== gemm_bf16_nt_bias_tiled (gemm_nt_bias)
  ok   ran, 3 output planes read back finite
```

无 GPU 对照：

```
== gemm_bf16_nt_bias_tiled (gemm_nt_bias)
  skip no device visible
```

这证明：
- selftest 通过 HIP stream 在真实 gfx1100 上启动了 libr3d 的 device kernel；
- 去掉显卡后同一用例不会“悄悄在 CPU 上通过”，而是 skip；
- 因此 **WSL2 的 GPU kernel 执行能力是存在的**，失败点在 Radiance 的 KFD 后端，而不是 ROCm/HIP。

限制：selftest 只检查输出“有限”，不是逐元素数值对照；它不能替代 R04 的算子级数值验证，也不能证明引擎 dispatch。

---

## 7. 根因分类

按任务的失败分类：

| 分类 | 是否命中 | 说明 |
|---|---|---|
| Kernel 未实现 | 否 | 16/17 已有 device row；1 个是注册缺口 |
| Kernel 未注册 | 是（1 个） | `attn_prefix_self`（R04 处理） |
| Backend Dispatch 错误 | 否（未到 dispatch） | AQL init 更早失败 |
| 架构能力判断错误 | 是（WSL） | libr3d 用 KFD sysfs 判断 gfx11，WSL 无 sysfs |
| RDNA4 专用指令依赖 | 否 | 本次未使用 libr4d |
| WMMA 布局差异 | 未验证 | 没有引擎级执行 |
| Wave32/64 假设 | 未验证 | 同上 |
| dtype 不支持 | 未验证 | 同上 |
| **HIP runtime / WSL2 兼容性** | **是（P0）** | KFD 后端不可用 |
| GPU Memory Allocation | 未验证 | 引擎未启动 |

优先级：
- **P0 — WSL2 设备后端**：AQL 依赖 KFD；不解决则 Radiance 在 WSL 完全不可运行。
- **P0 — libr3d 能力探测**：KFD sysfs 依赖；不解决则即使后端可用，4 个图像算子也会失去 device row。
- **P1 — `attn_prefix_self` 注册**：R04 的一行补丁。
- **P2/P3 — 性能与显存**：要等 P0 解决后才能测。

---

## 8. 为什么本轮不直接移植 HSA 后端

一个可运行的 WSL 后端至少需要替换：

1. **队列创建/提交**：KFD `CREATE_QUEUE` + doorbell mmap → HSA `hsa_queue_create` + `doorbell_signal`；
2. **显存分配/映射**：KFD `ALLOC/MAP/UNMAP/FREE_MEMORY_OF_GPU` → HSA AMD memory pool / VM API；
3. **事件等待**：`AMDKFD_IOC_WAIT_EVENTS` → `hsa_signal_wait_*`；
4. **可用显存查询**：`AMDKFD_IOC_AVAILABLE_MEMORY` → HSA pool info；
5. **BAR/驱动校验**：KFD sysfs / drm version → HIP props / sysfs 替代；
6. **插件能力探测**：libr3d 的 `/sys/class/kfd` → HIP gcnArchName。

这是一个**新的设备后端**，不是“最小补丁”；在没有原生 Linux 对照的情况下直接改 241 KB 的 aql.cpp，风险远高于收益。正确顺序是：
1. 先在原生 Linux + amdgpu 驱动上验证 Radiance + IQ8R（G7）；
2. 再决定是否为 WSL 维护一个 HSA 后端；
3. 产品平台按任务定义就是原生 Linux，WSL 只是研发环境。

---

## 9. 对后续阶段的影响

- R05 / R06 / R07：**全部 NOT_RUN**。没有引擎级 GPU 执行，就没有 1024²/2048² 秒数，也没有与 ComfyUI 的公平对比或品质结论。
- 不能用 Radiance 源码里的 R9700（gfx1201）公开数字，或任何理论计算，冒充 7900 XTX 的秒数。
- R08 技术转移仍可做源码级分析，但“实测收益”一栏必须为空/NOT_RUN，除非有独立 kernel benchmark。
- R09 交付必须把 G2 标为 BLOCKED，而不是 PASS。

---

## 10. 复现命令

```bash
cd /home/rocm/qir/src/radiance-2.9.0
export RADIANCE_HOME=$PWD/build/radiance_home
export PATH=/opt/rocm/bin:$PATH
export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH
export HSA_ENABLE_DXG_DETECTION=1

# 1) 容器解析（不需要引擎）
./build/bin/rad-info /home/rocm/qir/models/qwen-image-2.1-iq8r.rad

# 2) 引擎 graph（预期在 AQL init abort）
./build/bin/radiance --config /home/rocm/qir/radiance-debug.yaml

# 3) 插件能力探测（预期 libr3d -18）
/home/rocm/qir/plugin_open_test build/radiance_home/kernels/libr3d.so

# 4) HIP 层 kernel（预期 PASS）
./build/bin/r3d_selftest build/radiance_home/kernels/libr3d.so --case gemm_bf16_nt_bias_tiled
```
