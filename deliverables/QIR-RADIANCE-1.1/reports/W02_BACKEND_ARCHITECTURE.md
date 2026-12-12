# W02 — Runtime 架构与 Backend 选择

日期：2026-12-11
结论：**采用 Route A（ROCR/HSA AQL），以“平台能力降级”实现 WSL2 兼容；不引入 HIP Runtime backend，不实现 KFD 模拟器。**

---

## 1. 现有架构（源码事实）

Radiance 2.9.0 的 device 层只有一个执行后端：`core/device/aql.cpp`（5900 行）。

- **队列**：每个 stream 一条 **HSA AQL 队列**（`hsa_queue_create`，`core/device/aql.cpp:2221` 附近），doorbell 用 `hsa_signal_store_relaxed(q->doorbell_signal, idx)`。这部分本来就是公开 HSA API。
- **提交**：直接写 AQL packet（`a_launch` / `PlayRun::put`），保留低开销调度。
- **信号**：HSA signal（`hsa_signal_create`），等待由 KFD event 唤醒。
- **内存**：VRAM/参数环由 HSA memory pool 或 hipMalloc；pinned host 由 HSA host pool。
- **KFD 专属**：`/dev/kfd` 打开、`WAIT_EVENTS`、SDMA 用户态队列（`AMDKFD_IOC_CREATE_QUEUE` + render node mmap）、`AVAILABLE_MEMORY`、DRM 版本、topology sysfs。
- **HIP 的角色**：设备枚举/属性/PCI、hipMalloc/hipFree、fat-binary 注册；**不承担 kernel 提交**（`hipLaunchKernel` 被 core 拦截）。

因此“换 backend”并不需要重写调度；需要的是把 KFD 专属服务**降级为可选**。

## 2. 路线判定

| 路线 | 判定 | 理由 |
|---|---|---|
| A. ROCR/HSA AQL | **采用** | W01 实测 queue/signal/code object/dispatch 全部 PASS；保留 AQL、异步、低开销提交；改动局限在平台服务 |
| B. HIP Runtime Backend | 不采用 | 现有 `core/device/hip.cpp` 只实现设备/内存，streams/events/copies 全部指向 AQL；改成 HIP 提交等于重写 5900 行调度并丢掉 dispatch 开销优势，且 W01 已证明 A 可行 |
| C. HSAKMT/ROCDXG | 不采用 | librocdxg 是 ROCr 内部 KFD 转发层，无稳定 ABI；不伪造设备文件/ioctl |

## 3. 跨平台抽象（实际实现）

不新增一层“backend 接口”，而是把 **KFD 服务**抽成“有则用、无则降级”的平台能力。判定点单一：`init_devices()` 里 `open("/dev/kfd")` 失败且 `/dev/dxg` 存在 → `G().kfd = -1`（ROCr-only 模式）。

| 能力 | Linux/KFD | WSL2/ROCDXG | 选择方式 |
|---|---|---|---|
| 设备枚举 | HIP + HSA（PCI BDF 匹配） | 相同 | 无差异 |
| VRAM 主机可写性 | topology mem_banks | 实测分配 + /proc/self/maps | `vram_host_writable()` 返回 -1 时实测 |
| 参数环位置 | BAR 覆盖 VRAM 时用 VRAM | 必用 pinned host | 上一条的结果 `host_kargs` |
| 主机等待 | KFD event（睡眠） | 轮询信号 + fault 检查 | `kfd < 0` 或信号无 event |
| 设备间拷贝 | SDMA lane（copy list） | copy kernel（后端既有回退） | `dma_open()` 失败即回退 |
| 剩余显存 | `AVAILABLE_MEMORY` | -1（未知），由 runtime 拒绝 | `card_available() < 0` |
| DRM 版本 / render node | 读 sysfs | 不可用；本机 HIP 7.2 不触发 | 调用点已带失败分支 |

**没有静默回退 CPU**：若 GPU 不可见，`aql_backend_if_present()` 返回 null → 引擎的 `select_backend()` 记录 “no device is visible -- using the host backend”，并在启动报告里明示；本轮实验全程 GPU 路径。

## 4. 代码变更（最小化）

1. `core/device/aql.cpp`
   - 进程静态初始化：`/dev/kfd` 缺失且 `/dev/dxg` 存在时 `setenv("HSA_ENABLE_DXG_DETECTION","1",0)`。
   - `init_devices()`：kfd 缺失不再 abort；fault 信号无 event 不再拒绝。
   - `vram_host_writable()` 返回 -1 时，用真实 VRAM 分配 + `/proc/self/maps` 判定并据此设置 `host_kargs`。
   - `host_wait()`：`kfd < 0` 时走既有轮询路径。
   - 新增 `RADIANCE_AQL_TRACE`（默认关闭）：每条 dispatch 一行 CSV，作为 W05/W06 的运行时证据。
2. `libr3d/r3d_rows.cpp`
   - `rad_plugin_open()`：无 KFD topology 时用 HIP `gcnArchName` 前缀判定 gfx11。
   - 新增 `attn_dense` 768 / 1152 两行（kernel 早已编译，缺注册）。
3. 未改动任何 kernel 数学、未改动 AQL 提交语义、未引入新依赖。

## 5. 风险与限制

- WSL2 上**没有信号事件**，host 等待是轮询（nanosleep 20 µs 粒度）。这会让“每步末尾等待”的唤醒延迟高于原生 Linux；本轮未做事件替代优化（见 W07 的 P1 项）。
- **SDMA lane 不可用**，大块 host↔device 拷贝退化为 copy kernel，占用 CU；本轮实测 copy kernel 1419+314 次/图，是 1024² 时间的一部分（见 W07）。
- bar 不可写 ⇒ 每次 dispatch 的参数由 CPU 写 host 内存、GPU 经链路读取；这是 launch 开销的主要来源。
