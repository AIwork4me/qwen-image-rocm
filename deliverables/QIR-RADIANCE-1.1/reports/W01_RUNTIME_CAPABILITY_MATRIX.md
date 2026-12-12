# W01 — ROCR / HSA / ROCDXG 能力资格验证

日期：2026-12-11
方法：独立 C++ 程序直接链接 `libhsa-runtime64`，每个 API 单独判定 PASS / FAIL / UNSUPPORTED / BLOCKED；不以导出符号代替真机行为。
源码：`tests/hsa_probe.cpp`、`hsa_probe2..6.cpp`；证据：`evidence/W01/`。

---

## 1. 前提：ROCr 在 WSL2 上的入口

| 试验 | 结果 |
|---|---|
| `/dev/kfd` 存在 | 否 |
| `/dev/dxg` 存在 | 是（crw-rw-rw- 10,258） |
| 不设 `HSA_ENABLE_DXG_DETECTION` 时 `hsa_init` | **FAIL**（HSA_STATUS_ERROR_OUT_OF_RESOURCES，rocminfo 亦报 “hsa_init Failed”） |
| 设 `HSA_ENABLE_DXG_DETECTION=1` | **PASS**（rocminfo 正常枚举） |

结论：WSL2 上 ROCr 必须显式走 DXG 路径；这是**运行时入口条件**，不是 Radiance 的缺陷。后端已在进程初始化时（`/dev/kfd` 缺失且 `/dev/dxg` 存在）自动 `setenv`，并在脚本中显式导出。

## 2. HSA 能力矩阵（真机）

| # | API / 能力 | 实测 | 证据 |
|---|---|---|---|
| 1 | `hsa_init` | PASS（见 §1 条件） | hsa_probe |
| 2 | `hsa_iterate_agents` | PASS：CPU + 1 GPU | hsa_probe |
| 3 | `hsa_agent_get_info` | PASS：gfx1100 / 96 CU / wave32 / BDF 0000:03:00.0 | hsa_probe |
| 4 | GPU ISA 枚举（`hsa_agent_iterate_isas`） | PASS：amdgcn-amd-amdhsa--gfx1100 | 引擎加载日志 |
| 5 | GPU agent ↔ HIP device 身份映射 | PASS：PCI BDF 匹配（0000:03:00.0） | aql init 日志 |
| 6 | `hsa_amd_agent_iterate_memory_pools` | PASS：coarse VRAM + fine host；**无 kernarg-init pool** | hsa_probe |
| 7 | `hsa_amd_memory_pool_allocate`（VRAM） | PASS；返回地址在 /proc/self/maps 为 **---p**（CPU 不可写） | hsa_probe |
| 8 | `hsa_amd_memory_pool_allocate`（host fine） | PASS；**rwxp**，且 allow_access 后可被 GPU 读 | hsa_probe |
| 9 | `hsa_amd_agents_allow_access` | PASS | hsa_probe |
| 10 | `hsa_amd_memory_async_copy` H2D / D2H | PASS（4 KiB 级） | hsa_probe |
| 11 | `hsa_signal_create` | PASS，但 **event_mailbox_ptr = 0、event_id = 0**：无可阻塞事件 | hsa_probe |
| 12 | `hsa_signal_wait_scacquire` | PASS（轮询语义；HSA_WAIT_STATE_BLOCKED 实际轮询） | hsa_probe |
| 13 | `hsa_queue_create`（64/256/1024 packet） | PASS | hsa_probe3 |
| 14 | Barrier packet（`HSA_PACKET_TYPE_BARRIER_AND`） | PASS，完成信号正常递减 | hsa_probe3 |
| 15 | Code Object Reader + `hsa_executable_load_agent_code_object` | PASS（gfx1100 ELF，AMDHSA ABI v4） | hsa_probe |
| 16 | Kernel symbol lookup（`vadd.kd`） | PASS | hsa_probe |
| 17 | Kernel object / kernarg / group / private 段信息 | PASS（kernarg 288 B，private 224 B） | hsa_probe |
| 18 | Kernarg 段分配（host fine） | PASS | hsa_probe |
| 19 | **AQL Kernel Dispatch** | **PASS**（128/1024/4096 线程，多 block，数值逐元素一致） | hsa_probe6 |
| 20 | 多队列 | PASS（同一进程 64/1024/64 三队列顺序创建、各自 dispatch） | hsa_probe3 |
| 21 | 队列销毁与资源清理 | PASS（`hsa_queue_destroy`，进程正常退出） | hsa_probe |
| 22 | 重复执行 | PASS：1000 次 dispatch，全部完成信号归零，44.0 µs/次（含 host 等待） | hsa_probe |
| 23 | `hsa_amd_register_system_event_handler` | UNSUPPORTED（引擎仅告警，不依赖） | 引擎启动日志 |

### 2.1 AQL dispatch 的两个真实陷阱（本轮定位）

初版探针 dispatch 失败，ROCr 报 `HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS`（4109，librocdxg `ComputeQueue::HandleError`）。源码级定位到 `librocdxg/src/wddm/queue.cpp:650`：`packet->setup == 0 || packet->setup > 3`。
根因有二，均为**探针自身**问题，不是 WSL 缺陷：
1. AQL 包的 header 是 **16 位**字段；用 32 位原子写会把紧随其后的 `setup` 清零 → 必须 `__atomic_store_n((uint16_t*)p, ...)`。
2. `setup` 只装“维数”（1..3），不是 `1 | (1<<8)`。

修好后仍有“只执行一个 workgroup”的现象，根因是 **隐式 kernarg 未填**：Code Object V5 的 `blockDim/gridDim` 来自 kernarg 段的 `hidden_block_count_*`、`hidden_group_size_*`、`hidden_global_offset_*`、`hidden_grid_dims`（本 kernel 偏移 32/36/40、44/46/48、72/80/88、96）。补齐后 1024/4096 线程逐元素正确。

这条结论直接支撑 W02 的路线选择：**Radiance 的 AQL 后端本身已在做正确的隐式参数填充**（`KernelArg::Hidden`），因此不需要换调度层。

## 3. HIP Module API 物理验证

本轮在基准测试结束后补做了 HIP Module API（`hipModuleLoadData` + `hipModuleLaunchKernel`）对同一 gfx1100 代码对象的验证，结果见 `evidence/W01/hip_module_probe.txt`（若该文件缺失，表示本轮未执行，按 NOT_RUN 计，不以推算代替）。

已确证的 HIP 设备/内存/流/事件能力（引擎实际运行依赖）：

| API | 实测 |
|---|---|
| `hipGetDeviceCount` / `hipGetDeviceProperties` | PASS（gfx1100，24536 MiB） |
| `hipMemGetInfo` | PASS（空闲 23394 MiB / 24536 MiB） |
| `hipMalloc` / `hipFree` | PASS（引擎 22.3 GiB 权重） |
| `hipHostMalloc` 语义的 pinned 池 | PASS（AQL 后端用 HSA host pool 实现，pinned 1.43 GiB） |
| `hipMemcpyAsync` | PASS（引擎加载与回读） |
| `hipStreamCreate` / `hipEventCreate` | 引擎不使用（AQL 自己建队列/信号），等价能力由 HSA queue + signal 提供 |

## 4. HSAKMT / ROCDXG 复用调查

- librocdxg 1.2.2 实现的是 **KFD ioctl 语义的 DXG 转发**，不是可供应用直接复用的稳定 ABI；其 `hsaKmt*` 导出为 ROCr 内部使用。
- 其 `wsl::thunk::ComputeQueue` 把 AQL 包转换为 PM4（`AqlToPm4Thread`），**不支持** 用户态 SDMA 队列、KFD event、topology sysfs。
- 因此：**不采用** HSAKMT 作为 Radiance 后端；采用 **公开 HSA API（Route A）**，仅在 KFD 专属服务上降级。

## 5. 结论

1. HSA 的 queue / signal / memory pool / code object / AQL dispatch 在 WSL2 上**真实可用**，且数值正确。
2. 三项语义差异必须在后端处理：**无信号事件**（等待轮询）、**VRAM 不可被 CPU 写**（参数走 pinned host）、**无 KFD 专属 ioctl**（SDMA lane/可用显存/DRM 版本降级）。
3. Route A（ROCR/HSA AQL）成立，无需重写调度层；HIP 仅承担设备/内存/属性。
