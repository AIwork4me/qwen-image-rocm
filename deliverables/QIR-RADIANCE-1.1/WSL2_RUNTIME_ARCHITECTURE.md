# WSL2 Runtime 架构（QIR-RADIANCE-1.1）

## 1. 分层

```
engine (core/engine*.cpp)
  └─ device backend  (core/device/dispatch.cpp: 选择 "aql" 或 "host")
       ├─ aql backend (core/device/aql.cpp)
       │    ├─ HSA AQL 队列 / packet / 信号 / code object   ← 公开 HSA，WSL 可用
       │    ├─ 内存：HSA pool（VRAM）+ pinned host pool
       │    ├─ 参数环：VRAM（BAR 覆盖）或 pinned host（WSL）
       │    └─ KFD 服务：事件等待 / SDMA 队列 / 可用显存 / DRM   ← 可选，缺失即降级
       └─ hip 辅助 (core/device/hip.cpp)：设备枚举、属性、hipMalloc/Free、fat-binary 校验
```

## 2. 启动序列（WSL2）

1. 进程静态初始化：`/dev/kfd` 不存在且 `/dev/dxg` 存在 → `setenv("HSA_ENABLE_DXG_DETECTION","1",0)`。
2. `hsa_init()`（ROCr 经 librocdxg 打开 DXG）。
3. `hsa_iterate_agents` 找 GPU/CPU；HIP 枚举设备；按 **PCI BDF** 匹配 HIP ordinal ↔ HSA agent。
4. `open("/dev/kfd")` 失败 → `kfd = -1`，打印降级说明，继续。
5. 每个 agent 取 VRAM pool；无 topology 时**实测** VRAM 的 CPU 可写性（`/proc/self/maps`）。
6. 若 VRAM 不可写 → `host_kargs = true`：参数环进 pinned host pool。
7. 创建 fault 信号；无 event 也接受（等待走轮询）。

## 3. 提交路径（每 kernel）

```
a_launch()
  ├─ reserve() 取 AQL ring 槽（`hsa_queue_add_write_index` 语义）
  ├─ 写 kernel args 到 slot（host 内存；GPU 经链路读）
  ├─ 填 dispatch packet：setup=维数、grid、workgroup、private/group segment、kernel object
  ├─ 填隐式 kernarg：block_count/group_size/global_offset/grid_dims
  ├─ header 16 位原子发布（barrier + acquire/release scope）
  └─ doorbell：`hsa_signal_store_relaxed(q->doorbell_signal, slot)`
```

## 4. 同步

- 队列内：AQL barrier 位 + barrier packet。
- Host 等待：完成信号 → 无 event 时轮询（`hsa_signal_load_scacquire` + 20 µs nanosleep），带 fault 检查。
- 跨队列：barrier packet 的 dep_signal。

## 5. 与原生 Linux 的差异

| 项 | 原生 | WSL2 |
|---|---|---|
| 队列/包/信号/code object | HSA | HSA（同） |
| 参数位置 | VRAM（BAR 覆盖时） | pinned host |
| Host 等待 | KFD event（睡眠） | 轮询 |
| 设备间拷贝 | SDMA lane | copy kernel |
| 可用显存 | KFD 查询 | 未知（runtime 拒绝） |
| topology/DRM | sysfs | 不可用（降级） |

## 6. 失败模式

- 无 GPU：`aql_backend_if_present()` 返回 null → host backend，并在日志明示（不静默）。
- 缺 `/dev/dxg` 且缺 `/dev/kfd`：启动失败并说明原因。
- VRAM 不足：`card_has_room` 放行（无 KFD 查询），由 runtime 分配失败暴露；模型加载失败会重试一次（脚本层）。
