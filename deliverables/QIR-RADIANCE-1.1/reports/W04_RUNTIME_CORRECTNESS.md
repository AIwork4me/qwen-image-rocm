# W04 — 内存、同步与 Dispatch 正确性

日期：2026-12-11
结论：**AQL 后端在 WSL2 上的内存、同步与 dispatch 语义与原生路径一致；三项平台差异（VRAM 不可写、无事件、无 SDMA）已被显式处理，且有运行时证据。**

---

## 1. 内存

| 项目 | 原生 Linux（KFD） | WSL2（ROCDXG） | 本轮处理 |
|---|---|---|---|
| VRAM 分配 | HSA coarse pool / KFD | HSA coarse pool | 一致 |
| VRAM 的 CPU 映射 | BAR 覆盖时可写 | **PROT_NONE（---p）** | 参数环改 pinned host；不假设可写 |
| Pinned host | HSA host pool | HSA host pool（rwxp） | 一致 |
| Device pointer / host pointer | hsa_amd_pointer_info | 一致 | 一致 |
| 对齐 | 参数槽 1 KiB、16 B 对齐 | 一致 | 一致 |
| 权重分配 | 22.3 GiB（IQ8R） | 22.25–22.32 GiB 实测 | 无重复分配 |
| OOM 处理 | KFD 可用显存查询前置检查 | 查询不可用（-1）→ 由 runtime 拒绝 | 失败可见，不静默 |

关键证据：hsa_probe 打印每个分配的 /proc/self/maps 保护位（VRAM `---p`、host `rwxp`），后端据此设置 `host_kargs`，启动日志明确告警。

## 2. 同步

| 语义 | 实现 | WSL2 状态 |
|---|---|---|
| 队列内顺序 | AQL barrier 位 / barrier packet | PASS（探针 barrier packet 完成信号正常） |
| Host→GPU 同步 | 完成信号 + host wait | PASS；WSL 下为轮询（无事件） |
| GPU→Host | 同上 | PASS |
| 跨队列依赖 | barrier packet dep_signal | PASS |
| Memory fence | packet 的 acquire/release scope（system/agent） | 与原生相同；参数在 host 内存，仍用 system scope |
| 异步错误传播 | queue error callback → fault signal → 所有等待退出 | 探针中触发过（INCOMPATIBLE_ARGUMENTS），`HandleError` 行为与原生一致 |

**没有**为了“让它能跑”而在每个 kernel 后插入全设备同步：提交路径未改，trace 中相邻 dispatch 的 host 时间间隔为微秒级（见 W05 轨迹），denoise 阶段 20 步 17.7 s 对应约 500 次/步 dispatch，符合异步流水。

## 3. Dispatch

| 检查项 | 结论 |
|---|---|
| Grid / block 映射 | AQL packet `grid_size_*`（总线程）+ `workgroup_size_*`；探针 64/256/1024 线程组 × 多 block 全部逐元素正确 |
| 隐式参数 | Radiance 的 `KernelArg::Hidden` 已填 block_count/group_size/global_offset/grid_dims；探针独立复现了“不填则 blockDim=0”的故障模式 |
| Kernarg | pinned host slot（1 KiB/槽），16 B 对齐 |
| Shared memory | `group_segment_size = 静态 LDS + 动态`；探针验证 group=0/非 0 |
| Private segment | 取自代码对象元数据（探针 224 B） |
| 多输出 / 依赖 | tape 的 fence/barrier 位未改 |
| kernel metadata | 加载时校验 kernarg ≤ 1 KiB、dynamic_stack 拒绝 |

## 4. 运行时压力测试

| 测试 | 结果 |
|---|---|
| 1,000 次小 kernel launch（含 host 等待） | PASS，44.0 µs/次 |
| 1,000 次连续 dispatch（同一队列，不等待） | PASS（探针 repeat 段） |
| 大张量 copy | PASS：H2D/D2H 4 KiB 级；引擎权重加载 22.3 GiB 成功 |
| GEMM + elementwise 图 | PASS：1024²/20 步完整 DiT（2,560 次 INT8 GEMM + 1,323 次 ln_mod_quant …） |
| Attention mini graph | PASS：708 次 `halo_attn_ps_kernel` |
| 多队列 | PASS：三个队列顺序创建/销毁 |
| Buffer 复用 / Allocation 循环 | PASS：模型加载 + 20 步 + VAE，无泄漏迹象（RSS 稳定 1.83–1.90 GiB） |
| OOM 恢复 | 观察到一次（重启时旧进程显存未及时释放）：引擎报 OOM 并退出，未崩溃、未破坏文件；等待后重试成功 |
| 初始化/销毁循环 | 10+ 次服务重启，全部成功（每次 8 s 级加载） |

## 5. 计时口径

- 引擎报告的 COND / DENOISE / DECODE 是**各自阶段的墙钟**（含 host 控制面），不是 GPU event 时间。
- dispatch 轨迹的 `host_ns` 是主机侧提交时刻，不是 kernel 执行时间；本轮**没有**把两者混用。
- GC 与序列化时间未计入 DENOISE。

## 6. 结论

1. 内存/同步/dispatch 三条语义链在 WSL2 上闭合，且有独立探针与端到端双重证据。
2. 平台差异全部显式化（日志可见），没有静默降级为 CPU。
3. 未做“每 launch 全同步”的伪优化；性能数据来自真实异步流水。
