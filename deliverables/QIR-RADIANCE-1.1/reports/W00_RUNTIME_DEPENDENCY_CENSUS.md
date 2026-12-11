# W00 — 证据恢复与 Runtime 依赖普查

日期：2026-12-11（Asia/Shanghai）
阶段结论：**历史资产恢复 PASS；Runtime 依赖普查完成（28 项）；确认两个已知 P0，并新发现 4 个 WSL 相关依赖点（D03 信号事件、D04 VRAM 可写性、D05 参数环、D18 VAE 宽头 attention 注册）。**

---

## 1. 资产恢复核对

| 项目 | 期望（任务书） | 实测 | 状态 |
|---|---|---|---|
| 研究仓库 | AIwork4me/qwen-image-rocm | origin 一致，branch `mission/qir-radiance-1.0-wsl2-gfx1100`，HEAD `b0d6316` | PASS |
| 上一阶段 PR | #23 | Draft PR #23 仍为 OPEN | PASS |
| Radiance 源码 | 2.9.0 / acd90986 | 本地 tar `radiance-2.9.0.tar.gz`（80,574,216 B），解包 3.1 GB | PASS |
| 模型 | IQ8R rev 6f3ec954，17,324,531,712 B，SHA256 99656ced… | 本地 `qwen-image-2.1-iq8r.rad` 17,324,531,712 B，SHA256 前缀一致（上一阶段已逐字节校验 HF LFS OID） | PASS（未重复下载） |
| 构建 | gfx1100，608 步 | `build/` 现有 ninja 目录，RelWithDebInfo，RAD_GPU_TARGETS=gfx1100，RAD_WITH_HIP=ON | PASS |
| 插件产物 | libr3d/libgeneric | libr3d 246 kernels / 80 fat binaries；libgeneric 316 / 59，均 gfx1100 | PASS |

冻结清单见 `manifests/`。

## 2. 环境实测

| 项目 | 值 | 来源 |
|---|---|---|
| Host | Windows 11 10.0.26300.10248 | `wsl --version` |
| WSL | 3.0.5.0，kernel 6.18.58.1-microsoft-standard-WSL2 | 同上 |
| 发行版 | Ubuntu 24.04.3 LTS | `/etc/os-release` |
| GPU | Radeon RX 7900 XTX，gfx1100，96 CU，wave32，24536 MiB | hsa_probe / HIP |
| BDF | 0000:03:00.0 | HSA_AMD_AGENT_INFO_BDFID |
| Windows 驱动 | 32.0.32029.2010（2026-11-18） | Win32_PnPSignedDriver |
| ROCm | 7.2.4（hsa-rocr 1.18.0.70204） | dpkg |
| HIP | 7.2.53211 | hipRuntimeGetVersion |
| librocdxg | 1.2.2 | dpkg / 文件 |
| 设备节点 | `/dev/dxg` 存在；`/dev/kfd` 不存在 | ls |
| Host RAM | 15.50 GiB total / 14.79 GiB available | free / 启动报告 |
| Swap | 4.00 GiB，0 使用 | free |
| 磁盘 | / 924 GiB 可用 | df |

### 2.1 16.13 GiB 模型与 15.5 GiB Host RAM

结论：**限制真实存在，但不阻塞**。实测引擎策略：token embedding（1.16 GiB/rank）固定放 host pinned（`placement: token embedding ... ram (default)`），VRAM 权重 15.02 GiB + KV 625 MiB + 6.40 GiB activation arena；模型加载峰值 Host RSS 1.84 GiB（进程内），全程无 swap。文件大小 16.13 GiB ≠ 进程内存：容器按 tensor 流式读入并把大部分权重直接落 VRAM，host 侧只保留 embedding 与 pinned 池（启动报告 `pinned by this process 1.43 GiB`）。

## 3. 依赖普查方法与结果

扫描模式：`/dev/kfd`、`/dev/dri`、`/sys/class/kfd`、`/sys/class/drm`、`KFD ioctl`、`hsaKmt`、`doorbell`、`event`、`topology`、`queue`、`VM mapping`。
全树命中 66 处、16 个文件；逐条判定后归并为 **28 个依赖项**，完整矩阵见 `evidence/W00/runtime_dependency_matrix.csv`。

分布：

| 文件 | 命中 | 性质 |
|---|---:|---|
| core/device/aql.cpp | 32 | AQL 后端（queue/内存/等待/DMA lane/可用显存/DRM 版本） |
| core/device/hip.cpp | 3 | /sys/class/drm VRAM 计数器（已有 hipMemGetInfo 回退） |
| core/diag/{checks,sysinfo}.cpp | 5 | 诊断与启动报告（装饰性） |
| core/util/stallwatch.cpp | 4 | ioctl 名称格式化（无设备访问） |
| libr3d/r3d_rows.cpp | 2 | `rad_plugin_open` 家族准入 |
| libr2d/libr4d/libv20/libhalo/libcdna/plugin glm | 11 | 同上，各家族准入 |
| tests/* | 7 | 测试装置，不参与产品路径 |

### 3.1 关键判定

| 编号 | 依赖 | WSL 结论 |
|---|---|---|
| D01 | `open("/dev/kfd")` | **P0，已解决**：无 kfd 但有 /dev/dxg 时 backend 继续启动，KFD ioctl 服务整体降级 |
| D02 | `AMDKFD_IOC_WAIT_EVENTS` | **P0，已解决**：改为轮询信号（已有路径） |
| D03 | 信号必须带 KFD event | **P0，已解决**：WSL 下 `amd_signal_t.event_mailbox_ptr == 0`，启动不再要求 |
| D04 | VRAM 主机可写性判定读 topology | **P0，已解决**：改为对真实 VRAM 分配读 /proc/self/maps 保护位（WSL 为 `---p`） |
| D05 | 参数环放 VRAM | **P0，已解决**：D04 判定后自动落 pinned host 内存 |
| D06/D10 | render node / DRM 版本 | 仅 HIP≥7.16 的 vmem 路径与 DMA lane 使用；本机 HIP 7.2 不触发 |
| D07/D08 | 用户态 SDMA 队列 | 不可用；copy list 自动退化为 copy kernel（后端既有回退，实测 1419+314 次 copy kernel） |
| D09 | `AMDKFD_IOC_AVAILABLE_MEMORY` | 返回 -1（“未知”），`card_has_room` 放行，由 runtime 自己拒绝 |
| D17 | libr3d 家族准入读 sysfs | **P0，已解决**：无 topology 时用 HIP gcnArchName |
| D18 | VAE 宽头 attention 缺 row | **P0，本轮新发现，已解决**：kernel 已编译 768/1152，缺 row 注册 |

## 4. 结论

1. 历史资产完整、可复现，未重复下载模型、未重做已完成的 R00/R02 工作。
2. Radiance 对 Linux KFD 的依赖集中在 **AQL 后端 + 各插件 open()**，共 28 项；其中 6 项在本轮被判定为 WSL 阻塞并修复，其余为可选/装饰性/不适用。
3. 仅修 `aql.cpp` 和 `r3d_rows.cpp` 并不够：D03/D04/D05 是 WSL 真实语义差异，D18 是模型侧真实缺口；本报告全部列出并逐项给出兼容状态与测试方法。
