# S00.1 — Crash Root Cause Report (QIR-BF16-1.2)

**日期**: 2026-12-12　**平台**: Windows 11 26300 + WSL2 Ubuntu 24.04.3 + RX 7900 XTX (gfx1100, 24536 MiB)
**取证来源**: Windows 事件日志 / WER / WHEA CPER / WSL 侧 server.log / harness.log（全部只读取证，未复现）

---

## 1. 事故总表（2026-12-12 当日三次整机硬挂）

| # | 窗口 | 路线 | 负载 | 死亡点 | 恢复方式 |
|---|---|---|---|---|---|
| H1 | 09:24:23→09:39:16 | 独立归因 harness（事件钩子全量版） | bf16 DiT 13.6GB 第二次连续加载 + 25 步采样 | 采样后 sync + empty_cache + VAE 解码边界；日志静默 15 min | 长按电源键（黑屏，电源灯 1Hz） |
| H2 | ~09:51→10:55:54 | 独立归因 harness（钩子已降频 3 步窗口版） | 同上 | **完全相同边界**；25/25 步完成（1.09 s/步）后无输出写出 | 长按电源键（画面冻结，电源灯**红色** 1Hz = 主板保护态） |
| H3 | 11:15:12→11:17:51 | **ComfyUI 服务器路线**（attrib_run2） | TE int8 8.9GB staged + **DiT bf16 13571MB** + WanVAE 644MB | 25/25 步完成（~52s）→ "Requested to load WanVAE" 后日志终止于 11:15:12 | 长按电源键 |

**H3 关键证据**（本次会话新取证，推翻"服务器路线安全"的旧结论）：

- `~/qir/bf16/evidence/B01/attrib_run2/server.log`：25/25 步全部完成，随后 WanVAE 644MB staged，文件尾部大片空白填充（冻结时缓冲区半写），mtime 11:15:12。
- Windows 系统日志 10:59:49→11:17:54 **完全静默 18 分钟**（内核级硬挂，事件服务无法写入）。
- 11:17:54 开机后 11:18:17 WHEA-Logger 事件 3 补录（固件级 CPER 回放，与前两次开机模式一致）。
- 11:21:17-18 WER 补报 **6× LiveKernelEvent P1=141**（GPU watchdog 活转储，产生于挂死窗口内）。
- Kernel-Power 41 @11:17:54，无 6006/107/109（非正常关机、非正常重启）。

**附带事故（未挂机，进程级）**：attrib_run（rocprofv3 包装的 ComfyUI 运行，~11:05-11:11）在 rocprofv3 剂量下发生 `torch.AcceleratorError: CUDA error: an illegal memory access was encountered (hipErrorIllegalAddress)`，随后 rocprofv3 收 SIGINT 退出。表明 rocprofv3 注入下还存在内核级非法访存风险——S11 性能测量体系中 rocprof 路线须降级为可选并单独门禁。

## 2. 证据链汇总

| 证据 | 内容 | 指向 |
|---|---|---|
| WHEA CPER（UEFI VenHw 固件上报） | 09:51:12 产生一条；10:56:20 / 11:18:17 每次开机回放同一事件源，负载字节完全相同 | **固件级硬件错误**，非 OS 驱动可恢复事件 |
| BugcheckCode=0（三次） | 无蓝屏、无 MEMORY.DMP/minidump | 挂死发生在 TDR/bugcheck 机制可用之前（硬件/固件层先死）；TdrDelay=10 对 H2/H3 无效 |
| 电源灯红色 1Hz（H2） | 主板保护态指示 | 供电/硬件级事件特征 |
| 历史 WATCHDOG dump | 12-04 / 12-05 已有 `LiveKernelReports\WATCHDOG\*.dmp` | **既有脆弱性**，先于本任务存在 |
| 7× LiveKernelEvent 141 @08:35:53 | 与「Radiance 16GB 生成完成即被 pkill 强杀、DXG 释放延迟 10–60s」精确吻合 | 驱动层受压前兆（软件层放大器） |
| 采样全部完成 + 死于 VAE 边界（H1/H2/H3 三次一致） | 非加载期、非采样期死亡 | 高驻留（13.6GB+）+ 大规模显存驱逐/分页转换（WDDM/DXG 路径）+ VAE 解码复合应力 |
| 服务器路线 3 次存活 → 第 4 次（H3）死亡 | 上午 3 次 ComfyUI 同类负载存活 | 存活非豁免；累积满载时长（当日累计 ~40+ 分钟满载）是协变量 |
| 小足迹 GPU 全天零事故 | r00 电池（vector_add/小 GEMM/memcpy，11:09 复跑 PASS）、512² 冒烟、free_vram 查询 | 风险与显存驻留规模 + 持续满载时长强相关 |

## 3. 候选根因裁决（按任务书 §S00.1 分类法）

| 候选根因 | 裁决 | 依据 |
|---|---|---|
| VRAM Exhaustion | **部分成立（放大器）** | H1-H3 均为 13.6GB+ 驻留贴边运行（H1 峰值空闲仅 591MiB），但未到 OOM |
| GPU Workspace Explosion | 否 | 无 workspace 异常增长证据 |
| Attention Score Materialization | 否 | 死亡点不在 attention（采样已完成） |
| WDDM Residency Pressure | **成立（触发路径）** | 三次死亡均在"大驻留驱逐 + VAE 加载"的分页转换边界 |
| Host Memory Exhaustion | 否 | 主机内存不足会 OOM-kill 单进程，不会冻结整机 |
| GPU Driver Timeout | 否 | TDR 未触发（BugcheckCode=0），是挂死不是超时 |
| Kernel Illegal Memory Access | 部分（另案） | attrib_run 的 hipErrorIllegalAddress 是进程级崩溃，非挂机原因；rocprof 注入相关 |
| Unknown | **主因落在分类法之外** | 见下 |

## 4. 根因判定（综合，高置信）

```
ROOT_CAUSE = HARDWARE_MARGINAL_FAULT_PRIMARY   （分类法外，如实标注）
  组件定位 = UNCONFIRMED（GPU 核心 / 显存 / PCIe·供电 之一，待物理检查）
  软件触发器 = 满驻留(≥13.6GB) + 采样后大驱逐/分页 + VAE 解码复合应力
  放大器 = 贴边显存运行、强杀后未等 DXG 释放、当日累积满载时长
  既有条件 = 12-04/12-05 WATCHDOG dump 历史（故障先于本任务存在）
```

**判定依据**：WHEA 固件级 CPER 三次开机回放 + 红 LED 主板保护态 + BugcheckCode=0（TDR 不可用）+ 三次死亡点完全一致 + 与路线无关（harness/服务器路线均死）+ 小足迹负载零事故。软件层（WDDM/DXG 分页路径）是触发器与放大器，非根因。

## 5. 对 QIR-BF16-1.2 的直接安全推论（写入 S01 策略）

1. **绝对禁止进入死亡域**：单实验驻留 <8GiB（阶段预算 2/4/8/12 逐级），永不加载完整模型，永不组合"大驻留 + VAE 解码"。
2. **满载时长预算**：单实验连续满载 ≤10 min；超时强制冷却 ≥60s；当日累计满载 >40 min 触发当日 GPU 熔断（三连挂均在当日累计满载 ~40 min 后）。
3. **冷却与串行**：大进程（>2GiB）退出后轮询 free_vram ≥23000 MiB（≤120s）才可调度下一个；两次实验间 ≥10s 冷却；单 GPU Worker。
4. **遥测**：所有 GPU 实验 1Hz amdsmi 功率/温度留档；功率/温度异常即熔断。
5. **rocprof 降级**：rocprofv3 注入路线从默认测量手段降级为可选（attrib_run IMA 前科），使用前单独准入。
6. **禁改主机**：不修改 TDR（已证明无效）、不强制 GPU Reset、不动驱动保护。

## 6. 待产品所有者决策（主机级，本任务不实施）

- 断电检查显卡 2×8pin 供电线 / PCIe 插槽 / 风道（首要）；
- AMD Adrenalin 驱动更新（现 32.0.32029.2010，2026-11-18）；
- 可选：功率上限 -10% 复测定位供电边际；BIOS ReBAR（既往任务已建议）。

## 7. 证据文件索引

| 文件 | 位置 |
|---|---|
| 本报告 | `deliverables/QIR-BF16-1.2/reports/S00_CRASH_ROOT_CAUSE_REPORT.md` |
| 1.1 事故报告（H1/H2 原始取证，含 WHEA 原文） | `deliverables/QIR-BF16-1.1/evidence_index/INCIDENT_2026-12-12_HOST_HANG.md` |
| WHEA CPER 原始记录 | `work/bf16/whea_raw.txt`（18KB, 11:01:30） |
| H3 server.log（冻结现场） | WSL `~/qir/bf16/evidence/B01/attrib_run2/server.log` |
| rocprof IMA 崩溃日志 | WSL `~/qir/bf16/evidence/B01/attrib_run/server.log` |
| 事件日志扫描脚本/输出 | `work/bf16_12/s00_events.ps1` / `s00_third_window.ps1` |
