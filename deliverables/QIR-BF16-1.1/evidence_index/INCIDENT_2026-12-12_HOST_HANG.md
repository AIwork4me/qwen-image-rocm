# 事故记录：2026-12-12 09:16–09:39 主机硬挂（黑屏，电源灯 1Hz 闪烁）

## 现象
独立归因 harness（bf16 DiT 第二次连续加载 + 25 步采样 + CUDA Event 钩子）运行期间，
Windows 主机整体冻结：显示器黑屏、电源灯 1Hz 闪烁、无响应；用户长按电源键强制重启（09:39:12）。

## 证据链（Windows 事件日志 / WER，取证于 09:41–09:45）

| 时间 | 事件 | 解读 |
|---|---|---|
| 12-04 / 12-05 | `C:\WINDOWS\LiveKernelReports\WATCHDOG\*.dmp`（历史文件，被今日 WER 引用） | **该机在本次任务之前已有 GPU 看门狗挂死史** |
| 08:35:53 | WER 1001 ×7：`LiveKernelEvent P1=141`（GPU watchdog 活转储） | 时间与「Radiance(7.2 栈，16GB 显存驻留) 生成完成即被 `pkill` 强杀」精确吻合——DXG 显存释放延迟 10–60s 期间驱动受压 |
| 09:14:59 / 09:15:10 | `WUDFVerifierFailure` ×2 | 恰逢 harness 第二次启动、bf16 DiT 13.6GB 重新 staging |
| 09:16:01 | APPCRASH（svchost_webthreatdefsvc，无关噪音） | — |
| 09:24:23 之后 | 系统日志完全静默直至重启 | **内核级硬挂**（事件服务无法写入） |
| 09:39:16 | Kernel-Power 41 + EventLog 6008（意外关机） | 用户硬重启；**无 MEMORY.DMP、无 minidump** = 挂死而非蓝屏 |

## 排除项
- **睡眠（S3）排除**：无 Kernel-Power 42 入睡事件；`powercfg /lastwake` 唤醒计数 = 0。1Hz 电源灯闪烁是主板对异常断电/硬关机状态的指示。
- **WSL 内存不足排除**：那会 OOM-kill 单个进程（今晨 09:0x 已发生过一次 rc=137），不会冻结整个 Windows。
- **蓝屏排除**：无 bugcheck、无 dump。

## 根因判定（高置信）
WSL2 + ROCm（dxgkrnl/amdkmdag 路径）在**连续大批量显存加载/强杀循环**下的驱动层资源管理失效：
Radiance 16GB → pkill → ComfyUI bf16 13.6GB ×多次加载 → 独立 harness 再次加载，
且运行峰值空闲显存仅 591 MiB（贴边）、进程强杀后未等待 DXG 释放（只 sleep 1–5s）。
08:35 的 7 连 watchdog 是前兆；09:16+ 第二次 harness 加载触发最终死锁。
该机 12-04/12-05 已有同类 WATCHDOG dump，属**既有硬件/驱动脆弱性**，本任务的负载模式将其放大。

## 缓解措施（本任务立即执行）
1. **GPU 大进程退出后必须轮询 `free_vram ≥ 23000 MiB`（最长 120s）再启动下一个**（复用 k10 wait_vram 模式）；严禁 `pkill -9` 高显存占用进程。
2. 单 GPU 进程串行；两次大加载之间强制冷却 ≥10s。
3. bf16 运行前显存余量检查 ≥1500 MiB headroom；VAE 解码前 `torch.cuda.empty_cache()`。
4. 归因 harness 事件钩子降频（事件对象复用，禁止每调用新建）。
5. 事故后 GPU 状态复核：Win32_VideoController Status=OK，驱动 32.0.32029.2010（2026-11-18）未变。

## 待产品所有者决策（主机级，未实施）
- A. 更新 AMD Adrenalin 驱动（如官网有比 32.0.32029.2010 更新版本）。
- B. 注册表 TdrDelay/TdrDdiDelay 调大（把可恢复 TDR 优先于挂死）——需授权。
- C. BIOS ReBAR（既往任务已建议，可顺带复测）。
