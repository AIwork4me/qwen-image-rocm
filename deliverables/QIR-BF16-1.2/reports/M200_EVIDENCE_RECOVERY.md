# M200 — 证据恢复、Git 安全与任务状态审计（QIR-BF16-1.2-M2）

**日期**: 2026-12-12　**执行人**: M2 会话　**结论**: 证据完整、备份已验证、可继续 GPU 科研

## 1. Git 状态审计（实测，非历史汇报）

| 项 | 实测值 |
|---|---|
| 实际 HEAD | `07a2f89428d3167c7500e6c6f64ff2ae30b378dd`（与历史汇报一致，未被覆盖） |
| 当前分支 | `mission/qir-bf16-1.2-memory-bounded` |
| 工作树 | 干净（仅历史 untracked：bench 探针/campaign 产物/tunableop CSV，均非本次任务产物） |
| 未推送提交 | 3 个：`ad3e94a`、`533bfc9`、`07a2f89`（GitHub 间歇故障所致） |
| 远端 | `origin = github.com/AIwork4me/qwen-image-rocm`（**partial clone, blob:none**） |
| 草稿 PR | PR #26（S06 A7 v1 时创建）；PR #25（2.0 任务，OPEN） |

**重要发现**：本仓库是 `--filter=blob:none` 部分克隆——`git bundle --all` 会触发从 GitHub
批量拉取缺失 blob（<50KB/s 限速下不可行，已实测中止）。备份策略据此调整（见 §2）。

## 2. 备份产物（backups/QIR-BF16-1.2/）

| 产物 | 内容 | 验证 |
|---|---|---|
| `qir-bf16-1.2-unpushed.bundle` | `origin/branch..HEAD`（3 个未推送提交 + 全部本地 blob） | `git bundle verify` 通过（含 07a2f89，先决 d3a3cb4） |
| `HEAD.txt` | HEAD/分支/时间戳 | 写入成功 |
| `SHA256SUMS` / `evidence_manifest.json` | 全部证据文件哈希与清单 | 本次生成 |

恢复方法：在拥有 `d3a3cb4`（已推送至远端）的克隆中
`git bundle verify <bundle> && git fetch <bundle> HEAD:recovered`。

**注意**：bundle 为 thin（先决提交在 GitHub 远端）。若 GitHub 与本地同时丢失，已推送部分
本就不可恢复；未推送部分由本 bundle 完整覆盖。已推送历史的安全性等同 GitHub 本身。

## 3. 证据双写核验（MD5 逐一比对）

- WSL `~/qir/bf16_12/evidence/` ↔ 仓库 `deliverables/QIR-BF16-1.2/evidence_index/`：
  E0001–E0008 result JSON、triton_fa.jsonl、triton_fa_v2.jsonl、gemm_bench.jsonl、
  attn_probe.jsonl、smoke_kernel.isa.txt —— **全部 SYNCED**。
- 账本快照刷新：`memory_ledger_live_2026-12-12.jsonl`（92 行正式账本）、
  `experiment_registry.jsonl`（E0001–E0008 全部 EXP_BEGIN 在案）已补入 evidence_index。
  注：旧 `memory_ledger.jsonl`（166 行）为 S01 故障注入 qualification 超集快照，保留不动。

## 4. GPU / 机器健康现状（M2 会话开始时）

- `free_vram = 23305 MiB / 24536 MiB`（空闲、健康）；
- 无残留 GPU 进程；`gpu_worker.lock` 为 12:37 E0008 结束后的陈旧锁（无存活 PID 持有，
  下次 worker 启动按监督器既定陈旧锁逻辑接管）；
- E0001–E0008 账本无 OOM / DEVICE_LOST / DRIVER_TIMEOUT / HOST_VRAM_STUCK 事件
  （8 个 EXP_FAIL 全为良性软件错误，详见 AQ01 §4）。

## 5. 环境复核

- venv：`~/qir/bf16/venv`（Python 3.12, torch rocm10.2 栈）在位；
- GPU Worker 环境配方（HSA_ENABLE_DXG_DETECTION=1, ROCPROFILER_REGISTER_ENABLED=0）
  由 gpu_worker.py 强制注入，无需手工设置；
- GitHub 匿名连通性恢复（能返回 repo not found/clone 响应），但孟总产品仓库
  `9zzg/moduoduo-Runtime-Image` 与 `9zzg/Hardwear-Station-AMDTest` 均为私有不可访问
  （详见 AQ02）。

## 6. 推送策略（GitHub 间歇故障下）

- 不阻塞本地科研；阶段性提交保持本地 + bundle 增量备份；
- 低频重试推送（每次会话收尾 ≤2 次），不 force push、不改历史、不降 TLS。

## 7. 遗留裁决

```
EVIDENCE_INTEGRITY_GATE = PASS（双写核对 + SHA256 + bundle verify）
GIT_BACKUP             = BUNDLE_VERIFIED（unpushed 范围）
REMOTE_PUSH            = PENDING（3 commits，GitHub 间歇故障）
MACHINE_SAFETY_GATE    = PASS（会话开始态：GPU 空闲、无残留、账本零机器级事故）
```
