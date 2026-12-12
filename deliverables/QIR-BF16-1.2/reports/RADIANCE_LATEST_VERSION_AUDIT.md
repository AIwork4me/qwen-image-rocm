# S02.1 — Radiance 最新版本审计（QIR-BF16-1.2）

**核查日期**: 2026-12-12　**方式**: Codeberg 上游 Web 核查 + 本地源码比对

## 结论

| 项 | 值 |
|---|---|
| 上游 | `https://codeberg.org/StillDeadcode/radiance.git`（Apache-2.0，200 stars / 128 forks / 1,328 commits） |
| **最新 Release** | **2.9.0（2026-12-10 16:50 +01:00）** |
| 次新 | 2.8.0（2026-12-09）；共 49 个 tags |
| 本地研究副本 | `~/qir/src/radiance-2.9.0`（project VERSION 2.9.0，与上游最新一致） |
| 上游近期 BF16/gfx1100 专项 commit | 可见提交列表中无（BF16/gfx110x 仅见于 README 能力描述） |

**裁决**：本地 2.9.0 即上游最新版，**无需更新**；不存在"最新版新增 BF16 能力"待核查项。
上游可见最近提交无 BF16/gfx1100 主题——普查以本地 2.9.0 源码为准即代表最新状态。

## 局限

- Codeberg 页面仅显示最新 release 与部分提交；完整 2.9.0→HEAD 增量 diff 未逐条审阅（本机 git clone 上游受限速 <50KB/s）。若 2.9.0 后有 hotfix 提交，以本地版本为准的结论仍代表该 release 的能力集。
