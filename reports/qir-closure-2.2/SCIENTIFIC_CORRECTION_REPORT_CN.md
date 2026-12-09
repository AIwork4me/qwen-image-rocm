# SC00 科学证据纠错报告（QIR-CLOSURE-2.2）

## 1. 结论

QIR2.0/QIR2.1 的 W7900 物理实验资产被保留；Q30 首轮的错误 NN Layout 与错误
EXACT Timing Arm 被明确撤回；Q30 的最终状态修正为
`PARTIAL_WITH_DECLARED_LIMITATIONS`，不是“完整负结果”，也不是完整 GPU 资格。
当前交付 EXACT Table 未改变，产品默认未改变，产品准入仍为
`PRODUCT_ADMISSION_NOT_ESTABLISHED`。

机器可读证据：

- `HISTORICAL_EVIDENCE_MANIFEST.json`（27 项，SHA256 冻结）
- `CLAIM_RETRACTION_REGISTRY.jsonl`（18 条 Claim）
- `EVIDENCE_STATUS_MATRIX.csv`
- `EXACT_SOLUTION_PROVENANCE_MATRIX.csv`（15 条逐 Shape）
- `RECOMPUTED_COMPOSITION_SCOREBOARD.csv`（8 配置复算）

## 2. 冻结的历史证据

- main 冻结 Commit：`97d77c49732b81ed8a3df2fd538ec8cfd6ffffec`（审阅时）
- PR #17 HEAD：`cdbd842379265adb3b7e908043bca39cfad8d316`（审阅时）
- Research Tag `qir-linux-research-1.2` 指向
  `858308cf8548d06d774e5df315e7ac147f049a44`，未移动
- QIR2.1 EXACT CSV SHA256：`f7386f47bd2f318ff4536507d4751420d7ec9c9ac60f5c409dcb9124ae0e4afb`
- QIR2.1 Runtime 源、Product Gate、15-shape Operator 收据、组合/轨迹/显存收据、
  Q30 v1 原始文件、Q30 修正报告均已记录 Hash
- 历史负结果、错误实验和撤回依据未删除；失效文件保留 `*_SUPERSEDED*` 名称

## 3. 撤回清单（`RETRACTED`）

1. `NN_FASTER_BUT_NOT_BITWISE` / `nn_speedup=1.569` / `nn_stock_ms=1.68517`：
   旧 NN descriptor 用 `opB=T`，不是 `W(N,K)·X(M,K)^T`。
2. 旧 Q30 rocBLAS “EXACT” 计时臂：调用 `rocblas_gemm_algo_standard`，solution
   index 被忽略。
3. 由旧 NN/旧 EXACT 臂推导的任何跨库性能优劣与 Break-even 结论。
4. 旧 `weight_layout_status: NN_36PCT_FASTER_BUT_NOT_EXACT`。

历史数据保留在 `*_SUPERSEDED` 文件中，但不得用于当前报告、README、JSON Verdict
或交付执行摘要。交付包中已统一改为撤回/限制表述。

## 4. 仍然有效（带范围）

### 4.1 EXACT BF16 GEMM

- 15 个真实 Shape 在已测输入上与 stock PyTorch raw-byte 一致
  （`OPERATOR_VERIFY.json`；3 个真实激活 + 12 个 frozen random）。
- 15 个 Shape 有历史性能收益 microbench（W7900 冻结栈）。
- **不声明全局最优**：6/15 有逐 Shape 候选枚举（每 Shape 160 candidates、74
  EXACT）；其中 3 个交付 ID 与账本最快不同；9/15 没有逐 Shape 枚举。详见
  `EXACT_SOLUTION_PROVENANCE_MATRIX.csv`。

### 4.2 Conv2D VAE / 组合

- 单帧 Conv3D→Conv2D 数学等价特化，VAE float/RGBA（含 Alpha）历史 bitwise。
- 8 个分辨率/步数配置最终像素与 latent 历史 exact。
- 交互不是全配置近可加：仅 4/8 在 0.25s 内；2048×1536、1536×2048、2752×1536
  分别观测到 −2.19s、+3.37s、−3.56s 交互；2048×2048 为 −39.01s，且伴随 A 组
  顺序/allocator 敏感性。旧“全部 <0.25s”结论已撤回。

### 4.3 2048²/24

- 14.398% 是 A=319.8335s（clean）/323.2156s（original）与 D=273.7837s 的
  观测差异，受顺序/allocator 混杂。
- 2.507% 使用 B+C−D=280.8242s 的重构 baseline；该 baseline 是可加性假设下的
  估计，不是独立测量。
- 状态：`NOT_ESTABLISHED_CONTROLLED_REMEASUREMENT_REQUIRED`，不得用于宣传。

## 5. Q30 计数复算

来源：`RETROSPECTIVE_Q30_TN.csv`（25 条运行记录）

- 唯一 Shape：18（15 核心 + 3 扩展 16384）
- Candidate Entries：3,200（包含重复 workspace 扫描与同一 Shape 多 run）
- 实际执行：1,391
- raw-byte EXACT survivors：0
- 工作区/去重说明：`4096x24576x4096` 有 6 条 workspace/run 记录，
  `4096x4096x4096` 与 `4096x4096x12288` 各 2 条；Candidate Entry 数量不等于
  唯一算法数量。

## 6. 对 QIR2.1 的影响

- EXACT Table 未改；Runtime 计算路径未改；生产默认未改。
- 唯一影响是将“最优性”降级为有界证据，并将 Q30 旧结论从当前文档中撤回。
- 任何未来要扩大最优性声明，必须先完成 `GPU_REQUALIFICATION_BACKLOG.md` 中的
  受控候选竞争。
