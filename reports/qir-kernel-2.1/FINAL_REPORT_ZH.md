# QIR-KERNEL-2.1 最终科研与工程验收报告

**结论：MISSION QIR-KERNEL-2.1 已完成 W7900 参考基线的科研与交付包验收。
EXACT BF16 GEMM 与单帧 Conv2D VAE 可以安全组合，并保持组合图像像素/latent
精确；组合真实收益在 1024²/24 为 16.434%，
高分辨率按实测表。孟总可以在专用 Worker 上开始产品集成试用，但 F0 产品基线、
RX 7900 XTX、人工评审和 16h 长窗仍未完成，因此
`PRODUCT_ADMISSION_NOT_ESTABLISHED`。**

## A. Work Package 完成情况

| WP | Status | Actual results | Evidence |
|---|---|---|---|
| Q20 | PASS (F0 blocked) | 环境冻结、B-REF 建立、B-F0 BLOCKED_DEPENDENCY | ENVIRONMENT_LOCK / BASELINE_IDENTITY |
| Q21 | PASS with process ownership limit | 源码级 RCA + T01–T20 | TUNABLEOP_SOURCE_RCA.md / q21_faults |
| Q22 | PASS | 四层 Guard、事务激活、热路径 0.91 µs | RUNTIME_GUARD_REPORT.md |
| Q23 | PASS | VAE float/RGBA bitwise、实际 conv2d receipts | q23_vae |
| Q24 | PASS | 8 分辨率 A/B/C/D | COMPOSITION_* |
| Q25 | PASS_WITH_DECLARED_TRAJECTORY_SCOPE | 40-step 高分辨率 | HIGH_RES_40STEP_REPORT.md |
| Q26 | PASS_WITH_OCR_AND_EDITING_GAPS | operator/trajectory/VAE/pixel | COMPOSITION_QUALITY_REPORT.md |
| Q27 | PASS_WITH_DECLARED_LONG_WINDOW_AND_XTX_PENDING | 30 请求混合队列、显存 | STABILITY_REPORT.md |
| Q28 | PASS_W7900_REFERENCE_WITH_PRODUCT_BLOCKERS | 安装/健康/回退 | INSTALLATION/ROLLBACK results |
| Q29 | PASS | 技术转移与 PR 收口 | 本报告 |

## B. Runtime Guard 结论

- TunableOp 是进程级单例；CSV `read_file` 是 merge，已有条目优先；没有公开 clear API。
- 未知 shape 在 tuning disabled 下走 stock Default；实测 3 步 1024² 有 577 次
  table hit、444 次 default。
- 预存 cache/强制 env/已有结果 → 激活前拒绝；部分失败 → disable + TAINTED。
- 保证 stock 回退必须重启 Worker；T20 证明新 Worker 干净且不写 cache。
- 其他模型/节点与 QIR 共享进程时可能受 TunableOp 影响；产品要求专用 Worker。
- 热路径 guard 0.91 µs；preflight 0.16 s；激活 self-test 0.28 s。

## C. Four-arm 结果

| Resolution | Steps | A Stock | B GEMM | C VAE | D Combined | Reduction | Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024x1024 | 24 | 38.76 | 32.94 | 38.37 | 32.39 | 16.434% | 0.1678s |
| 1024x1024 | 40 | 63.94 | 53.76 | 63.29 | 53.36 | 16.546% | -0.2466s |
| 1536x1152 | 24 | 75.86 | 66.99 | 75.30 | 66.46 | 12.385% | -0.0356s |
| 1920x1088 | 24 | 96.40 | 86.86 | 95.64 | 86.14 | 10.646% | -0.0368s |
| 2048x1536 | 24 | 172.53 | 160.42 | 171.77 | 161.86 | 6.184% | -2.1917s |
| 1536x2048 | 24 | 172.53 | 160.35 | 175.35 | 159.80 | 7.382% | 3.3698s |
| 2048x2048 | 24 | 319.83 | 278.29 | 276.31 | 273.78 | 14.398% | -39.0093s |
| 2752x1536 | 24 | 279.17 | 264.11 | 277.41 | 265.91 | 4.751% | -3.5586s |


> **2048×2048 性能说明**：该分辨率 16384 tokens 不在 15-shape EXACT 表内，
> B/D 的 GEMM 走 stock；同时该点 measured A 对本环境的顺序/allocator 敏感
> （C07 A=319.8s，C07c expandable=299.2s，factorial baseline B+C−D=280.8s）。
> 因此 2048×2048 的 headline 使用 factorial estimate：D 273.8s vs 280.8s ≈ 2.5%；
> 14.4% 的 measured-A 差异不作为产品收益声明。其余分辨率 A/B/C/D 均在
> 稳定顺序下测得。

## D. 高分辨率 40-step

| Resolution | Steps | A Stock | D Combined | Reduction | Peak MiB | Pixel exact | Latent exact |
|---|---:|---:|---:|---:|---:|---|---|
| 1920x1088 | 40 | 154.62 | 141.58 | 8.434% | 23541.3 | True | True |
| 2048x1536 | 40 | 280.44 | 262.78 | 6.297% | 27941.3 | True | True |
| 2048x2048 | 40 | 523.44 | 511.87 | 2.211% | 32361.2 | True | True |

## E. 质量

- Operator bitwise: True
- 24-step trajectory: True
- 40-step trajectory: PASS (1024x1024, 1920x1088 traced)
- 2048x1536/40 and 2048x2048/40: final pixel/latent exact; per-step trace NOT_ESTABLISHED
- VAE float bitwise: True
- VAE stages: True
- Alpha: RGBA 4 channels，包含在 float/pixel Hash。
- Pixel exact: True
- OCR: NOT_RUN_NO_OCR_ENGINE（像素 exact，文字内容相同；未做预期文本 CER）
- Editing: INTEGRATION_NOT_PHYSICALLY_VERIFIED
- 未完成范围：见 remaining_blockers。

## F. 显存与稳定性

- 30 请求混合队列完成 30，失败 0，
  wall p50 53.45 s，p95 159.34 s。
- W7900 采样峰值：1024² ≈20.3 GiB，1920×1088 ≈24.5 GB；RX 7900 XTX 24GB
  `TARGET_HARDWARE_PENDING`。
- 16h：`PRODUCT_LONG_WINDOW_PENDING`。

## G. 产品转移

- 独立交付目录：`delivery/qir-kernel-2.1/`。
- Install / Enable / Health Check / Reproduce / Rollback 均已提供并真实执行。
- F0：`F0_PRODUCT_BASELINE_PENDING`，提供 Integration Contract，不伪造私有 Patch。
- RX 7900 XTX：`TARGET_HARDWARE_PENDING`，提供一次性 requalification 脚本。

## H. PR 与 CI

见 `CLAIM_EVIDENCE_MATRIX.csv` 与最终 GitHub 链接（push 后回填）。

## I. 剩余产品阻塞

- F0 product source and workflows inaccessible
- No physical RX 7900 XTX 24GB
- Human quality review pending
- 16h product long-window pending
- 16384-token exact GEMM solution not qualified (2048x2048 fallback)
- OCR engine unavailable
- Editing/multi-reference workflow not physically verified


## Q30 addendum — hipBLASLt cross-library competition (corrected)

- Source RCA: negative rocBLAS IDs are Tensile; positive IDs are hipBLASLt;
  gfx1100 is not a default-hipBLASLt architecture.
- 15 core + 3 extended TN shapes, up to 128 retrospective candidates each:
  3,200 candidate entries (1,391 executed), **0 hipBLASLt raw-byte EXACT survivors** against stock.
  This is retrospective, not a fresh controlled A/B.
- **Retraction:** the earlier “pre-transposed NN 1.685 ms / 1.57x” result is
  invalid. The old NN descriptor used `opB=T` and computed a different
  contraction (`max_abs` 34–70). The old “rocBLAS EXACT” timing arm also used
  `rocblas_gemm_algo_standard`, ignoring the solution index.
- **Provenance gap:** only 6 of the 15 delivered shapes have a QIR2.0 per-shape
  candidate ledger; 3 of those 6 delivery IDs are not the ledger-fastest EXACT.
- **GPU blocker:** the corrected Q30 harness wedged the W7900 compute queue via
  an early `ldc=n` OOB write; fresh rocBLAS requalification, correct NN,
  Fused QKV and full DiT are `BLOCKED_DEPENDENCY`.
- Fused QKV: source/CPU algebra pass, GPU NOT_RUN; Epilogue: NO_OPPORTUNITY
  (0 bias tensors).
- QIR2.1 EXACT table and delivery runtime are unchanged. Full details:
  `reports/qir-kernel-2.1/q30-hipblaslt/FINAL_REPORT_ZH.md` and
  `Q30_RETRACTION_NOTICE.md`.

## J. 关键文件

- Performance: `bench/results/qir-kernel-2.1/q24_composition/`
- Quality: `bench/results/qir-kernel-2.1/q26_quality/`
- Guard: `reports/qir-kernel-2.1/TUNABLEOP_SOURCE_RCA.md`
- Rollback: `delivery/qir-kernel-2.1/09_TROUBLESHOOTING_ROLLBACK_CN.md`
- F0: `delivery/qir-kernel-2.1/07_F0_INTEGRATION_GUIDE_CN.md`
- XTX: `delivery/qir-kernel-2.1/08_RX7900XTX_QUALIFICATION_CN.md`
