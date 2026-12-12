# QIR-A7-F0 质量报告（WSL2 阶段）

## 质量资格矩阵（Report F）

| Backend | Operator(数值 vs fp32 参考) | Block(输出 vs R0 锚) | Trajectory | Final Latent | Pixel | LPIPS/SSIM/PSNR | Quality Tier |
|---|---|---|---|---|---|---|---|
| F0 | NOT_RUN（无资产） | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | 无法评定 |
| R0 (公开参考) | PASS：rel_l2 4.41-4.43e-3、NaN=0 | 基准锚 | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | n/a（非候选） |
| A7 STRICT | PASS：rel_l2 2.27-2.31e-3、cos≥0.999997、NaN=0、1-ULP 越界率见 CSV、signed-zero=0 | 记录（vs R0 锚， informational） | NOT_RUN（E2E 阻塞） | NOT_RUN | NOT_RUN | NOT_RUN | Tier B (Research Only) |
| A7 PERF | PASS：rel_l2 2.27-2.31e-3、同上；vs v1 位差 0.34-0.79% | 记录 | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | Tier B (Research Only) |

- 最坏样本报告：无失败样本；四工作点全过门禁（rel_l2 最差 2.31e-3 / 门禁 3e-3）。
- 失败数量：0（算子级）；图像级未测（如实 NOT_RUN）。
- A7 STRICT ≡ A7 v1 逐位 100%：四工作点 × 6 进程（pilot + 5 stat）一致。

## 逐位一致性三层区分（QAF11 要求，明确不可互代）

1. 相对 A7 v1 逐位一致：STRICT=100.0000%（本轮实测 ✓）
2. 相对 F0 逐位一致：**未检验**（F0 资产阻塞）——不得声称
3. 相对数学参考数值正确：STRICT/PERF rel_l2 2.3e-3 级、优于 R0 的 4.4e-3（本轮实测 ✓）

## 质量未关闭项（诚实清单）

- 图像级：LPIPS/SSIM/PSNR/OCR/中文文字/人脸/手部/构图 —— NOT_RUN（E2E 阻塞）
- 感知类人工盲审 —— MANUAL_REVIEW_PENDING（无产物，不伪造）
- F0 自身确定性基线 —— BLOCKED（无 F0）
- Tier S / Tier A 产品资格 —— OPEN（规则性：需 F0 对照 + E2E + Native Linux）

## 结论

本机可测的质量证据全部通过且 A7 数值优于公开基线；但**图像品质层面的"质量可接受"
结论本轮无法作出**，需孟总侧 E2E 矩阵（工具已备）。
