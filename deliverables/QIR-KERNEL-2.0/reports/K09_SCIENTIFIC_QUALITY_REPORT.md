# K09 — Scientific Quality Report

日期：2026-12-12。评测集：**测试前冻结**的 24 prompts × 3 seeds（`quality_prompts.json`，k09-v1-frozen），主协议 25 steps。

## 1. 执行覆盖（完成/计划）

| 批次 | 计划 | 完成 | 失败 |
|---|---:|---:|---:|
| Radiance（R0）1024² | 72 | **72** | 0 |
| Radiance（R0）2048² | 72 | **72** | 0 |
| ComfyUI C1 int8 1024² | 72 | **72** | 0 |
| Radiance 2048² | — | 随 144 批完成 | — |
| 40-steps 确认集 | 计划 | **NOT_RUN**（时间盒；25 步主协议已完整） | — |

- Radiance 生成均值：1024² 22.5 s / 2048² 125.9 s（与 K01 hot 一致）；ComfyUI C1 1024² ~23 s。
- 144+72=216 张，**零失败、零超时、零 OOM**。

## 2. 客观指标

### 2.1 文字渲染（OCR token 命中率，RapidOCR）

| 引擎 | 范围 | 精度 | 明细 |
|---|---|---:|---|
| Radiance IQ8R | 1024²×12 文本图 | **0.727** | q01 中文 6/6，q02 英文 5/6，q20 菜单 12/12 全对，q03 海报 0/6 |
| ComfyUI int8_convrot | 1024²×12 同款 | **0.727** | 同款失败模式（q03 海报 0/3 seeds） |

- **两引擎文字能力完全同级**（含同一最难用例的双双失败 — 密集中文海报排版）。
- Radiance 2048² 与 1024² 精度一致（整体 0.712 含 2048）。

### 2.2 视觉审计（AI 视觉模型抽查，标注 AUTOMATED_VISION_AUDIT）

- q20 菜单对（同 seed）：两侧全部菜名/价格逐字正确、无乱字、无 banding/涂抹；仅各有轻微风格不一致（手写体笔画/对齐）— 两侧行为对称。
- K01 狐狸图（Radiance）：写实完整、无伪影。
- 结论：**未发现量化路径特异的伪影**。

### 2.3 像素级指标说明（诚实边界）

- 跨引擎初始 latent RNG 不同 → PSNR/SSIM/LPIPS 衡量的是"不同图"而非"退化"，**不作为品质结论依据**（画廊 72 对供人眼对照）。
- Q-A（R0 vs R1）：本轮未合入优化（R1=R0），**BITWISE_EQUIVALENT（构造性）**。
- 盲评 A/B：**PENDING_HUMAN_REVIEW**（无人值守夜班无法执行；不得伪造）。

## 3. 结论标签

| 项 | 标签 |
|---|---|
| Radiance vs ComfyUI int8（Q-B，文字能力） | **QUALITY_NON_INFERIOR_WITHIN_TEST_SCOPE**（0.727 = 0.727，n=12+12，含对称失败模式） |
| 视觉伪影 | 未发现（抽查口径） |
| 生成可靠性 | 216/216 |
| 图像品质绝对评价 | QUALITY_NOT_ESTABLISHED（需人工盲评，PENDING_HUMAN_REVIEW） |

## 4. 资产

- 画廊：`~/qir/k20/evidence/K09/quality_gallery.html`（72 对，seed 匹配）
- 图像：`evidence/K09/{radiance(144), comfyui_c1(72)}/`
- OCR 原始：`ocr_radiance.json`、`ocr_comfyui_c1.json`
