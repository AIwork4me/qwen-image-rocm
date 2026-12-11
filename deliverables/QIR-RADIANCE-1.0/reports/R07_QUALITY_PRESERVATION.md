# R07 — 品质保持与科学验证

日期：2026-12-11
状态：**NOT_RUN（Level 1/2/3 全部未执行）**
原因：R03 引擎级 GPU 执行被 WSL2 KFD 阻塞；没有生成图，也没有可对齐的中间张量或最终图像。不能把“模型能解析”当作“品质保持”。

---

## 1. 三层验证状态

| 层级 | 内容 | 状态 | 说明 |
|---|---|---|---|
| Level 1 | 算子级数值一致性（新/修复 kernel vs reference） | **NOT_RUN** | R04 的 `attn_prefix_self` row 只完成注册；libr3d selftest 无该 case，引擎也不能 dispatch |
| Level 2 | 模型中间结果一致性（TE embeddings / initial latent / early/mid/final DiT / VAE input/output） | **NOT_RUN** | 没有引擎级运行，无法导出中间张量 |
| Level 3 | 最终图像品质（24 prompts × 3 seeds） | **NOT_RUN** | 没有生成图，无法计算 PSNR/SSIM/LPIPS/CLIP/OCR |

---

## 2. 计划中的 Level 3 评测集（未执行）

24 个冻结 Prompt，覆盖：

- 中文文字生成
- 英文文字生成
- 商品海报
- 人物
- 多对象复杂构图
- 空间关系
- 写实照片
- 艺术插画
- 电商商品图
- 高分辨率纹理
- 光影
- 渐变与颜色还原

每个 Prompt 3 个固定 Seed → 72 个 Prompt-Seed 配对；1024² 与 2048² 各一套，目标 ≥144 个配对案例。FP8 与 IQ8R 分别出具报告。

---

## 3. 计划中的指标与冻结阈值（未执行）

| 指标 | 用途 | 阈值状态 |
|---|---|---|
| PSNR | 配对图像保真 | 未冻结（需要先有同初始噪声的图） |
| SSIM | 结构一致性 | 未冻结 |
| LPIPS | 感知差异 | 未冻结（需固定网络/权重） |
| CLIP Text-Image Alignment | 文图对齐 | 未冻结 |
| 中英文 OCR Accuracy | 文字生成 | 未冻结 |
| Object Counting | 物体计数 | 未冻结 |
| Spatial Relationship Accuracy | 空间关系 | 未冻结 |
| 图像伪影检查 | 人工/自动 | 未执行 |
| Blind A/B Preference | 人工偏好 | 未执行 |

重要原则：
- 不同引擎采样轨迹不同，**不能仅凭像素差异判定品质下降**；
- 也不能只凭 CLIP Score 判定品质保持；
- PSNR/SSIM/LPIPS 只在初始噪声与生成条件可比时作为主要依据；
- 不用一个宽松统一阈值掩盖不同算子的问题。

---

## 4. 结论状态

| 结论 | 状态 |
|---|---|
| BITWISE_EQUIVALENT | NOT_ESTABLISHED |
| NUMERICALLY_EQUIVALENT_WITHIN_TOLERANCE | NOT_ESTABLISHED |
| QUALITY_NON_INFERIOR_WITHIN_TEST_SCOPE | NOT_ESTABLISHED |
| QUALITY_REGRESSION | NOT_ESTABLISHED（没有基线，不能判定退化） |
| QUALITY_NOT_ESTABLISHED | **是** |

没有生成图，因此：
- 不能宣称“品质无退化”；
- 不能宣称“IQ8R 与 FP8 等价”；
- 不能把 R9700 的 PSNR 32.6 dB 当作 7900 XTX 的结果。

---

## 5. 需要什么才能执行 R07

1. 引擎在原生 Linux 或 WSL HSA 后端可生成图；
2. 冻结 24 prompts / 3 seeds / 2 分辨率；
3. 同一初始 latent 的对照路径（Radiance vs ComfyUI 或 Radiance bf16 vs IQ8R）；
4. 冻结指标实现与版本（LPIPS 网络、CLIP 模型、OCR 引擎）；
5. 先算子级、再中间张量、最后图像；
6. 统计功效与置信区间。

在这些完成前，R07 = NOT_RUN，产品准入不得以品质为理由放行。
