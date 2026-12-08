# 品质准入报告（EXACT 路径）

## 1. 结论

**EXACT（解码像素逐位一致）**，在已执行的 W7900 参考基线上。

这不是“感知上接近”，而是解码后的 RGB 像素完全相同。PNG 文件字节不作为
证据（同一像素的不同编码会产生不同文件 SHA256；已实测）。

## 2. 为什么可以做到 bitwise

本优化不改变任何数学：

- 权重、激活、累加语义不变（BF16 输入，FP32 累加，BF16 输出）；
- 只把 rocBLAS solution 从一个“库默认启发式”换成一个**逐位相同**的
  explicit solution；
- 所有被替换的 solution 都先在真实权重/激活形状上与 stock
  `torch.mm` 做 `torch.equal`，只保留 bitwise survivors；
- 不在客户机 tune，未知形状回退 stock。

## 3. 已执行的证据

| 配置 | 步数 | 解码像素 | 说明 |
|---|---:|---|---|
| 1024×1024 | 24 | 完全相同 | 4 个独立 baseline 进程 + exact |
| 1024×1024 | 40 | 完全相同 | exact CSV 最终版本 |
| 1536×1152 | 24 | 完全相同 | |
| 1920×1088 | 24 | 完全相同 | |
| 1536×2048（12288 tokens） | 24 | 完全相同 | |
| 2752×1536 | 24 | 完全相同 | 精确 GEMM（最优准入） |
| 1024×1024 seed 1337 | 24 | 完全相同 | 第二 seed |
| 1024×1024 海报 p3 | 24 | 完全相同 | OCR CER 0.0 |

原始像素 SHA 与 PNG 文件 SHA 的区别、每个 A/B 对的
`base_pixel_sha256 == exact_pixel_sha256`，见
`evidence/QUALITY_PIXEL_MANIFEST.json`。

## 4. 轨迹与算子

- 15 个真实 GEMM 形状：随机激活 + 真实权重，stock vs exact 全部
  `torch.equal`（`tests/test_gemm_numerics.py`）。
- 真实激活捕获：1024² cached step 的 Linear 输入（`evidence/` 记录），
  离线 replay 再验 bitwise。
- DiT 全轨迹：1024²/24 步每个 DiT forward 输出逐位比较
  （`evidence/DIT_TRAJECTORY_BITWISE.json`）。

## 5. 尚未完成 / 不能声称

- 人工盲测：`HUMAN_REVIEW_PENDING`。已生成盲测包；已测量的所有对都是
  逐位一致，因此这些点上人工不可分辨。
- 编辑语义：未获得产品原生编辑路径；`INTEGRATION_NOT_PHYSICALLY_VERIFIED`。
- 文字 OCR：像素一致时自动继承；没有对非一致候选做 OCR 统计。
- 40 步仅完成 1024²；高分辨率 40 步与 2048×1536 独立点未执行。
- 目标 RX 7900 XTX 未物理验证。

## 6. 品质门禁判决

- EXACT 路径：**PASS**（已测量点）。
- NUMERICALLY_SAFE：本轮不需要，未启用。
- 默认生产启用：等待孟总对产品 F0 基线复验与目标硬件准入。
