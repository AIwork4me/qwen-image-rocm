# Q26 质量与数值报告

## Operator（15 个真实 shape）

- shapes: 15
- all_bitwise: True
- unknown shape stock bitwise: True
- FP16 unknown shape stock bitwise: True
- 实际 dispatch 命中: 15 个 key
- 证据: `/work/qir21/operator/operator_verify.json`（原始 Hash 与逐 shape 结果）

## 完整 DiT 轨迹

- 24-step 比较: 3 组，all bitwise = True
- 40-step 比较: 2 组，all bitwise = True
- 逐 step input/output Hash: `bench/results/qir-kernel-2.1/q26_trajectory/TRAJECTORY_HASHES.jsonl`

## VAE float / RGBA

| Latent | Stock ms | Conv2D ms | Speedup | Reduction | Float bitwise | Stages | RGBA |
|---|---:|---:|---:|---:|---|---|---|
| [1, 64, 64, 64] | 2737.9 | 2347.5 | 1.166x | 14.26% | True | True | 4 |
| [1, 64, 72, 96] | 4538.8 | 4116.2 | 1.103x | 9.31% | True | True | 4 |
| [1, 64, 128, 128] | 11164.1 | 9695.7 | 1.151x | 13.15% | True | True | 4 |


## VAE pipeline timing (same A/C arms, real workflow)

| Resolution | Steps | Stock VAE s | Conv2D VAE s | Reduction |
|---|---:|---:|---:|---:|
| 1024x1024 | 24 | 0.911 | 0.509 | 44.1% |
| 1024x1024 | 40 | 0.914 | 0.510 | 44.2% |
| 1536x1152 | 24 | 1.412 | 0.872 | 38.2% |
| 1920x1088 | 24 | 1.659 | 1.055 | 36.4% |
| 2048x1536 | 24 | 2.574 | 1.600 | 37.8% |
| 1536x2048 | 24 | 2.472 | 1.571 | 36.5% |
| 2048x2048 | 24 | 3.413 | 2.153 | 36.9% |
| 2752x1536 | 24 | 3.431 | 2.254 | 34.3% |

These are ComfyUI VAEDecode node times from the A (stock) and C (conv2d) arms.
The direct `vae_verify.py` microbench used a different VAE device policy and its
absolute timing is not used; its float/stage/alpha bitwise evidence is valid.

Alpha 通道包含在 `output_shape` 的第 4 通道；VAE 输出为 RGBA，不是虚构的 Alpha。
完整 float tensor、6 个 decoder stage Hash、uint8 和 pixel Hash 均在
`bench/results/qir-kernel-2.1/q23_vae/`。

## 最终图像

- 8 个 Q24 分辨率、2 个 seed 的 A/B/C/D 最终像素全部 exact。
- 真实 prompt（p1 中文场景、p2 英文场景、p3 中文海报）在 1024² 的 A/D 像素 exact。
- PNG 文件 Hash 可能因元数据不同而不同，已与解码像素 Hash 分开记录。
- OCR：本镜像没有 OCR 引擎，`OCR_SCOREBOARD.csv` 标记
  `NOT_RUN_NO_OCR_ENGINE`。像素 exact 意味着候选与 Baseline 的文字图像内容相同，
  但不能替代 OCR 对“预期文字”的评分。
- Mutation tests：True
  （单像素、Alpha、局部 patch、latent 单元素、错误 dtype、错误 seed、缺失 step、
  未授权 tiling 等）。

## 结论

- OPERATOR_BITWISE: PASS
- TRAJECTORY_BITWISE: 24-step PASS；
  40-step PASS
- FLOAT_OUTPUT_BITWISE: PASS
- PIXEL_EXACT: PASS
- OCR: NOT_RUN_NO_OCR_ENGINE
- Editing: INTEGRATION_NOT_PHYSICALLY_VERIFIED
