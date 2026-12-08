# 人工评审包（A | D）

每张图左侧为 A（Stock），右侧为 D（Combined：EXACT GEMM + Conv2D VAE）。
A/D 的 2048-bit RGBA 像素 Hash 已在 Q24/Q26 evidence 中验证为一致；本目录用于
人工检查人像、文字、细节和透明通道的主观质量。评审状态：
`HUMAN_REVIEW_PENDING`，不得以本目录替代产品人工评审。

文件命名：`Cxx-<resolution>-s<steps>_A_D.jpg`。图像经过等比缩放/JPEG 编码用于
评审，不是位级证据；位级证据见 `evidence/COMPOSITION_NUMERICAL_SCOREBOARD.csv`。
