# LICENSE_REVIEW — QIR-BF16-1.2-FINAL

## 本交付

- `product/attention/a7_v2/`：**MIT**（LICENSE + NOTICE 在包内）。内核为本项目自研 Triton 实现
  （triton_fa_factorial.py 及其因子化开关），无上游代码拷贝。
- 科研脚本/报告（research/ reports/ evidence_index/）：项目仓库许可（同上游 repo 惯例）。

## 第三方成分与致谢

| 成分 | 许可 | 使用方式 |
|---|---|---|
| ComfyUI 0.43.0 (b5a4321) | GPL-3.0（ComfyUI） | **仅作公开参考实现读取/移植基准**：public_attn_port.py 为 sub_quadratic_attention 的算法移植（原 MIT，AminRezaei0x443/memory-efficient-attention，经 Alex Birch 优化）；块数学复刻仅用于基准测量，不拷贝其代码进产品包 |
| memory-efficient-attention（sub_quad 原始） | MIT | 同上（R0 移植，基准专用，含出处头注） |
| Radiance 2.9.0（StillDeadcode） | 以上游为准（见其仓库） | 仅静态盘点 + code object 加载执行研究（E0016）；未拷贝源码进交付；harness 为自研 |
| PyTorch/Triton/ROCm（TheRock 构建） | 各自开源许可 | 运行时依赖，未修改 |
| TunableOp DB | 本项目产出（测量数据） | CSV |

## 集成注意

- A7 包独立分发（MIT）不传染 GPL；若孟总产品直接链接 ComfyUI 代码，其既有义务不变。
- `rad_gemm_harness.cpp`（研究工具，自研）：仅科研用，不入产品。

## 结论

LICENSE_GATE = **PASS**（自研内核 MIT 独立交付；公开实现仅作参考基准并注明出处；无许可冲突路径）。
