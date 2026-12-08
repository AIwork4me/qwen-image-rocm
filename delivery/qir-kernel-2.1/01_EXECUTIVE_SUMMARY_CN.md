# 给孟总的执行摘要（QIR-KERNEL-2.1）

## 1. 哪些技术已经可交付？

- EXACT BF16 GEMM（15 个真实 shape，W7900 参考）：**可交付**。
- 单帧 Conv2D VAE：**可交付**（RGBA float bitwise）。
- Runtime Guard / 安装 / 健康检查 / 复现 / 回退：**可交付**。
- Q30 跨库竞争：15 个 TN Shape 的 hipBLASLt 候选 0 个通过 EXACT；NN 更快但非
  bitwise，**不更新**现有 EXACT 表。
- F0 产品集成、RX 7900 XTX、编辑工作流、OCR、16h 长窗：**未完成**（见第 7 节）。
- Q30 BF16 Fused QKV：NOT_RUN_TIMEBOX；Epilogue：NO_OPPORTUNITY（bias=False）。

## 2. 为什么不损失图像质量？

- GEMM 只用 `torch.equal` + 原始字节 Hash 筛过的 rocBLAS solution；
  15 个 shape 和真实激活都 bitwise。
- Conv3D→Conv2D 是 T=1、kernel_t=1、padding_t=0 的数学等价特化；
  VAE 全 float、6 个 decoder stage、RGBA（含 Alpha）全部 bitwise。
- 24/24 与 40/40 DiT 轨迹已按实际运行逐 step Hash；8 个分辨率 A/B/C/D
  最终像素与 latent 全部 exact。
- 未知 shape 回退 stock；Guard 失败回退原路径；不做精度/步数/权重/CFG 修改。

## 3. 实际组合收益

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

> **2048×2048 备注**：16384 tokens 不在 15-shape EXACT 表内，GEMM 走 stock；
> measured A 受本环境顺序/allocator 影响。该点采用 factorial baseline
> B+C−D=280.8s，D=273.8s，约 **2.5%** 收益；14.398% 不作为产品收益声明。


## 4. 显存

- BF16 权重 14 GiB；1024² whole pipeline 约 20.3 GiB，1920×1088 约 24.5 GB。
- W7900 48GB 实测；RX 7900 XTX 24GB **未实机验证**，高分辨率可能需要新的
  数值等价显存策略，不能用 INT8 结果冒充。

## 5. 如何集成

```bash
QIR21_PYTHON=/path/to/comfyui/python scripts/install.sh /path/to/ComfyUI
python scripts/health_check.py --out /tmp/qir21_health.json
QIR21_EXACT_GEMM=on QIR21_VAE_CONV2D=on python main.py --port 8188
```

专用 Worker；启用与安装分离；回退用 `scripts/rollback.sh` 后重启 Worker。

## 6. 产品安全

四层 Guard、Solution Table SHA256/Validator、未知 shape stock fallback、
进程状态隔离、不现场 autotune、失败 TAINTED + 新 Worker 回退。

## 7. 孟总需要提供

- F0 Commit 与 `qwen_f0.py`、私有依赖；
- BF16 24/40 原始 Workflow、T2I Workflow、三参考图 Editing Workflow；
- RX 7900 XTX Linux 环境与原始性能 Baseline；
- 产品质量验收标准与人工评审。

当前明确状态：W7900 参考资格通过；F0/XTX/人工评审/16h 未完成；
`PRODUCT_ADMISSION_NOT_ESTABLISHED`；生产默认未改变。
