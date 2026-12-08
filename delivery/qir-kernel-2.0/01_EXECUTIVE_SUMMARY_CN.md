# QIR-KERNEL-2.0 执行摘要（孟总）

## 一、本次交付成果

**主成果：BF16 精确 GEMM Solution 分派（EXACT）。**

PyTorch/rocBLAS 对 Qwen-Image 2.1 的 BF16 GEMM 形状选到了偏慢的
solution。本轮枚举每个形状的 160 个 rocBLAS solutions，只保留与 stock
**逐位相同**的解，再在其中选最快。结果写入版本绑定的查找表：

- 客户机不搜索、不调优；
- 形状/版本不匹配自动回退原路径；
- 15 个真实形状全部 bitwise 相同；
- 无模型权重、精度、采样、Attention 语义变化。

**研究负结果：Qwen-Image 2.1 K/V 连续化。**
独立 attention 微基准有 30% layout cliff 且输出 bitwise，但在真实 DiT 内
没有建立端到端收益（fresh 2752 A/B：exact 254.672s vs base 270.1s）。
不进入交付默认。

## 二、实际性能收益（W7900 物理实测）

| 分辨率 | 步数 | 基线 DiT | 优化后 DiT | 降幅 | 品质 |
|---|---:|---:|---:|---:|---|
| 1024×1024 | 24 | 37.49 s | 31.44 s | **16.1%** | 像素一致 |
| 1024×1024 | 40 | 62.44 s | 52.39 s | **16.1%** | 像素一致 |
| 1536×1152 | 24 | 73.82 s | 65.01 s | **11.9%** | 像素一致 |
| 1920×1088 | 24 | 94.00 s | 84.46 s | **10.2%** | 像素一致 |
| 1536×2048 | 24 | 169.30 s | 159.41 s | **5.8%** | 像素一致 |
| 2752×1536 | 24 | 276.63 s | 259.79 s | **6.1%** | 像素一致 |

1024²/40 步达到 EXCELLENT（≥15%）；1536/1920 达到 GOOD（≥10%）；
两个高 token 分辨率达到 PASS（≥5%）。

## 三、图像品质

- **像素级无损**：所有已测分辨率/步数的最终解码 RGB 像素逐位一致。
- **轨迹级无损**：1024²/24 步的 24 个 DiT 输出全部 bitwise 一致。
- **文字任务**：海报 prompt OCR 文本完全一致，CER 0.0。
- **尚待验收**：人工盲测（已测点两臂像素相同）、未测任务/编辑语义。

不是用 LPIPS/SSIM 放宽门槛换性能。

## 四、如何集成（最短路径）

```bash
cd <qwen-image-rocm>/delivery/qir-kernel-2.0
QIR20_PYTHON=/path/to/comfyui/venv/bin/python \
  scripts/install.sh /path/to/ComfyUI
```

重启 ComfyUI。默认 `QIR20_EXACT_GEMM=auto`，只在 W7900-class 指纹匹配时
生效；RX 7900 XTX 尚未验收，默认不会启用。

## 五、如何验核

```bash
scripts/health_check.py        # 平台 + CSV + bitwise 自检
scripts/reproduce.sh           # 1024/24 + 1024/40 A/B
scripts/qualify_w7900_linux.sh # 生成门禁 JSON
```

看 `evidence/PERFORMANCE_SCOREBOARD.csv`、
`evidence/QUALITY_PIXEL_MANIFEST.json`、`PRODUCT_GATE_VERDICT.json`。

## 六、如何回滚

```bash
QIR20_EXACT_GEMM=off <原启动命令>     # 临时
scripts/rollback.sh /path/to/ComfyUI  # 永久
```

不改模型、权重、ComfyUI/Runtime 源码。

## 七、尚需孟总确认的事项

1. **真实 F0 基线的 A/B**：本轮基线是可达资产重建的 SDPA 参考，不是
   `qwen_f0.py` 的真实 F0。GEMM 毫秒收益真实，但百分比要在 F0 上重测。
2. **RX 7900 XTX 24GB 真机验收**：当前 `TARGET_HARDWARE_PENDING`。
3. **产品源码**：`qwen_f0.py`、三参考编辑工作流、`q21_target_fa` 当前不可
   访问；编辑集成标记为未物理验证。
4. **是否批准** EXACT GEMM 表进入 Runtime 默认路径。
5. 人工盲测、16h 长稳、40 步高分辨率矩阵仍未完成。
