# QIR-KERNEL-2.0 交付说明（孟总专用）

**Linux / AMD gfx1100 / Qwen-Image 2.1 BF16 / 品质优先**
**W7900-class 48GiB 物理验证；RX 7900 XTX 24GB 待验收**

---

## 1. 本次实现了哪些优化？

1. **精确 rocBLAS Solution 分派（主优化，EXACT）**
   - 对 15 个真实 BF16 GEMM 形状枚举 160 个 rocBLAS solutions；
   - 只保留与 PyTorch stock 输出**逐位相同**的 survivors；
   - 在 survivors 中选最快，写入 PyTorch TunableOp CSV；
   - 客户机只查表，**不 autotune**；未知形状回退 stock。
2. **Qwen-Image 2.1 K/V 连续化（研究负结果，不启用）**
   - 独立 attention 微基准在 16512 token 有 30% layout cliff，输出 bitwise；
   - 但真实 DiT 内未建立端到端收益（fresh 2752 A/B：exact 254.672s vs
     base 270.1s，布局增量在噪声内）；
   - 裁决 `NO_ESTABLISHED_GAIN_IN_MODEL`，不进入交付默认。

未实现/未启用的：F0 autotune（依赖缺失）、原生编辑 F0（源码不可读）、
MLP 融合（ROI <1%）、KV cache 重写（已有精确 cache）、HIP Graph/compile
（上限不足）。

## 2. 每项优化实际节省多少时间？

参考基线：`QIR20-REF-BF16-SDPA-W7900`（见第 4 节说明）。

| 分辨率 | 步数 | 基线 DiT | 优化后 DiT | 降幅 | E2E 降幅 | 品质 |
|---|---:|---:|---:|---:|---:|---|
| 1024×1024 | 24 | 37.488 s | 31.443 s | **16.13%** | 15.63% | 像素完全一致 |
| 1024×1024 | 40 | 62.437 s | 52.390 s | **16.09%** | 15.76% | 像素完全一致 |
| 1536×1152 | 24 | 73.818 s | 65.011 s | **11.93%** | 11.63% | 像素完全一致 |
| 1920×1088 | 24 | 93.999 s | 84.458 s | **10.15%** | 9.93% | 像素完全一致 |
| 1536×2048 | 24 | 169.301 s | 159.411 s | **5.84%** | 5.82% | 像素完全一致 |
| 2752×1536 | 24 | 276.626 s | 259.793 s | **6.09%** | 5.93% | 像素完全一致 |

2752×1536 为精确 GEMM 的 6.09%（fresh repeat 5.71%）；K/V 布局未建立
端到端收益，不启用。

其他实测：

- 冷启动首图 1024²/24：45.16→39.44 s（−12.7%，含模型加载）。
- VAE 不变；显存峰值不变；无首次编译成本（只读 CSV）。
- 文字海报 prompt：DiT −16.36%，OCR 文本与基线完全相同，CER 0.0。

## 3. 图像品质是否保持？

**是。EXACT（解码像素逐位一致），在已执行的全部 6 个分辨率组合上。**

- 1024²/24：4 个独立基线进程 + 优化臂，解码像素 SHA256 完全相同；
- 1024²/40、1536×1152、1920×1088、1536×2048、2752×1536：全部像素一致；
- 1024²/24 的 24 个 DiT forward 输出、输入 x：全部 bitwise 相同；
- 15 个 GEMM 形状：bitwise 相同；
- 不是 PSNR/SSIM “接近”，是完全相同。PNG 文件 SHA 不同只是元数据，已证明。

人工盲测：`HUMAN_REVIEW_PENDING`（已测量的点两臂像素相同，人工不可分辨）。

## 4. 哪些优化已通过目标产品硬件验收？

- **W7900-class 48GiB：物理验证通过**（参考 SDPA 基线，EXACT）。
- **RX 7900 XTX 24GB：`TARGET_HARDWARE_PENDING`**。没有真机，没有 PASS，
  W7900 结果不复制。

## 5. 支持哪些 GPU / 软件版本？

- GPU：gfx1100，48GiB W7900-class（VBIOS 113-D7070910-100）。
- ROCm 7.2.4 / HIP 7.2.53211 / rocBLAS 5.2.0.dabb6df2b9。
- PyTorch 2.10.0+rocm7.2.4.git3d3aa833。
- ComfyUI 0.43.0 `b5a4321`，comfy_kitchen 0.2.40。
- 模型 SHA256 见 `06_HARDWARE_SUPPORT_MATRIX.md`。

任何版本变化 → CSV validator 拒绝 → 自动回退原路径。

## 6. 如何安装？

```bash
cd <qwen-image-rocm>/delivery/qir-kernel-2.0
QIR20_PYTHON=/path/to/comfyui/venv/bin/python \
  scripts/install.sh /path/to/ComfyUI
```

幂等；只建立自定义节点链接，不改 ComfyUI/Runtime 源码。

## 7. 如何集成？

- ComfyUI：安装后重启即可；`QIR20_EXACT_GEMM=auto`（默认）。
- 其他 Runtime：在第一次采样前调用
  `src.gemm_dispatch.enable_exact_gemm()`；详见 `03_PRODUCTION_INTEGRATION_CN.md`。

## 8. 如何确认实际命中？

- 日志：`[qir20] exact_gemm enabled=True ... entries=15`
- 节点：`QIR-2.0 Exact GEMM Status`
- `QIR20_GEMM_LOG=1` 统计实际 Linear 形状
- `scripts/health_check.py` 做 4096³ bitwise 自检
- `benchmarks/hip_event_profiler.py gemm --arm exact` 逐形状 `bitwise_vs_stock=true`

## 9. 如何独立复验？

```bash
scripts/reproduce.sh          # 1024/24 + 1024/40 A/B + 像素比较
scripts/qualify_w7900_linux.sh
```

结果写 `evidence/PERFORMANCE_SCOREBOARD.csv`、`QUALITY_PIXEL_MANIFEST.json`
和门禁 JSON。所有原始证据绑定 SHA256。

## 10. 如何回滚？

```bash
# 临时
QIR20_EXACT_GEMM=off <原启动命令>
# 永久
scripts/rollback.sh /path/to/ComfyUI
```

不改变模型、权重、ComfyUI 源码；回滚后像素不变（因为优化本身 bitwise）。

## 11. 哪些优化尚不能启用？

- F0 autotune / F0 编辑：依赖和产品源码缺失（`BLOCKED_DEPENDENCY` /
  `INTEGRATION_NOT_PHYSICALLY_VERIFIED`）。
- RX 7900 XTX 默认配置：`TARGET_HARDWARE_PENDING`。
- 16h 长稳、人工盲测、扩展质量集：未完成。
- 40 步高分辨率、2048×1536 独立点：未执行，不从 24 步外推。

## 12. 关键诚实声明

本轮测量基线不是孟总真实 F0 产品，而是可访问资产重建的
`QIR20-REF-BF16-SDPA-W7900`。GEMM 的绝对毫秒收益与 attention 后端无关，
但百分比必须在真实 F0 上重测。详见 `07_KNOWN_LIMITATIONS.md` 和
`PRODUCT_OWNER_REQUIRED_INPUTS.md`。
