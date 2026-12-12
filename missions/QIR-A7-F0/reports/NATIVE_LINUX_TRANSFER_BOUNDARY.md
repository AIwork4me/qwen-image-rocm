# QAF32 — Native Linux Transfer Boundary（裁决记录）

## 本 Mission 证据的适用边界

**已获得**：WSL2 + RX 7900 XTX + gfx1100 + ROCm 10.2 栈的真实硬件证据
（算子级 + 真实 block-0 块级；监督器全程受控；环境/权重/语料 SHA-256 冻结）。

**不可直接外推**：
1. 不得将 WSL2 结果宣称为 Native Linux 产品性能（DXG 转译层、调度器、驱动路径不同）；
2. 不得将 gfx1100 结果自动推广到其他 GPU 架构（MI300/ gfx1200 等未测）；
3. WSL2 结果可用于**研发方向筛选**（A7 候选排序、资源悬崖规避、数值资格预筛）。

**最高资格**：WSL2-qualified / Linux-transfer candidate（规则性上限，与实测无关）。

## 孟总侧待验证清单（NATIVE_LINUX_VALIDATION_PENDING）

已有工具：`release/native_linux/`（doctor / validate / benchmark f0ab）+
`NATIVE_LINUX_VALIDATION_GUIDE.md`（V1-V7）。本 Mission 追加要求：

| 项 | 内容 | 对应本 Mission OPEN 门禁 |
|---|---|---|
| N-F0 | F0 注入 f0ab 对照（QIR_F0_HOOK）四工作点 | QAF03/11/12/21 的 F0 臂 |
| N-E2E | 25/40 步 × 4 分辨率 × 3 后端 E2E（冷+热口径） | QAF16-QAF19 |
| N-QUAL | 288 张质量矩阵 + LPIPS/SSIM/PSNR/OCR + 人工盲审 | QAF22 |
| N-STAT | 20 连续生图 + 2h stress 稳定性 | QAF30 |
| N-D3 | 真实 Q/K/V 捕获（early/mid/late timestep × block） | QAF07 |
| N-DISP | rocprof/独立 profiler 下的 dispatch 复核（产品机无 rocprof 前科） | QAF05 增强 |

完成 N-F0 + N-E2E + N-QUAL 前，A7 不得默认启用；产品配置维持 F0。
