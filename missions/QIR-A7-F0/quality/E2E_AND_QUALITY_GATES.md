# QAF16–QAF23 — E2E 生图与质量门禁裁决记录

## QAF16–QAF19 完整生图矩阵 — 全部 BLOCKED（双阻塞）

| 阻塞源 | 依据 | 解锁条件 |
|---|---|---|
| BLOCKED_BY_HOST_HARDNESS | 本机三连挂实证（2026-12-12 08:35/09:24/11:15，WHEA CPER 固件级记录）：满驻留 bf16 DiT ≥13GB + 采样后 VAE 解码边界 = 死亡域；SAFETY_POLICY v2 明令禁止 | 孟总 Native Linux 产品机 / 更换硬件 |
| BLOCKED_BY_ASSET_ACCESS（F0 对照臂） | QAF03 复核维持：F0 私有仓库 404，无物理资产 | F0 授权或 f0ab 自测 |

未运行项如实标记：24 基础实验单元、288 张质量矩阵、冷/热 E2E、每步 latent 哈希、
PNG 产物 —— **全部 NOT_RUN**。不以估算值填充。

已交付的可执行替代（供孟总侧关闭门禁）：
- `deliverables/QIR-BF16-1.2/release/native_linux/native_linux_benchmark.sh`（N01-N05 流程）
  + `f0ab_compare.py`（F0 注入对照）+ `NATIVE_LINUX_VALIDATION_GUIDE.md`（V1-V7 步骤）。
- 本 Mission 交付的 25/40 步协议参数与质量门禁（ACCEPTANCE_GATES.json Tier A 阈值）
  已预注册，可直接用于产品机验收。

## QAF20 F0 自身确定性基线 — BLOCKED（无 F0）
无法建立。A7 侧自身确定性：5 独立进程（E0023-E0027）逐位锚 STRICT≡v1=1.0000
复验 + 输出 SHA-256 跨进程一致（见 statistics 报告）。

## QAF21 Tier S（vs F0 bitwise）— BLOCKED（无 F0）
规则性结论：F0 资产未获得，Tier S 的"与 F0 逐位一致"无法检验，**不得授予**。
本轮可证：A7 STRICT ≡ A7 v1 逐位 100%（四工作点 × 6 进程复验）。

## QAF22 Tier A 数值与感知质量 — 图像级 BLOCKED；算子级替代已执行
- 图像级 LPIPS/SSIM/PSNR/OCR/人工盲审：NOT_RUN（依赖 E2E）。
- 算子级预注册门禁（v2）实测（E0022 pilot + E0034 复现）：
  A7 STRICT/PERF vs fp32 分块精确参考：rel_l2 2.27-2.31e-3（门禁 ≤3e-3 ✓）、
  cosine ≥0.999997（≥0.9999 ✓）、NaN/Inf=0（✓）、signed-zero=0（✓）、
  1-ULP 越界率（v2 指标，E0034 实测见统计报告）。
- 对照披露：R0 公开基线对同一参考 rel_l2 4.41-4.43e-3（bf16 softmax 路径）——
  A7 数值上**更接近** fp32 精确参考。
- 文字/人脸/手部等感知项：MANUAL_REVIEW_PENDING（无图像产物，不伪造结论）。

## QAF23 质量失败根因分析 — 无失败样本；差异机制已有 ISA 证据
无质量失败需归因。PERF vs STRICT 的位差（0.34-0.79%）机制（E0011 ISA 证据复引）：
- E 因子：省 log2e 预乘（v_mul_f32 237→191），AMD v_exp_f32 本就是 2^x —— 数学等价重排；
- M 因子：主循环免掩码（全块无 where），尾块单独掩码 —— 掩码语义等价；
- 无累加精度改变（fp32 统计 + bf16 P + f32 累加 + 单次收窄，三配置一致）。
属于"正常浮点计算顺序差异"类，非精度降低、非实现错误（vs fp32 参考误差不变佐证）。
