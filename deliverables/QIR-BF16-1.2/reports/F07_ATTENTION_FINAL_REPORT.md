# F07 — Attention 最终报告（QIR-BF16-1.2-FINAL）

日期：2026-12-12　实验：E0015（R0 基线）+ E0018（真实权重块级）+ E0020（F13 五进程确认，见其报告）+ 继承 E0007–E0012

## R0 公开基线（本轮新建，历史缺口的补全）

R0-PUBLIC = ComfyUI 0.43.0 (b5a4321) 默认注意力路径的忠实移植（`research/final_campaign/public_attn_port.py`，
sub_quadratic_attention 逐行对应；upcast=False=bf16 softmax=公开行为；product_free_mib=5120 模拟产品内显存；
**监督器安全块尺寸强制逐块 score ≤512MiB** → 官方块尺寸在产品内会物化 ~1.2GiB/块，本移植对公开基线偏保守，
加速比结论只低不高）。本机 SDPA FLASH/EFFICIENT 不可用（aotritin.images 缺失）→ sub_quad 即产品真实默认。

## 核心结果

### 算子级（E0015，H=32，同进程锚定交错）

| 工作点 | R0 公开 | A7 v1 | A7 STRICT | A7 PERF | STRICT vs R0 | PERF vs R0 |
|---|---:|---:|---:|---:|---:|---:|
| BDU1024 4096×4340 | 10.90ms | 6.06 | 4.72 | 4.23 | **2.31×** | 2.58× |
| UPL1920 8160×9001 | 39.58ms | 25.42 | 18.55 | 16.58 | **2.13×** | 2.39× |
| BDAportrait 12288×12537 | 94.58ms | 56.17 | 39.77 | 38.92 | **2.38×** | 2.43× |
| RLG2752 16512×18428 | 187.09ms | 112.25 | 77.18 | 71.49 | **2.42×** | 2.62× |

### 子图级（E0019，含 QKV GEMM+norm+rope+attention+to_out）

RLG：R0 189.7ms → STRICT 95.0ms = **2.00×**；BDU：1.44×。

### 块级（E0018，真实 block-0 权重，见 F12 报告）

STRICT 1.14×（1024²）→ **1.53×**（2752×1536）；PERF 1.11→1.58×。

## 数值科学验证（三层参考）

- REF-MATH（分块 fp32 oracle）：A7 系 rel2 2.34e-3 / sub_quad 2.37e-3 —— 同为合法 bf16 attention 实现舍入级。
- REF-BASE（公开 R0）：**E2**。STRICT vs v1 逐位 100%（E0015 复验）；但 v1/R0 相互 bit ~49%，
  块级传播后 rel2 1.7–2.1e-2（E0018）——A7 任何变体都不是对公开参考的 E0/E1。
- REF-CUSTOMER（F0）：NOT_RUN（AQ02 BLOCKED_BY_ASSET_ACCESS；native_linux_benchmark.sh f0ab 待孟总执行）。
- 布局/尾块/前缀/极端/确定性：继承 AQ06/E0012 全套通过；布局守卫（stride_d==1）已在产品 dispatcher 固化。

## 有限调优终局（F07.3）

stages=4 悬崖 / stages=5 编译拒绝（E0011 静态证据）→ 静态否决规则维持；BM128/BN64/8w/s3 为最终配置；
per-workpoint registry 已在产品包。无 v3+ 追逐。

## 裁决

- T08 A7 STRICT：**QUALIFIED_SPEEDUP**（块级 1.14–1.53×，E2，零额外显存，组合=单件）
- T09 A7 PERF：**QUALIFIED_SPEEDUP**（块级 1.11–1.58×，E2 相对 v1 0.135% 位差）
- T10 Radiance 原生注意力：**NOT_APPLICABLE**（分页 KV ABI，语义不匹配——签名级证据）
- T11 资源感知调优：已并入 T08/T09 交付（registry）；无独立增量
