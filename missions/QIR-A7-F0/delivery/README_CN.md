# QIR-A7-F0 技术交付包 — A7 vs F0 竞争性验证（WSL2 阶段）

> 生成：2026-12-12 · 分支 `mission/qir-bf16-1.2-memory-bounded` · 实验段 E0022–E0035
> 一句话结论：**F0 对照未获得（资产阻塞），A7 vs F0 的正面结论未定**；A7 相对公开
> 基线（ComfyUI sub_quad，非 F0）在本机取得算子级 ~2.0–2.2×、真实 block-0 块级
> ~1.1–1.5× 的可重复加速（CI95 见 CSV），质量门禁全过。产品默认仍为 F0。

## 目录

| 文件 | 内容 |
|---|---|
| EXECUTIVE_SUMMARY_CN.md | 孟总 7 问直答（含"未验证/已验证"区分） |
| PERFORMANCE_COMPARISON.csv | 算子级 + 块级全量数据（含 CI95、漂移、逐位锚） |
| QUALITY_REPORT_CN.md | 数值质量 + 质量资格矩阵 + 未关闭项 |
| SUPPORTED_SHAPES.json | 已研究资格 shape 清单（研究资格 ≠ 产品资格） |
| DISPATCH_POLICY.json | 候选 dispatch 策略（默认 F0，未启用 A7） |
| linux_qualification/ | 孟总 Native Linux 待验清单与一键脚本指引 |
| rollback/ | 回退方案（无需回退：本轮未启用 A7 于任何产品路径） |

## 关键事实（避免误读）

1. 本包所有加速比均为 **vs F0_PROXY_PUBLIC_SUBQUAD（R0）**，R0 是 ComfyUI 公开
   sub_quad 路径，**不是孟总的 F0**。A7 vs F0 结论 = 证据不足（BLOCKED）。
2. R0 的块尺寸带监督器安全上界（≤512MiB score），对 R0 偏慢 → 加速比偏保守。
3. 本机为 WSL2 + gfx1100；结果不得直接宣称为 Native Linux 产品性能。
4. E2E 生图 / 288 张质量矩阵 / 2h 稳定性：本机死亡域禁止，全部 NOT_RUN。
5. A7 STRICT ≡ A7 v1 逐位 100%（4 工作点 × 6 进程复验）；vs F0 逐位 = 未检验。

## 如何在产品机关闭 F0 对照（最重要的一步）

```bash
# 孟总 Native Linux 产品机（已有 ROCm + F0 运行时）
cd qwen-image-rocm/deliverables/QIR-BF16-1.2/release/native_linux
export QIR_F0_HOOK=/path/to/f0_hook.py   # 暴露 f0_attention(q,k,v)->out
./native_linux_benchmark.sh f0ab          # 四工作点 F0 vs A7 三变体对照
```

无 F0 hook 时该脚本显式输出 NOT_F0_SELF_TEST，不会产生虚假 F0 结论。
