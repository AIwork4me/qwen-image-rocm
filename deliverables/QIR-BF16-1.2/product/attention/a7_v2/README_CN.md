# A7 v2 Attention — 产品候选包（QIR-BF16-1.2-M2）

自研 Triton Flash Attention（gfx1100 / ROCm 10.2 / BF16），QIR-BF16-1.2 科研成果的
渐进式商品化封装。**默认不启用**；Native Linux 正式准入完成前不得生产开启。

## 它是什么

- 分块在线 softmax 的精确 BF16 attention：fp32 统计（在线 max/sum）、bf16 概率 P、
  f32 累加 PV、输出单次收窄——与产品 F0 同级数值语义（bf16 P 舍入位置）；
- 三项已消融优化（E0009 八格因子实验，逐位锚定 100% 忠实）：
  - **P 软件流水** num_stages=3（主导，−32%）
  - **M 全块免边界掩码**（仅尾块掩码）
  - **E exp2 scale folding**（log2e 折入 qk scale）
- 两个变体（F01.1 起以 `a7_config.json` 为唯一配置源）：
  - `a7_v2_perf`：E+M+P 全开（T7）—— 最快（RLG2752 72.7ms）
  - `a7_v2_strict`：**仅 P 流水**（T4，不含 exp2、不含免掩码）—— 与 v1 内核**逐位一致**
    （E0012 实测 T4==v1 100%）。注意参照系：STRICT 是相对本项目 v1 内核逐位一致；
    v1 相对公开参考（SDPA/分块 oracle）本身是 E2，因此 STRICT 相对产品参考同为 E2。
    （M2 曾将 STRICT 误标为 T6 —— T6 含 M 因子，实测 0.0183% 位差异，已于 F01 修正。）

## 性能（WSL2 同机同栈，3 独立进程配对统计，E0010）

| 工作点 | v1 基线 | v2 perf | 配对加速比 | 95% CI |
|---|---:|---:|---:|---|
| 1024×1024 | 6.29ms | 5.15ms | 1.253× | [1.225, 1.280] |
| 1920×1088 | 28.15ms | 17.73ms | 1.643× | [1.597, 1.689] |
| 1536×2048 | 54.38ms | 38.82ms | 1.359× | [1.333, 1.385] |
| 2752×1536 | 121.02ms | 72.74ms | **1.668×** | [1.656, 1.680] |

vs 孟总 F0 的同机 A/B **尚未执行**（F0 源码私有不可得，AQ02 BLOCKED）；历史 F0 数据
仅跨平台参考。正式 A/B 属 Native Linux N02 验收。

## 快速使用

```python
import os
os.environ["QIR_A7V2_ENABLED"] = "1"          # 默认关；显式开启
from dispatcher import dispatch_a7_v2

out, info = dispatch_a7_v2(q, k, v,            # [1, 32, L, 128] bf16 cuda
                           variant="a7_v2_perf",
                           fallback=my_original_attention)  # 未命中/未启用时回退
print(info["used"], info["config"])            # 实际命中与原因留痕
```

## 文件

| 文件 | 用途 |
|---|---|
| `a7_config.json` | **唯一配置源**（变体/cell 映射、tile 默认、禁用配置、模式策略） |
| `triton_fa_factorial.py` | 内核（三因子 constexpr 化，v1/v2 的严格超集） |
| `dispatcher.py` | Qualified Shape Dispatcher（三模式 Guard 链 + 回退 + 留痕） |
| `tuning_registry.json` | 已验证 Shape→配置注册表（4 真实工作点） |
| `qualification_manifest.json` | 准入清单（状态随实验更新） |
| `validate.py` / `test_tail.py` / `test_numerics.py` | 验证套件 |
| `benchmark.py` | 性能复测（HIP Event 协议） |
| `integration_example.py` | 集成示例 |

## 边界（必须知道）

1. 仅支持**非因果、无语义 mask** 的目标图 attention（B=1, D=128, bf16, gfx1100）；
2. 不支持全掩码行 / KV=0 / causal —— dispatcher 一律回退或显式拒绝；
3. 未注册 Shape 回退原产品路径，不自动尝试未验证配置；
4. stages=4 已知性能悬崖（3.9× 劣化）——注册表永不选择；
5. WSL2 调优数据不自动适用于 Native Linux —— 需 `native_linux_benchmark.sh` 重测。

## 状态（F01 修订，2026-12-12）

```
WSL2 科研准入        = COMPLETE (AQ01-AQ08)
数值等级             = E2 (vs fp32 oracle 数学验证；STRICT=相对自研 v1 逐位一致；E0/E1 需 F0 行为参考，源码不可得)
同机 F0 A/B          = BLOCKED_BY_ASSET_ACCESS
Native Linux 准入    = NOT_RUN (工具已交付: release/native_linux/)
完整图像品质         = NOT_RUN
生产默认启用         = FALSE（PRODUCTION 模式另需 qualification_records/ 四类记录）
组件准入状态         = RESEARCH_PASS / READY_FOR_CUSTOMER_NATIVE_VALIDATION
                       （PRODUCTION_QUALIFIED 与 CUSTOMER_IMAGE_QUALITY_PASS 未授予）
```
