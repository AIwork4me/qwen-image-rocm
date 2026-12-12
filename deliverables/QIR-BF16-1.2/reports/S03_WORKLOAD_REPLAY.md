# S03 — Real Workload Replay Harness（QIR-BF16-1.2）

**日期**: 2026-12-12　**状态**: 交付（V2 Registry + bench_common + capture 工具）

## S03.1 三级科研数据

| 级 | 定义 | 本任务实现 |
|---|---|---|
| D1 | Synthetic Tensor | 冒烟/边界/异常值（E0001/E0002 已用） |
| D2 | Real Shape/Layout Tensor | **V2 Registry + bench_common.make_bf16_d2**（本阶段主力） |
| D3 | Captured Real Product Tensor | `research/tensor_capture/tensor_capture.py`（孟总 Native Linux 侧执行；本机 WSL2 不采） |

## S03.2 模型结构核查（继承 B01.1 + S02 源码交叉确认）

32 Blocks / 32 Heads / head_dim 128 / hidden 4096 / FFN 24576 / packed QKV{T,3·qd} / ZeroCenterRMSNorm(1+w) / tanh 门控残差 / SwiGLU / 共享 modulation。Radiance 源码（qwenimage21.cpp）与 ComfyUI census（1.1）双源一致。**未沿用旧 36 层/GQA 假设**（无此类假设残留）。

## S03.3 V2 Shape Registry（research/workload_replay/REAL_SHAPE_REGISTRY_V2.json）

- 全部 7 个产品画幅 img_tokens（=H/16×W/16，经 E1 M=8160、RLG Q=16512/KV=18428、BDA 12288/12537 历史数据交叉验证）
- 11 个 GEMM 角色 × M 规则（img/txt/mod/prefix）
- 5 个 Attention 工作点（BDU1024×2 / UPL1920 / BDAportrait / RLG2752）
- 3 个子图模板（attention / ffn / single block）
- 数据等级显式标注 D2；KV 长非 census 画幅标注来源=历史工作点逐字转录

## S03.4 Tensor Capture 工具（供孟总 Native Linux）

- 只读 forward hook（不替换 forward、不改梯度/计算路径）
- 单点显式捕获（Latent/VAE IO）+ 模块附着（Linear/Attention/FFN/Block）
- max_capture_gib 硬预算超限即拒；CPU 目的地；SHA256+shape/stride/offset 元数据 manifest
- **本机不运行**（红线：不加载完整模型）；集成示例写入 Native Linux 指南（S12 时）

## S03.5 Replay 加载机制

bench_common：CPU 生成 → bf16 → 一次性上卡；角色间显式 free + empty_cache；仅物化当前角色 Tensor；参考 fp32 按 numeric 模式按需生成后即释放。

## 裁决

```
REAL_SHAPE_REPLAY_GATE = PASS（D2 级）
REAL_TENSOR_REPLAY_GATE = NOT_RUN（待孟总 D3 采集，工具已交付）
```
