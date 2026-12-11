# W12 — 上游贡献与研究交付

日期：2026-12-11

## 1. 上游补丁拆分

| 建议 PR | 本轮内容 | 文件 | 独立性 |
|---|---|---|---|
| PR-A 跨平台设备发现 | 无 KFD topology 时用 HIP gcnArchName 判定家族 | `patches/0003`（前半） | 可单独提交；原生 Linux 行为不变 |
| PR-B RDNA3 attention 注册 | `attn_prefix_self`（0001，承自 1.0）+ `attn_dense` 768/1152 两行 | `patches/0001`、`patches/0003`（后半） | 可单独提交；纯注册 |
| PR-C Runtime 抽象 | 无 KFD 的 ROCr 模式（能力降级，不引入新接口层） | `patches/0002` | 需与 D 一起才有意义 |
| PR-D WSL2 兼容后端 | `HSA_ENABLE_DXG_DETECTION` 自举、VRAM 可写性实测、host_kargs、轮询等待 | `patches/0002` | 与 C 同一补丁 |
| PR-E ROCR/HSA AQL 后端 | **不需要**：AQL 后端本就是公开 HSA；本轮只是让它可选地缺少 KFD | — | — |
| PR-F 性能优化 | **未实施**（W07 只有候选清单） | — | — |

每个补丁的 Problem / Root Cause / Minimal Fix / Physical Validation / Numerical Correctness / Regression Coverage / Known Limitations 见 `patches/PATCH_NOTES.md`。

## 2. 仓库与分支

- 仓库：https://github.com/AIwork4me/qwen-image-rocm
- 基线：`mission/qir-radiance-1.0-wsl2-gfx1100` @ `b0d6316`（保留，不改写）
- 本轮分支：`mission/qir-radiance-1.1-wsl2-runtime`（HEAD `03ea9f1`）
- **Draft PR #24**：https://github.com/AIwork4me/qwen-image-rocm/pull/24
- 交付目录：`deliverables/QIR-RADIANCE-1.1/`
- 未合并 main；未改写 1.0 分支历史。

## 3. 交付内容

```
QIR-RADIANCE-1.1/
├── README_CN.md                     交付索引与快速开始
├── EXECUTIVE_SUMMARY_CN.md          一页中文技术摘要
├── FINAL_REPORT_CN.md               完整中文科研报告
├── WSL2_RUNTIME_ARCHITECTURE.md     Runtime 架构与语义
├── REPRODUCTION_GUIDE_CN.md         一键复现
├── RUNTIME_INTEGRATION_GUIDE_CN.md  如何把该后端用于其他模型/机器
├── PERFORMANCE_REPORT.md            性能账本（W08）
├── QUALITY_REPORT.md                品质评测（W10）
├── RELEASE_DECISION.md              发布判定
├── LIMITATIONS.md                   已知限制
├── manifests/                       环境/模型/构建冻结
├── patches/                         3 个补丁 + 说明
├── scripts/                         00–11 一键脚本
├── tests/                           HSA/HIP 探针源码
├── benchmarks/                      评测提示词与工作流
├── reports/                         W00–W12 报告
└── evidence_index/                  证据索引（SHA256）
```

## 4. 证据持久化

- 所有关键产物在 `evidence/` 下按阶段存放，`evidence_index/EVIDENCE_SHA256.txt` 逐文件哈希。
- 图像（1024²/2048²）、dispatch 轨迹、bench 原始账本、ISA 代码对象均已落盘。
- 未重新下载模型；未删除任何 1.0 证据。

## 5. 结论

可复现的代码、补丁、证据与技术报告已交付；上游 PR 的具体拆分建议已给出，**本轮只提交研究分支，不擅自合并 main**。

## 6. 一键脚本验证状态（真实执行）

| 脚本 | 状态 | 证据 |
|---|---|---|
| 00_check_environment.sh | **PASS**（实跑） | 模型 SHA256 与清单一致 |
| 01_probe_runtime_capabilities.sh | **PASS**（实跑） | probe6 1024/4096 线程正确；barrier packet PASS；G01 |
| 02_build_radiance_wsl2.sh | 未重跑（构建已存在） | 构建由同一 cmake 配置完成；脚本语法与路径已核对 |
| 03_validate_gpu_runtime.sh | **PASS**（实跑） | health resident；AQL backend 1 device |
| 04_validate_plugins.sh | **PASS**（实跑） | 6 插件；libr3d 248 kernels / gfx1100 |
| 05_generate_first_image.sh | **PASS**（实跑） | 18.22 s；PNG SHA256 `0ea863b8…` |
| 06_verify_full_gpu_dispatch.sh | **PASS**（实跑） | 8,668 条请求内 dispatch |
| 07_benchmark_radiance.sh | 等价脚本实跑 | 四格矩阵账本 |
| 08_benchmark_comfyui.sh | **PASS**（实跑，输出 NOT_RUN） | evidence/W09/comfyui_status.txt |
| 09_evaluate_quality.sh | 等价脚本实跑 | 4 张 1024² + 确定性 |
| 10_stability_test.sh | 等价脚本实跑 | 8/8 成功 |
| 11_generate_final_report.sh | **PASS**（实跑） | 性能表 + 证据索引 |
