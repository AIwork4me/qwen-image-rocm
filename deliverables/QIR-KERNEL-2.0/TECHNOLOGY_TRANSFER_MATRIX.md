# Technology Transfer Matrix — QIR-KERNEL-2.0

日期：2026-12-11/12。分类规则见任务书 §14.1。

| # | 技术 | 源码位置 | gfx1100 适用 | 依赖 WSL | 原生 Linux | 独立数值验证 | 实测收益 | 集成难度 | 分类 |
|---|---|---|---|---|---|---|---|---|---|
| T-1 | W8A8 WMMA GEMM（`v_wmma_i32_16x16x16_iu8`，wave32 fragment 布局标定） | `product_kernels/iq8r/iq8r_w8a8_gemm.hip`（本轮独立交付）；参考实现 `libr3d/r3dh_gemm_i8a8.hip` | ✓ | 否 | ✓ | **是**（65,536 点 0 失配 vs host int32） | 朴素实现即 1.22–2.05× vs 同构 bf16（8 真实 shape） | 低（单 .hip + hipcc） | **T1** |
| T-2 | Hadamard 旋转（FWHT）+ per-group int8 量化 + WMMA 全链 | 同上（fwht_bf16/quant_i8 两段 kernel） | ✓ | 否 | ✓ | 是（链路各段独立时序+量化语义披露） | rotation+quant 仅占链路 3.8–8.0% — 开销不抵消收益 | 低 | **T1** |
| T-3 | AQL/ROCR WSL2 运行时补丁三件套（DXG 引导、无 KFD 容错、信号轮询、VRAM 可写性实测） | `patches/0002-aql-wsl2-rocr-backend.patch` 等 | ✓ | **是（仅 WSL 需要）** | 不需要（原生走 KFD） | 结构审查+确定性（K04） | 使引擎可在 WSL2 运行（从 BLOCKED → 全功能） | 中（需重编引擎） | **T2**（WSL 开发环境专用） |
| T-4 | `attn_dense` head_dim 768/1152 注册 + `attn_prefix_self` 注册补丁 | `patches/0001/0003` | ✓ | 否 | ✓ | 注册核验 PASS；数值 case 部分 | Qwen-Image 2.1 VAE mid-block attention 可跑设备路径 | 低 | **T2**（上游化后 T1） |
| T-5 | torch/ComfyUI 在 WSL2 的 ROCm 部署配方（ROCPROFILER_REGISTER_ENABLED=0 等 6 个坑） | `reports/K02_COMFYUI_SETUP_LOG.md` | ✓ | 是 | 不需要 | 环境冒烟 PASS（GPU matmul） | 使 ComfyUI 对照可建立 | 低（文档） | **T1**（知识型） |
| T-6 | ComfyUI 图缓存 seed 纪律（基准测试方法论） | `work/k20/k02_comfyui_bench.sh` 注释 + X01 core.py | N/A | 否 | ✓ | 复现确认（warm 秒回 → 偏移 seed 后正常） | 防止基准数据失效 | 低 | **T1**（方法论） |
| T-7 | RADIANCE_AQL_TRACE 单请求 census 方法（时钟域对齐） | `work/k20/k03_trace.sh + k03_analyze.py` | ✓ | 否 | ✓ | N/A（测量工具） | 10,590 dispatch/图结构表 | 低 | **T2**（需引擎带 0002 补丁） |
| T-8 | rocBLAS/rocminfo/hipcc WSL2 栈 + aria2c 多连接下载路由 | 环境文档 | ✓ | 是 | 部分 | R00/R02 | — | 低 | T2 |
| T-9 | 逐 kernel GPU 计时（rocprof 家族） | 不可用 | — | — | — | — | — | — | **UNSUPPORTED（WSL2）** |
| T-10 | 新 Kernel 融合/调优（本轮考察的全部候选） | 无（未实施） | — | — | — | — | 归因显示无安全收益窗口 | — | **T4（本轮负面结论，见 K07 报告）** |

**给孟总的优先动作**：T-1/T-2（产品 kernel，独立编译即用）→ T-5/T-6（团队自建基准时立即生效）→ T-4 上游 PR 化。
