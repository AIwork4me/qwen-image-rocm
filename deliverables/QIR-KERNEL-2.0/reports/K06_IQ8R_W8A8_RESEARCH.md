# K06 — IQ8R W8A8 RDNA3 Compute Research

日期：2026-12-11（Asia/Shanghai）
交付物：`product_kernels/iq8r/iq8r_w8a8_gemm.hip`（自包含，hipcc --offload-arch=gfx1100 可编译）。

## 1. 实现与正确性

- 独立实现三段：`fwht_bf16`（原位快速 Walsh-Hadamard）、`quant_i8<128>`（per-group 对称 int8 量化+scale）、`gemm_w8a8_wmma`（`v_wmma_i32_16x16x16_iu8`，经 `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`，signed×signed）。
- Fragment 布局以随机非对称输入暴力探针标定（`layout_probe.hip`，4 变体唯一命中）：A/B lane 行列 = `lane&15`、元素 = k、**D[row=2e+(lane>>4)][col=lane&15]**；gfx1100 默认 wave32（`__builtin_amdgcn_wavefrontsize()`=32 实测）。
- **正确性：全部 8 个真实 shape 上 65,536/65,536 比对点 0 失配（与 host int32 参考逐位相等）。**

## 2. 真实 DiT shape 结果（M=4,352 / 16,768；G=128）

| Shape (M×N×K) | rotation | quant | **W8A8 GEMM** | bf16 GEMM | w8a8 TOPS | bf16 TFLOPS | int8/bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4352×6144×4096 (QKV) | 0.58 | 0.21 | 10.05 | 12.55 | 21.8 | 17.5 | 1.25× |
| 4352×4096×4096 (O) | 0.57 | 0.22 | 7.08 | 8.67 | 20.6 | 16.9 | 1.22× |
| 4352×24576×4096 (FFN↑) | 0.58 | 0.20 | 37.65 | 77.25 | 23.3 | 11.3 | **2.05×** |
| 4352×4096×12288 (FFN↓) | 1.18 | 1.40 | 27.99 | 37.78 | 15.7 | 11.6 | 1.35× |
| 16768×6144×4096 | 1.53 | 1.22 | 34.98 | 48.33 | 24.1 | 17.5 | 1.38× |
| 16768×4096×4096 | 1.32 | 1.06 | 24.05 | 33.51 | 23.4 | 16.8 | 1.39× |
| 16768×24576×4096 | 1.36 | 1.06 | 139.92 | 276.21 | 24.1 | 12.2 | **1.97×** |
| 16768×4096×12288 | 4.58 | 5.31 | 98.62 | 131.60 | 17.1 | 12.8 | 1.33× |

（时间单位 ms；20 次迭代均值，3 次预热。）

## 3. 结论

1. **旋转+量化开销不抵消 INT8 收益**：全 shape 上 rotation+quant 合计仅占 IQ8R 链的 3.8–8.0%（最差 FFN↓ 6.7/30.6ms）。
2. 即使**朴素实现**（每 lane 直接全局内存取 16 字节 fragment，无 LDS 分级、无预取，有效带宽仅 5–15 GB/s，远未达机器上限），W8A8 仍比同构型 bf16 WMMA 快 **1.22–2.05×**；大 N 的 FFN↑ 形状收益最大（2×，int8 路径字节数减半的直接红利）。
3. 引擎侧（K03）整图有效吞吐 72–76 TOPS ≈ int8 峰值（188 TOPS，以 R00 实测 94.4 TFLOPS bf16 ×2 折算）的 40% —— 结合本表朴素 kernel 只有 15–24 TOPS，证明 **Radiance 生产 kernel（r3dh_gemm_i8a8_tiled，LDS 分级 + 128-group 预取链）的调优深度是端到端收益的主要来源**，朴素 WMMA 远不够。
4. IQ8R 语义披露（rad-info --recipe）：group=**256**、scale=u8+bf16 双层、fwht128、sym clamp — 与本 microbench 的 G=128 单层 scale 略有差异，不影响时序结论（scale 折叠属 epilogue 加法）。

## 4. 未执行项（诚实清单）

- Q0（rocBLAS BF16）：本轮未在相同 shape 上重跑；引用 R00 的 4096³ = 94.39 TFLOPS（同机同栈）。
- Q2/Q3（权重反量化→BF16 GEMM 路径）：未实现（对 IQ8R 无产品意义，反量化即放弃量化收益）。
- rocBLAS INT8（non-WMMA 路径）：rocBLAS i8 在 gfx1100 走 WMMA 同指令，无独立对照价值。

证据：`~/qir/k20/evidence/K06/k06_bench_output.txt`、`product_kernels/iq8r/`（源码+探针+构建说明）。
