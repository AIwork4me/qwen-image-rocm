# product_kernels/iq8r — 独立 RDNA3 W8A8 kernel（孟总可直接编译验证）

## 文件

| 文件 | 用途 |
|---|---|
| `iq8r_w8a8_gemm.hip` | 主交付：FWHT 旋转 + per-group int8 量化 + WMMA W8A8 GEMM + bf16 WMMA 对照，自带正确性校验与 20 次迭代计时 |
| `layout_probe.hip` | fragment 布局标定器（随机非对称输入，4 变体唯一命中）— 换 GPU 代次时先跑它 |
| `kloop_probe.hip` | K 循环 + 满网格最小复现（排错用） |
| `k06_bench_output.txt` | 本轮 8 个真实 shape 的原始输出 |

## 编译与运行

```bash
hipcc --offload-arch=gfx1100 -O3 -o iq8r_bench iq8r_w8a8_gemm.hip
HSA_ENABLE_DXG_DETECTION=1 ./iq8r_bench [M] [N] [K]     # K 需 2 的幂（FWHT）
```

期望输出（gfx1100 / ROCm 7.2.4 / WSL2）：
- `W8A8 correctness: 0 mismatches of 65536, max_abs=0.0 PASS`
- 4352×24576×4096（FFN↑）: w8a8 23.3 TOPS vs bf16 11.3 TFLOPS（2.05×）

## 关键实现事实（勿凭厂商文档"修正"）

1. wave32 是 gfx1100 默认（`__builtin_amdgcn_wavefrontsize()`=32 实测）。
2. 内联 intrinsic：`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, acc, false)`（signed×signed，不 clamp）。
3. fragment：A/B 每 lane 取行/列 `lane&15` 的 16 字节（4×i32）；**D[row=2e+(lane>>4)][col=lane&15]**（易错点：行列不对称）。
4. IQ8R 生产语义（rad-info --recipe）：group=256、scale=u8+bf16、fwht128、sym clamp — 与本 kernel 的 G=128 时序结论兼容（scale 折叠是 epilogue 加法）。
5. 该朴素实现有效带宽仅 5–15 GB/s（Latency-bound）；生产级性能需要 LDS 分级 + k-group 预取链（见 libr3d/r3dh_gemm_i8a8_tiled：整图有效 72–76 TOPS）。

## 原生 Linux 复验

同一命令（无需 `HSA_ENABLE_DXG_DETECTION`，原生 KFD 栈自动探测）。数值校验是纯 GPU→host int32 对照，与环境无关。
