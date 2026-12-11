# W06 — IQ8R 在 RDNA3 上的真实计算路径

日期：2026-12-11
结论：**IQ8R 在本机走的是原生 INT8 W8A8 矩阵计算：gfx1100 的 `v_wmma_i32_16x16x16_iu8`（INT8 WMMA，int32 累加）+ 每 256 列一组 f32 scale，最后转 bf16 输出。不是“INT8 存储 + BF16 计算”，也不是 FP8 反量化。**

---

## 1. 源码级路径

`libr3d/r3dh_gemm_i8a8.hip`：

```cpp
__global__ __launch_bounds__(256) void r3dh_gemm_i8a8_tiled_kernel(
    const uint8_t* A, const float* Ascale,      // 激活：int8 + f32 每组 scale
    const uint8_t* W, const uint16_t* Ws,       // 权重：int8 + bf16 scale
    __hip_bfloat16* C, int M, int K, int N, ...)
```

内层：

```cpp
tmp = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, tmp, false);
```

- 16×16×16 INT8 WMMA，wave32（RDNA3 WMMA），int32 累加；
- scale 组 128 或 **IQ8R 的 256**（`sb == 256` 走 `IT_GO(4,2,...,256)`）；
- 结果按组乘 `a_scale * w_scale` 后写 bf16。

## 2. ISA 级证据

从 `libr3d.so` 提取 gfx1100 代码对象（`evidence/W06/isa/libr3d_gfx1100_i8a8_gemm.co`，SHA256 见同目录），`llvm-objdump -d --mcpu=gfx1100`：

| 指令 | 条数 |
|---|---:|
| `v_wmma_i32_16x16x16_iu8` | **1,200** |
| `v_dot*`（bf16/f16 路径，同对象内其它 kernel） | 2,304 |

样本：

```
v_wmma_i32_16x16x16_iu8 v[0:7], v[68:71], v[135:138], v[0:7] neg_lo:[1,1,0]
v_wmma_i32_16x16x16_iu8 v[0:7], v[64:67], v[139:142], v[0:7] neg_lo:[1,1,0]
```

对象内定义的 kernel：`r3dh_gemm_i8a8_tiled_kernel<2|4, 1|2, false|true, 128|256>` 共 8 个实例。

## 3. 运行期证据（1024²/20 步轨迹）

| kernel | 次数 | 角色 |
|---|---:|---|
| `had_quant_wave_i8g_kernel<0>` / `<1>` | 780 / 708 | Hadamard 旋转 + int8 量化（激活侧） |
| `quant_act_i8g_kernel<128>` | 640 | 激活量化（分组 128） |
| `ln_mod_quant_kernel<…>` | 1,323 | LN + mod + 量化融合 |
| `r3dh_gemm_i8a8_tiled_kernel<4,2,false,256>` | **2,560** | IQ8R INT8 W8A8 GEMM |
| `r3dh_gemm_i8a8_kernel<3,16,256>` | 272 | 小 M 的 INT8 GEMM |
| `halo_gemm_bf16_nt_*` | 20 | 非量化（VAE/文本侧）bf16 GEMM |

即：**旋转/量化 → INT8 WMMA → 组 scale → bf16** 四段都在 GPU 上，且每步的 GEMM 次数远大于量化次数（2,832 : 2,128），符合“权重量化一次、激活每步量化”的设计。

## 4. 成本拆分（定性 + 可复核计数）

- 旋转 + 量化：每步约 106 次 kernel（2,128/20），单次覆盖整层激活；
- INT8 GEMM：每步约 142 次（2,832/20），是 denoise 的主要算力；
- 反量化/scale：融合在 GEMM 的 epilogue，不单独成 kernel。

## 5. Microbenchmark 状态（诚实标注）

| 配置 | 状态 | 数据 |
|---|---|---|
| BF16 rocBLAS 4096³ | 已测（R00） | **94.386 TFLOPS** |
| FP16 rocBLAS 4096³ | 已测（R00） | **92.242 TFLOPS** |
| INT8 W8A8（rocBLAS/gemm） | **未单独测** | 本轮只从整图轨迹确认路径；未做独立 TFLOPS |
| FP8 反量化 + BF16 | 未测 | 2.9.0 拒绝 legacy block-FP8 容器 |
| IQ8R 旋转+量化+GEMM 分解成本 | 未单独测 | 仅有 kernel 计数，无逐 kernel GPU 时间 |

结论：**路径判定是 ISA 级确定的（原生 INT8 WMMA）**；各配置的独立 TFLOPS 对比未完成，列入 LIMITATIONS，不用估算值填充。
