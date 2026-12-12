# RADIANCE_KERNEL_ABI_REPORT — F05（QIR-BF16-1.2-FINAL）

日期：2026-12-12　基础：CODE_OBJECT_INVENTORY.md（139 个 gfx1100 ELF、逐 kernel kernarg/资源描述符）
+ Radiance 2.9.0 源码宿主封装（libr3d/r3d_vocab_bf16_wmma.hip）+ E0016 直接执行验证

## 1. vocab_bf16_wmma_kernel（libr3d.so.8，r3d_vocab_bf16_wmma.hip）

- **ABI（源码级确认）**：`(const u16* a, const u16* w, u16* y, int M, int N, int K, int a_ld, int w_ld, int y_ld)`；
  kernarg 48B（3 指针 + 6 int，无隐参）；符号 `_ZN12_GLOBAL__N_122vocab_bf16_wmma_kernelEPKtS1_Ptiiiiii`。
- **语义**：y[M,N] = a[M,K]·w[N,K]ᵀ（**NT GEMM ≡ torch F.linear**）；bf16 入出、WMMA f32 累加、存出单次收窄。
- **约束**（宿主封装 r3d_vocab_bf16_wmma）：K%32==0；指针 16B 对齐；ld 默认 K/K/N；M/N 尾部钳位读+掩码写。
- **Launch**：grid=(⌈N/128⌉, ⌈M/128⌉)，block=256（8 wave × 32）；静态 LDS 17408B；无 workspace。
- **资源**（code object 元数据）：VGPR 157 / SGPR 22 / LDS 17KB / spill 0。
- **执行验证（E0016）**：10.2 运行时 hipModuleLoad+kernelParams 启动成功；数值正确（rel2_vs_fp32 1.65e-3、
  bitwise-vs-torch 99.98%、零 NaN）→ **语义匹配 SEMANTIC_MATCH，性能 NO_SPEEDUP（2.1–2.8× 慢于 rocBLAS）**。

## 2. halo_attn_ps_kernel / halo_attn_wide（libr3d.so.58，halo_attn_gen.hip）

- 签名（23 参数，demangled）：`..., int const*（块表 ×3）, int, int const*, int const*, int, u16 const*,
  int, float（scale）, int×7, float const*` + 模板参数 <D=64/128, splits, tiles, KC=64, bool×2>。
- **语义**：LLM 生成期/预填 分页 KV 注意力（块表寻址、KV scale 表、按头批处理）。
- **裁决：SEMANTIC_MISMATCH** —— 无法表达 DiT 的"连续 K/V 上的非因果全注意力"（无块表连续布局入口；
  causal/mask/scale 语义内嵌）。PREFIX-self 同族 → 同裁决。
- 因此 **未执行**（启动无意义：参数空间无合法映射）。

## 3. halo_gemm_bf16_nt_tiled_kernel（libr3d.so.67）

- `(const u16*, const u16*, __hip_bfloat16*, int,int,int,int)` + 13 隐参（kernarg 296B）；
  与 vocab 版同族（4×2/2×1 tile 变体）。裁决同 §1（一族，无独立增量）——不重复执行。

## 4. 提取/检查命令（10.2 工具链验证可用）

见 CODE_OBJECT_INVENTORY.md §5：llvm-readelf -h/-n、llvm-objdump -t/-d/-s -j .rodata、
clang-offload-bundler --list（本批 139 文件均为 plain ELF 非 bundle，可直接 hipModuleLoad）。
