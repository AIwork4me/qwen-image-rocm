# Tests

## r00/

R00 物理准入源码：
- `r00_core.hip`：设备枚举、gfx1100 dispatch、vector add、H2D/D2H、pinned、自写 BF16/FP16 GEMM、event timing；
- `r00_rocblas.hip`：rocBLAS BF16/FP16 GEMM + hipBLASLt 版本；
- `build_core.sh` / `build_rocblas.sh`。

运行见 `scripts/01_validate_gpu.sh`。

## R04：attn_prefix_self 数值测试计划（未实现）

必须补：

1. 在 `libr3d/r3d_selftest.cpp` 增加 `attn_prefix_self` 的 case builder（可移植 libhalo 的实现）；
2. 覆盖：无 prefix / 有 prefix、causal / 非 causal、gqa 1/2/4/8、block 16、非对齐 q_len、bf16；
3. 可选：`qk="i8"` 与 `pv="fp8"`；
4. 对照 libref，报告 max_abs、max_rel、RMSE、cosine、是否位级一致、kernel latency、speedup；
5. 阈值按 bf16 attention 统计特性冻结，不能用一个宽松阈值掩盖问题；
6. 在原生 Linux + gfx1100 上复跑。

在实现前，R04 的 `Runtime Verified` 必须保持 NOT_RUN。
