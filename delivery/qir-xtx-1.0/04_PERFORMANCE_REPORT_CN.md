# 性能报告（实测）

平台：Windows Native，ROCm 7.14.1，torch 2.12.0+rocm7.14.1，RX 7900 XTX。

## BF16 GEMM（18 形状，10 warmup / 30 timed × 3 批）
- Stock（hipBLASLt）：**88.1–94.2 TFLOPS**。
- 预转置 NN：**0.751×**（几何均值，即慢 33%），0/18 位级一致。
- 结论：NN 布局在本平台无收益。

## 全模型（ComfyUI 0.43.0，BF16，seed 42，euler/simple）
| 分辨率 | Steps | Wall | 专用显存峰值 |
|---|---:|---:|---:|
| 1024² | 24 | 58.9 s | 22.42 GiB |
| 1024² | 24 | 60.3 s | 22.42 GiB |
| 1920×1088 | 40 | 135.4 s | NOT_ESTABLISHED |
| 2048² | 24 | 223.2 s | 22.42 GiB |
| 2048² | 40 | **355.5 s** | **22.46 GiB** |

## 算子级
| 项目 | Stock | 候选 | 结果 |
|---|---:|---:|---|
| VAE conv1 | 0.2285 ms | 0.1392 ms | 1.64×，位级一致 |
| Fused QKV M=16384 | 18.16 ms | 17.88 ms | 1.6%，不位级一致 |
| Attention S=8160 | 2185.7 ms（einsum） | 1372.4 ms（SDPA math） | 1.59×，不位级一致 |

## 传输
pinned H2D 24.3 GB/s / D2H 26.2 GB/s；1 GiB 权重重载 42.4 ms。

## 结论
没有任何候选同时满足"位级一致 + ≥3% 收益"。产品性能结论：**保持 Stock**。
