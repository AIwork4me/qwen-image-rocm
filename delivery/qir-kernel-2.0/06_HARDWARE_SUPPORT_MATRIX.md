# 硬件 / 软件支持矩阵

## 1. 已验证

| 项 | 值 |
|---|---|
| GPU | AMD Radeon Graphics gfx1100 48GiB（W7900-class；VBIOS 113-D7070910-100；PCI 0000:23:00.0；DID 0x744b） |
| VRAM | 51,522,830,336 bytes |
| OS | Ubuntu 24.04.4 LTS, kernel 6.8.0-79-generic |
| ROCm | 7.2.4 userspace / 7.1.3.31500000 driver / HIP 7.2.53211 |
| PyTorch | 2.10.0+rocm7.2.4.git3d3aa833 |
| rocBLAS | 5.2.0.dabb6df2b9 |
| hipBLASLt validator | 100202-dabb6df2b9 |
| Triton | 3.6.0+rocm7.2.4.git4ed88892 |
| ComfyUI | 0.43.0 b5a432157de6b8884f81104cd02926adf4d597e4 |
| comfy_kitchen | 0.2.40 |

模型（SHA256）：

| 组件 | SHA256 |
|---|---|
| DiT BF16 | `89f4158d066cc33906a199fca85634f766892dd78f49b6698dabf187ac86c4bc` |
| Text encoder BF16 | `68bdc82bc1b66851162ae656225e7e2068166b603db19bd5d5a3b90eb12669a9` |
| VAE BF16 | `bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9` |

## 2. 状态矩阵

| 硬件 | exact GEMM | 物理验证 | 说明 |
|---|---|---|---|
| W7900-class 48GB / gfx1100 | `W7900_QUALIFIED`（参考 SDPA 基线） | 已执行 | 本交付 |
| RX 7900 XTX 24GB / gfx1100 | `TARGET_HARDWARE_PENDING` | 未执行 | 不得复制 W7900 CSV；运行 `qualify_rx7900xtx_linux.sh` |
| 其他 gfx1100 | `DISABLED_FAIL_CLOSED` | 未执行 | 显存/栈指纹不匹配 |
| 非 gfx1100 | `UNSUPPORTED` | 未执行 | solution ID 与架构绑定 |

## 3. 重要限制

- 2752x1536 的 sampled VRAM 峰值 33.5GB（W7900 48GB）；这不代表 24GB
  RX 7900 XTX 可运行该分辨率（需要 24GB 专项显存策略）。
- W7900 的 48GB 显存不是“24GB 代理测试”。
- F0/AITER Triton attention 未安装；本轮基线是 ComfyUI SDPA。
- 软件栈任何版本变化都必须重新生成 CSV（validator 会拒绝旧表）。
