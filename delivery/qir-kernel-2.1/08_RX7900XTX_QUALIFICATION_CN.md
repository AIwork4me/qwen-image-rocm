# RX 7900 XTX 24GB Linux 目标资格（待真机）

> 状态：`TARGET_HARDWARE_PENDING`。W7900 的 solution table、workspace 和
> 性能不得自动授权给 RX 7900 XTX，即使二者都是 gfx1100。

## 必须完成

1. 硬件身份：PCI BDF、Device/Subsystem ID、VBIOS、24GB VRAM、驱动/用户态。
2. 运行时 Validator：PyTorch/HIP/rocBLAS/hipBLASLt/gfx1100 与 CSV 完全一致。
3. W7900 CSV 在 XTX 上必须被 VRAM/SKU guard 拒绝（`TARGET_HARDWARE_PENDING`）。
4. 在 XTX 上重新枚举 15 个真实 shape 的 rocBLAS solutions，逐 shape 做
   `torch.equal` + 原始字节 Hash，选出最快的 bitwise 解，生成**新** CSV 和
   Validator/Hash。
5. 重新跑 Operator、24/24、40/40、VAE float/RGBA、像素、24GB 显存与稳定性。
6. 通过后才允许建立 `QIR21-EXACT-GEMM-RX7900XTX-LINUX-V1` profile。

## 一次性工程流程

```bash
QIR21_PYTHON=/path/to/python \
  delivery/qir-kernel-2.1/scripts/qualify_rx7900xtx_linux.sh /path/to/out
```

脚本在非 24GB gfx1100 机器上只写 `TARGET_HARDWARE_PENDING` 并退出 0，不会伪造
PASS。真机上会生成 hardware/validator 清单、stock baseline、solution 选择输入
和 A/B/C/D 运行入口。客户正常使用产品时**不需要** autotune。
