# RX 7900 XTX 24GB Linux 目标资格（待真机）

> 状态：`TARGET_HARDWARE_PENDING`。W7900 的 Solution Table、Workspace 和性能
> **不得**自动授权给 RX 7900 XTX，即使二者都是 gfx1100。W7900 48GB 的显存
> 观测也不能作为 XTX 24GB 准入。

## 禁止事项

- 不复制 W7900 CSV/Validator 到 XTX profile；
- 不把 `gfx1100` 相同当作物理等价；
- 不放宽 Hardware Guard 默认值；
- 不把 W7900 的 19.8–32.9 GiB 采样峰值当作 XTX 24GB 可用；
- 不在客户机现场 Autotune。

## 必须完成的验收顺序

1. **Hardware Identity**：PCI BDF、Device/Subsystem ID、VBIOS、24GB VRAM、
   Linux/ROCm/PyTorch/rocBLAS/hipBLASLt 完整身份。
2. **Runtime Freeze**：固定版本与库 Hash，保存 `ENVIRONMENT_LOCK`。
3. **Stock Baseline**：XTX 上真实 Workflow 的 A 组基线（24/40 步）。
4. **EXACT Solution Requalification**：15 个真实 Shape 重新枚举 rocBLAS
   solutions，逐 Shape raw-byte 比对 stock，重新生成 XTX CSV/Validator/Hash；
   不得复用 W7900 solution ID。
5. **VAE Qualification**：单帧 Conv2D 算子、float/RGBA/alpha bitwise。
6. **Full DiT Trajectory**：24/24 与 40/40 逐 step Hash；实际覆盖范围写清楚。
7. **Composition Performance**：A/B/C/D，独立进程、受控顺序/allocator；必须
   有实际 A baseline，禁止用 B+C−D 代替。
8. **BF16 Memory**：24GB 高分辨率显存；超过 24GiB 的 W7900 观测不得通过。
9. **Mixed Queue**：30/30 混合队列与 Worker 隔离。
10. **Native Editing**：三参考图工作流、编辑语义、顺序敏感性。
11. **16h Stability**：长窗、恢复、TAINTED/Fresh Worker。
12. **Rollback**：安装→启用→推理→关闭→回退→重启 Worker；恢复 stock 像素。

## 工程入口

```bash
QIR21_PYTHON=/path/to/python \
  scripts/qualify_rx7900xtx_linux.sh /path/to/out
```

脚本在非 24GB gfx1100 机器上只写 `TARGET_HARDWARE_PENDING` 并退出 0，不会伪造
PASS。全部 12 项通过后才允许建立
`QIR21-EXACT-GEMM-RX7900XTX-LINUX-V1` profile；此前产品准入保持
`PRODUCT_ADMISSION_NOT_ESTABLISHED`。
