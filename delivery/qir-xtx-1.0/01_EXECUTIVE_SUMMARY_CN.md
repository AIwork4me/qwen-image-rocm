# 执行摘要

> R01 脚手架修正（SDK 身份、激活状态机、数值自检、manifest、签名、显存状态、runbook、治理）见
> `TRANSFER_SCAFFOLD_RCA.md`；交付包版本为 **1.1.0-research-candidate**，产品准入仍为
> `PRODUCT_ADMISSION_NOT_ESTABLISHED`。

**任务：** QIR-XTX-1.0，ROCm 10.2 双轨精确内核加速、24GB 显存优化与 Linux 技术转移。
**实测环境：** Windows Native，ROCm **7.14.1**（HIP 7.14.60850，rocBLAS 5.5.0），PyTorch 2.12.0+rocm7.14.1，RX 7900 XTX 23.98 GiB。
**关键偏差：** ROCm 10.2 未安装；WSL2 未安装；Native Linux 不可用。三项均有硬证据，未做任何替代性推断。

## 结果一览

| 目标 | 结果 |
|---|---|
| O1 36 GEMM 槽位 | Windows 18/18 已执行，0 个 EXACT 加速；WSL2 18 个 NOT_EXECUTED。覆盖率 50%（环境所致） |
| O2 新机会 | Origami/hipBLASLt NN：NN 慢 25%、不位级一致；Attention 融合后端不可用；Fused QKV 拒绝；VAE Conv2D 算子级成立 |
| O3 24GB BF16 | 2048²/40 可运行 355.5 s，峰值 22.46 GiB + 4.37 GiB 溢出；22 GiB 目标未达成 |
| O4 跨平台 | 阻塞，无任何跨平台结论 |
| O5 Linux 转移 | 工程包已交付，但未在 Linux 运行；产品准入未建立 |

## 最重要的五个事实

1. 该 Windows 栈上 **rocBLAS BF16 GEMM 直接返回 not_implemented**（rc=2），f32 对照通过；BF16 只能走 hipBLASLt。
2. **PyTorch 的 preferred_blas_library 在 Windows 上被忽略**（官方 warning），因此"切 rocBLAS/hipBLASLt 做 A/B"在该平台不成立。
3. **AOTriton 已随包发布但融合 SDPA 全部失败**（FLASH/EFFICIENT → hipErrorInvalidValue），仅 MATH 可用。
4. 2048² BF16 能跑完，但**显存峰值由加载期决定**（1024² 与 2048² 峰值几乎相同），且始终有 2.9–4.7 GiB 共享内存溢出。
5. **同配置重复位级一致，改驻留策略像素改变**——EXACT 契约必须包含驻留契约。

## 建议

短期：不要把本轮的 Windows 结果当作 Linux 产品性能结论。
中期：在 Native Linux + ROCm 10.2 上重跑 `08_NATIVE_LINUX_QUALIFICATION_CN.md` 的流程；优先验证 hipBLASLt NN 与 AOTriton 是否在 Linux 上真正可用。
长期：若要 22 GiB 目标，必须从"文本编码器驻留"与"attention 实现"两处入手，而不是 GEMM 选型。
