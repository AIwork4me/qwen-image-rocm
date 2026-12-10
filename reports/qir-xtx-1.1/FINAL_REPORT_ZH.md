# QIR-XTX-1.1 阶段技术报告（面向孟总）

生成时间：2026-12-10 17:30（+08:00）
本轮性质：**环境突破 + 首批 ROCm 10.2 真实物理结果**，不是全任务收尾。

---

## 第一句话回答

**孟总现在可以集成的，是"ROCm 10.2.0 Windows 原生科研环境 + 已验证的 BF16 GEMM 基线（81.7–97.6 TFLOPS）+ 一套不会撒谎的交付脚手架"；真实性能收益目前为 0（没有任何 NEAR-EXACT 加速被准入），图像品质未做任何降低；但 Linux 商品化环境（Native Linux + WSL2）尚未建立，因此还不能进入产品集成。**

---

## A. 已合格资产矩阵

| Asset | Platform | Physical Qualification | Product Integration |
|---|---|---|---|
| ROCm SDK 10.2.0 + HIP 7.17.26434 环境 | Windows Native | ✅ 12 项物理门禁执行（设备/H2D/D2H/同步/GEMM/库哈希） | 仅科研 |
| BF16 GEMM Stock 基线（18 Shape） | Windows Native | ✅ 18/18 实测，中位 94.72 TFLOPS | 可作对照基线 |
| BF16 rocBLAS 显式路径 | Windows Native | ❌ rc=2 not implemented（18/18） | 不可用 |
| 融合 SDPA（FLASH/EFFICIENT） | Windows Native | ❌ hipErrorInvalidImage | 不可用 |
| PR #20 科研封存 | Windows ROCm 7.14.1 | ✅ 已合并 + `qir-xtx-rocm7141-baseline-1.0` Tag | 历史基线 |
| PR #21 交付脚手架修复 | CPU | ✅ 154 tests 全绿，Profile 默认 OFF | 工程候选，未做 Linux GPU 资格 |
| WSL2 科研线 | — | ❌ 未安装（需管理员提权 + 重启） | 不可用 |

## B. 性能（ROCm 10.2.0 Windows Native，BF16，10 warmup / 30 timed / 3 批次）

| Shape (M×N×K) | 角色 | Stock TFLOPS | rocBLAS 显式 |
|---|---|---:|---|
| 4096×4096×4096 | Attention | 81.70 | rc=2 未实现 |
| 4096×24576×4096 | MLP Gate-Up | 95.67 | rc=2 |
| 6912×4096×4096 | Attention | 96.79 | rc=2 |
| 8160×4096×4096 | Attention | 93.66 | rc=2 |
| 12288×4096×4096 | Attention | 95.58 | rc=2 |
| 16384×4096×4096 | Attention | 93.99 | rc=2 |
| 16384×24576×4096 | MLP Gate-Up | 97.14 | rc=2 |
| 16384×4096×12288 | MLP Down | 94.33 | rc=2 |
| 16512×4096×4096 | Attention | 93.46 | rc=2 |

全部 18 个 Shape 见 `reports/qir-xtx-1.1/GEMM_36_SLOT_FINAL_SCOREBOARD.csv`（Native 18 已执行，WSL2 18 未执行）。

**收益结论：0 个 EXACT 加速被准入。** 现有 Stock 已接近本卡 BF16 峰值，未发现可迁移的无损加速。

## C. 显存

本轮未开展 2048²/40-step 重测（属 R06/R12），显存结论保持 7.14.1 历史值，并已按 R00 修正为：**22,962.3 MiB = 22.42 GiB**，共享内存 4,369.6 MiB = 4.27 GiB（旧报告写成 22.46/4.37 GiB 有误）。22 GiB 目标**未达成**。

## D. 集成方式（当前真正可用的命令）

```powershell
# 1) 环境自检（10.2 科研环境）
C:\Users\Rocm\Desktop\Meng\envs\qir-native-rocm102\Scripts\python.exe `
  repo\bench\qir_xtx\common\gate_runner.py --out <dir> --timeout 300

# 2) BF16 GEMM 基线复测
C:\Users\Rocm\Desktop\Meng\envs\qir-native-rocm102\Scripts\python.exe `
  repo\bench\qir_xtx\common\r08_native.py --out <file>.jsonl --shapes all

# 3) 交付脚手架（PR #21，默认 OFF，拒绝在无 SDK 身份时激活）
python -m qir_xtx.qualify --help          # exit 0
python -m qir_xtx.qualify --profile PERFORMANCE   # exit 5 SDK_IDENTITY_NOT_ESTABLISHED
python scripts/activate_profile.py --profile PERFORMANCE --enable ...  # exit 3 NO_ADMITTED_SOLUTION
```

关键点：**脚手架不会假装加速已生效**。没有真实 Runtime 时返回 `ACTIVATION_NOT_IMPLEMENTED`。

## E. 剩余产品门禁

1. **WSL2 科研线**：需管理员提权启用 `Microsoft-Windows-Subsystem-Linux` + `VirtualMachinePlatform` 并重启（本轮已获"先完成 Windows 再尝试"的指示，尚未执行）。
2. **Native Linux RX 7900 XTX + ROCm 10.2**：无真机，Solution Table 必须在目标机重新生成。
3. **F0 集成**：CPU OpenVINO TE + GPU ROCm DiT + GPU ROCm VAE，未接入。
4. **融合 Attention**：Windows 侧被 AOTriton 镜像缺失阻断（根因已定位），Linux 侧待验。
5. **Editing / OCR / 人工复核 / 16h 稳定性 / 产品所有者验收**：未开始。
6. **22 GiB 显存目标**：未达成。

---

## F. 本轮最重要的三个科学结论

1. **ROCm 10.2.0 真的装上了，而且是真的 10.2.0。** SDK 10.2.0 + HIP 7.17.26434 + rocBLAS 5.8.0 + MIOpen 3.6.2，全部来自 AMD 官方 stable 索引，DLL 有 SHA-256 记录。这直接证明"用 HIP 主版本判断 SDK 版本"是错的。
2. **Windows 的 BF16 加速仍然走不通。** rocBLAS BF16 在 10.2 依然 `rc=2`，融合 Attention 从 `hipErrorInvalidValue` 变成了 `hipErrorInvalidImage`——根因已定位为 10.2 wheel 缺少 AOTriton 内核镜像（7.14.1 有 8 个 gfx110x 镜像文件，10.2 一个都没有）。
3. **Stock 已经很接近峰值，Windows 上没有可迁移的 GEMM 加速空间。** 18 个 Shape 中位 94.72 TFLOPS，任何"优化"必须先证明比它更快且逐字节一致，目前没有。

---

## G. 下一步（不分主次）

- 立即尝试 WSL2 提权安装（用户已同意在 Windows 完成后进行），建立对等第二平台。
- 在 WSL2 上复验同一套 18 Shape + SDPA 矩阵，形成 36/36 与跨平台 RCA。
- R06/R07：冻结 Conditioning 的显存 RCA 与整段 Conv2D VAE，这是当前最有希望带来真实收益的方向。
- 所有新结论继续走"实际 Dispatch → 逐字节 EXACT → 整段模型"门禁，不达标不进交付。
