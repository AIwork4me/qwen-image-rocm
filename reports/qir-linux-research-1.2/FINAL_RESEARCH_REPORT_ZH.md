# QIR Linux Research 1.2 — 最终科研报告（中文）

## 1. 里程碑结论

本里程碑在物理 AMD Radeon PRO W7900 Dual Slot 48GB（gfx1100）上完成了
QIR-KERNEL-1.0/1.1/1.2 的收口复核，并对最终 PR #11 代码做了独立物理验证：

- QIR-SAFE 1.1（INT8 WMMA + Fused QKV）无回归：1024²/2048² 各 3 seeds，
  全部 DiT forward tensor 与最终像素位级一致。
- QIR12 VAE Conv3D→Conv2D 研究路径在 1024²/1536²/2048² 上完整浮点输出、
  Decoder stage、RGBA Alpha 与像素全部位级一致。
- VAE 解码性能：1024² −44.2%，1536² −37.8%，2048² −34.1%。
- 低显存候选：22G 候选实测 full-pipeline sampled peak 18.51 GiB；
  16G 候选（关闭 Fused QKV）15.86 GiB，均输出位级一致。
- 权重恢复：DiT→VAE(exclusive)→next DiT→next VAE 在同一个 ComfyUI 服务内
  成功；未使用 `QIR12_DROP_FUSED`。
- ComfyUI 上游 #17906 已在 exact head 上独立验核并发布证据评论；未创建重复 PR。

## 2. 历史结论与当前状态

| 方向 | 历史结论 | 当前处理 |
|---|---|---|
| QIR-1.0 INT8 WMMA RCA | NONE_ADMITTED | 保留为历史负结果/架构证据 |
| QIR-1.1 XOR LDS + INT8 WMMA + Fused QKV | ADMITTED_OPT_IN | F04 物理复验无回归 |
| QIR-1.2 Attention 调优 | 有界负结果/研究 | 不进入生产，保留研究 |
| QIR-1.2 Conv2D VAE | 历史 pixel-exact，35–39% | F01/F02 重新确认为 float-bitwise exact，34–44% |
| QIR-1.2 低显存 | 22G/16G 历史 sampled peak | F03 重新实测 18.51/15.86 GiB |
| 72 对质量集 / 人工评审 / OpenVINO E2E | 未完成 | 仍未完成，不升级为 PASS |
| RX 7900 XTX / RDNA4 / NVIDIA | 未验证 | 不继承 W7900 结论 |

## 3. 安全边界

- `QIR12_VAE_CONV2D=1` 必须与 `QIR12_ALLOW_UNQUALIFIED=1` 同时使用，且 guard
  拒绝 CPU、grad/training、cast/patch、cache、T>1、kt>1、非 BF16、非 5D、
  非零 temporal padding、非 CUDA。
- `QIR12_DROP_FUSED` 被 fail-closed 禁用。
- 生产默认配置未改变。研究成果是 opt-in 或 research-only。
- 显存值为 20 ms sysfs 采样下界，不是精确硬件峰值保证。

## 4. 遗留限制

- W7900 单卡、BF16 WanVAE、单帧图像路径。
- 100×1024 + 20×2048 完整 Soak 未完成；实际执行了有界 30 图稳定性序列。
- 无人工质量评审、无 72 对扩展集、无 Contract C OpenVINO。
- 大型原始 trace 不全部进入 Git；以 SHA-256 与代表性样本登记。

## 5. 科研封存语义

`RESEARCH_MILESTONE_SEALED_WITH_DECLARED_LIMITATIONS`（若最终 main CI 与 tag
核验通过）。个别候选仍为 RESEARCH_ONLY；本里程碑不是生产 Release。
