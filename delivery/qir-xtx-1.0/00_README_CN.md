# QIR-XTX-1.0 交付说明（唯一入口）

> 版本：1.0.0-research-candidate ｜ 日期：2026-12-10 ｜ 平台实测：Windows Native + ROCm **7.14.1**（不是 10.2）

## 一句话结论

**本轮没有产生任何"可直接启用"的加速配置。** 18 个 BF16 GEMM 形状中 0 个获得位级一致的加速；Attention 融合后端在当前栈上不可用；Fused QKV 不位级一致且只快 1%–10%；VAE Conv2D 特化在算子级位级一致且快 1.64×，但尚未做整段 VAE 验收。2048² BF16 40 步**可以跑完**（355.5 s），但峰值显存 22.46 GiB 且额外有 4.37 GiB 溢出到系统内存，未达到 22 GiB 目标。

因此本目录的第一价值是：**可复验的基线、失败证据、运行时护栏与验收工具链**，而不是一个性能补丁。

## 1. 我现在能使用什么？

| 能力 | 状态 | 说明 |
|---|---|---|
| EXACT GEMM 配置 | **无** | 0/18 形状通过位级一致门禁 |
| Attention 加速 | **无** | FLASH/EFFICIENT 后端 `hipErrorInvalidValue`；仅 MATH 可用 |
| Conv2D VAE 特化 | 算子级已验证 | 位级一致、1.64×；未集成到 decoder，未做整段 VAE 验收 |
| Fused QKV | **拒绝** | K/V 不位级一致；1.00–1.10×；+3.22 GB |
| 显存策略 | 仅基线 | 22 GiB 目标未达成 |
| Runtime Guard | 可用 | 默认 OFF，失败即拒绝 |
| 验收/基准工具 | 可用 | `scripts/` 下均为可运行脚本 |
| 部署/健康检查 | 可用 | 分层状态，不以单一 rc=0 代替 |

## 2. 能提高多少性能？

**在已验收范围内：0%。** 所有 profile 均为 `RESEARCH_CANDIDATE_DISABLED`。

唯一有正收益的实测是 VAE 首个卷积的算子级替换（0.2285 ms → 0.1392 ms，1.64×），但它在整段 VAE 中的占比未测量，不能折算成产品收益。

## 3. 图像品质是否一致？

- 同一配置（同 prompt / seed / steps / 显存驻留策略）重复运行：**PNG 字节一致**（实测 2 次）。
- 改变显存驻留策略（`--disable-smart-memory`）：像素改变（58.8% 像素不同，最大通道差 53）。**因此"EXACT"必须连同驻留契约一起冻结。**
- 本轮没有做 24/40 步全轨迹逐 tensor 哈希（ComfyUI 未暴露轨迹），故整模型 EXACT 结论为 `NOT_ESTABLISHED`。

## 4. 24 GB 是否足够？

- 2048²/40：**能跑完**，355.5 s，进程专用显存峰值 **22.46 GiB**，另有 **4.37 GiB** 共享内存溢出。
- 1920×1088/40：135.4 s（显存未单独归因）。
- 1024²/24：58.9–60.3 s，峰值 22.42 GiB。
- 峰值与分辨率几乎无关（22.42–22.46 GiB），说明峰值由**加载期**主导，而不是采样激活。
- 结论：24 GB 物理显存"能跑但溢出"，**不是干净的 24 GB 方案**；22 GiB 目标未达成。

## 5. 如何集成？

```bash
# 0) 只读预检（不修改任何文件）
python scripts/preflight.py --json

# 1) 分层健康检查
python scripts/health_check.py --solutions configs/gemm_solutions.csv

# 2) 基线基准（用于与未来候选对比）
python scripts/benchmark_ab.py --out baseline.json

# 3) 尝试启用（当前会被拒绝：没有合格 solution）
python scripts/activate_profile.py --profile PERFORMANCE --enable \
    --solutions configs/gemm_solutions.csv

# 4) 回退
python scripts/activate_profile.py --rollback
```

当前 `configs/gemm_solutions.csv` 只有表头，因此第 3 步会以退出码 3 拒绝启用——这是**设计行为**，不是故障。

## 6. 如何保护产品？

- 默认 OFF，激活必须显式 `--enable`。
- 硬件护栏：gfx1100、≥23 GiB、ROCm 主版本 10。
- 包完整性：`ARTIFACT_MANIFEST.json` 逐文件 SHA-256，不匹配即拒绝。
- Solution 表为空或不存在 → 拒绝激活，保持 Stock。
- 未知 Shape → 查表失败 → 回退 Stock（无现场 Autotune）。
- 状态文件原子写入；回退只改状态，不删除原始文件。
- 分层健康检查，绝不用一个 rc=0 代表全部合格。

## 7. 正式商品化还有什么阻塞？

1. **ROCm 10.2 未安装**：本轮全部结果属于 7.14.1，不能直接作为 10.2 结论。
2. **WSL2 缺失**：18 个 WSL2 槽位全部 `NOT_EXECUTED`，无跨平台对比。
3. **Native Linux XTX 未验收**：本包全部脚本未在 Linux 上运行过。
4. **整模型 EXACT 未建立**：缺逐 tensor 轨迹哈希。
5. **F0 / Editing / CPU OpenVINO TE / OCR / 人工复核 / 16h 稳定性**：均未执行。

验收路径见 `08_NATIVE_LINUX_QUALIFICATION_CN.md`。

## 目录

```
src/qir_xtx/       运行时护栏与健康检查核心
scripts/           preflight / health_check / benchmark_ab / activate_profile / validate_quality
configs/           gemm_shapes.json（18 形状）、profiles.json（全部 disabled）、gemm_solutions.csv（空表）
tests/             test_guard.py（CPU，5/5 通过）
evidence/          本轮关键证据索引
```
