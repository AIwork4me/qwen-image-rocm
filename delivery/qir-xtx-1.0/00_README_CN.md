# QIR-XTX-1.1 交付说明（唯一入口）

> 版本：**1.1.0-research-candidate** ｜ 包标签：`RESEARCH_ENGINEERING_CANDIDATE` ｜ 产品准入：`PRODUCT_ADMISSION_NOT_ESTABLISHED`
>
> 平台实测：Windows Native + ROCm **7.14.1**（HIP 7.14.60850，rocBLAS 5.5.0）。**未进行 Linux GPU 物理验收，未安装 ROCm 10.2。**

## 一句话结论

**本轮没有产生任何"可直接启用"的加速配置。** 18 个 BF16 GEMM 形状中 0 个获得位级一致的加速；Attention 融合后端在当前栈上不可用；Fused QKV 不位级一致；VAE Conv2D 特化在算子级位级一致且快 1.64×，但尚未做整段 VAE 验收。2048² BF16 40 步可以跑完（355.5 s），但峰值显存 22.46 GiB 且额外有 4.37 GiB 溢出到系统内存，未达到 22 GiB 目标。

因此本目录的第一价值是：**可复验的基线、失败证据、运行时护栏与验收工具链**，而不是一个性能补丁。

## 1. 我现在能使用什么？

| 能力 | 状态 | 说明 |
|---|---|---|
| EXACT GEMM 配置 | **无** | 0/18 形状通过位级一致门禁；Solution 表为空 |
| Attention 加速 | **无** | FLASH/EFFICIENT 后端 `hipErrorInvalidValue`；仅 MATH 可用 |
| Conv2D VAE 特化 | 算子级已验证 | 位级一致、1.64×；未集成到 decoder，未做整段 VAE 验收 |
| Fused QKV | **拒绝** | K/V 不位级一致；1.00–1.10×；+3.22 GB |
| 显存 Profile | 未建立 | `MEMORY_PROFILE_NOT_ESTABLISHED`（容量 ≠ Profile，见 06） |
| Runtime Guard | 可用（默认 OFF） | 显式 SDK 身份记录、失败即拒绝 |
| 激活（activation） | **未实现** | 状态机最多到 `CONFIG_VALIDATED`；返回 `ACTIVATION_NOT_IMPLEMENTED` |
| 验收/基准工具 | 可用（CPU 阶段） | `scripts/` 与 `python -m qir_xtx.qualify` 均真实存在 |
| 部署/健康检查 | 可用 | 逐层状态，不以单一 rc=0 代替 |

## 2. 能提高多少性能？

**在已验收范围内：0%。** 所有 profile 均为 `OFF / NOT_ADMITTED`。唯一有正收益的实测是 VAE 首个卷积的算子级替换（0.2285 ms → 0.1392 ms，1.64×），但它在整段 VAE 中的占比未测量，不能折算成产品收益。

## 3. 图像品质是否一致？

- 同配置重复运行：**PNG 字节一致**（实测 2 次）。
- 改变显存驻留策略（`--disable-smart-memory`）：像素改变（58.8% 像素不同，最大通道差 53）。因此"EXACT"必须连同驻留契约一起冻结。
- 逐 tensor 轨迹哈希：`NOT_ESTABLISHED`（ComfyUI 未暴露轨迹）。
- 本包的数值自检会显式检查：可重复性、有限性、原始字节哈希、元素数；**数值 PASS 不等于派发 PASS**（见 05）。

## 4. 24 GB 是否足够？

- 2048²/40：能跑完，355.5 s，进程专用显存峰值 22.46 GiB，另有 4.37 GiB 共享内存溢出。
- 1024²/24：58.9–60.3 s，峰值 22.42 GiB；1920×1088/40：135.4 s。
- 峰值与分辨率几乎无关 → 由加载期主导。
- 结论：24 GB 物理显存"能跑但溢出"，不是干净的 24 GB 方案；22 GiB 目标未达成。

## 5. 如何集成？

所有命令都是本目录内真实存在的脚本/模块：

```bash
# 0) 只读预检：硬件 + ROCm SDK 身份（HIP 不参与 SDK 判定）
python scripts/preflight.py --json

# 1) 分层健康检查（含包完整性、数值自检、派发状态、显存状态）
python scripts/health_check.py --manifest ARTIFACT_MANIFEST.json \
    --solutions configs/gemm_solutions.csv

# 2) 基线基准（仅 Stock，不产生任何加速结论）
python scripts/benchmark_ab.py --out baseline.json

# 3) 尝试启用（本机构建无运行时实现）
python scripts/activate_profile.py --profile PERFORMANCE --enable \
    --solutions configs/gemm_solutions.csv      # → 退出码 3 或 10，见 02

# 4) 回退（只改状态；不声称 Stock 已恢复）
python scripts/activate_profile.py --rollback

# 5) 验收 CLI（存在且可运行；GPU 路径未实现）
python -m qir_xtx.qualify --help
python -m qir_xtx.qualify --profile PERFORMANCE --shapes configs/gemm_shapes.json
```

当前 `configs/gemm_solutions.csv` 只有表头，因此第 3 步以退出码 3 拒绝启用；即使提供了完整签名表，本构建也会以 `ACTIVATION_NOT_IMPLEMENTED`（退出码 10）拒绝并只记录 `CONFIG_VALIDATED`。**这些是设计行为，不是故障。**

## 6. 如何保护产品？

- 默认 OFF，激活必须显式 `--enable`；所有 profile 为 `OFF / NOT_ADMITTED`。
- **SDK 身份契约**（`SDK_IDENTITY_CONTRACT.json`）：`rocm_sdk_version` 只来自 SDK 元数据，HIP 是独立字段；SDK 10.2 不因 HIP 7.x 被拒绝，HIP 匹配也不能自动批准 SDK。
- **GEMM 签名**：注册表键是完整签名（device/backend/compute/accum/transpose/layout/ld/stride/batch/bias/epilogue/workspace/library 身份）的 sha256；不完整签名回退 Stock。
- **Manifest 失败即关闭**：空表、缺哈希、绝对路径/`..`、符号链接/重解析点逃逸、文件数不符、证据文件不符全部拒绝。
- **激活状态机**：`OFF → CANDIDATE → CONFIG_VALIDATED → ACTIVE → ACTUAL_DISPATCH_VERIFIED`，另有 `RESTART_REQUIRED`、`TAINTED`；本构建不可达 `ACTIVE`，`TAINTED` 只能回退。
- **数值与派发分离**：数值自检通过不产生派发结论；`numerical_pass_implies_dispatch_pass = false`。
- **显存状态分解**：硬件容量、运行时预算、模型显存资格、采样峰值、真实负载结果分别记录；没有模型运行即 `MEMORY_PROFILE_NOT_ESTABLISHED`。
- 未知 Shape/签名 → 回退 Stock（无现场 Autotune）；回退只改状态，不删除文件；Stock 路径始终可用。

## 7. 正式商品化还有什么阻塞？

1. **运行时实现缺失**：`ACTIVE` / `ACTUAL_DISPATCH_VERIFIED` 在本构建不可达；激活返回 `ACTIVATION_NOT_IMPLEMENTED`。
2. **Linux GPU 物理验收未执行**：本包全部脚本只在 Windows 上运行过；`qir_xtx.qualify` 的 GPU 路径返回 `QUALIFICATION_NOT_IMPLEMENTED`。
3. **ROCm 10.2 未安装**：本轮全部结果属于 7.14.1，不能直接作为 10.2 结论；且当前主机无法建立严格 SDK 身份（hipBLASLt/MIOpen 未暴露版本）。
4. **WSL2 缺失**：18 个 WSL2 槽位全部 `NOT_EXECUTED`。
5. **整模型 EXACT 未建立**：缺逐 tensor 轨迹哈希。
6. **F0 / Editing / CPU OpenVINO TE / OCR / 人工复核 / 16h 稳定性**：均未执行。

验收路径见 `08_NATIVE_LINUX_QUALIFICATION_CN.md`；缺陷根因与修正见 `TRANSFER_SCAFFOLD_RCA.md`。

## 目录

```
src/qir_xtx/        guard / identity / manifest / solutions / numerics / dispatch /
                    memory / state / activation / qualify / mutation
scripts/            preflight / health_check / benchmark_ab / activate_profile /
                    validate_quality / regenerate_manifest / verify_manifest /
                    run_mutation_suite / emit_sdk_contract
configs/            gemm_shapes.json（18 形状）、profiles.json（全部 OFF）、
                    gemm_solutions.csv（完整签名表头、空表）
tests/              CPU 测试（guard/identity/manifest/solutions/numerics/memory/
                    activation/qualify/governance）
evidence/           R01 证据（pytest、健康检查、CLI 退出码）
TRANSFER_SCAFFOLD_RCA.md       R01 缺陷根因与修正（含 file:line）
SDK_IDENTITY_CONTRACT.json     SDK 身份 schema/接受规则/拒绝用例
RUNTIME_STATE_CONTRACT.md      状态机、迁移、各状态可声称/不可声称
HEALTH_CHECK_MUTATION_RESULTS.json  8 项变异测试的真实判定
DELIVERY_CPU_ACCEPTANCE.json   CPU 阶段验收：命令、退出码、测试计数、环境
R01_GATE_VERDICT.json          逐条 R01 结论与证据
```
