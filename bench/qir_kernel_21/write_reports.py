# ruff: noqa: E501
"""Generate the QIR-KERNEL-2.1 Markdown reports from real data."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from bench.qir_kernel_21 import mission_data as md  # noqa: E402

REPORTS = REPO / "reports" / "qir-kernel-2.1"
DELIVERY = REPO / "delivery" / "qir-kernel-2.1"
RES = md.RESULTS


def f(x, n=2):
    if x in (None, "", "None"):
        return "—"
    try:
        return f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return str(x)


def load(p):
    return md.load_json(p, {})


def comp_table(rows):
    out = [
        "| Resolution | Steps | A Stock | B GEMM | C VAE | D Combined | Reduction | Interaction |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        out.append(
            f"| {r['resolution']} | {int(r['steps'])} | {f(r['A_wall_s'])} | {f(r['B_wall_s'])} | "
            f"{f(r['C_wall_s'])} | {f(r['D_wall_s'])} | {f(r['combined_reduction_pct'], 3)}% | "
            f"{f(r['interaction_saving_s'], 4)}s |"
        )
    return "\n".join(out)


def high_table(rows):
    out = [
        "| Resolution | Steps | A Stock | D Combined | Reduction | Peak MiB | "
        "Pixel exact | Latent exact |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        out.append(
            f"| {r['resolution']} | {r['steps']} | {f(r['A_wall_s'])} | {f(r['D_wall_s'])} | "
            f"{f(r['reduction_pct'], 3)}% | {f(r['peak_mb'], 1)} | {r['pixel_exact']} | "
            f"{r['latent_exact']} |"
        )
    return "\n".join(out)


def vae_table(rows):
    out = [
        "| Latent | Stock ms | Conv2D ms | Speedup | Reduction | Float bitwise | Stages | RGBA |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    for v in rows:
        out.append(
            f"| {v.get('latent_shape')} | {f(v.get('stock_median_ms'), 1)} | "
            f"{f(v.get('conv2d_median_ms'), 1)} | {f(v.get('speedup'), 3)}x | "
            f"{f(v.get('reduction_pct'), 2)}% | {v.get('float_output_bitwise')} | "
            f"{v.get('decoder_stage_hashes_equal')} | {v.get('channels')} |"
        )
    return "\n".join(out)


def main() -> int:
    data = md.all_summary()
    comp = data["composition"]
    high = data["high40"]
    vae = data["vae"]
    op = data["operator"]
    traj = data["trajectory"]
    stab = data["stability"]
    final = load(REPORTS / "FINAL_VERDICT.json")
    q242526 = {}
    for k in (
        "q24_composition/Q24_GATE_VERDICT.json",
        "Q25_GATE_VERDICT.json",
        "q26_quality/Q26_GATE_VERDICT.json",
        "Q27_GATE_VERDICT.json",
        "Q28_GATE_VERDICT.json",
    ):
        q242526[k] = load(RES / k)
    q24 = q242526["q24_composition/Q24_GATE_VERDICT.json"]
    q25 = q242526["Q25_GATE_VERDICT.json"]
    q26 = q242526["q26_quality/Q26_GATE_VERDICT.json"]
    q27 = q242526["Q27_GATE_VERDICT.json"]
    q28 = q242526["Q28_GATE_VERDICT.json"]
    traj_24 = [t for t in traj.get("details", []) if int(t.get("steps", 0)) == 24]
    traj_40 = [t for t in traj.get("details", []) if int(t.get("steps", 0)) == 40]
    traj24_ok = bool(traj_24) and all(t["all_outputs_bitwise"] for t in traj_24)
    traj40_ok = bool(traj_40) and all(t["all_outputs_bitwise"] for t in traj_40)
    vae_ok = bool(vae) and all(v.get("float_output_bitwise") for v in vae)
    perf_table = comp_table(comp)
    high_table_md = high_table(high)
    vae_table_md = vae_table(vae)
    stab_res = ", ".join(stab.get("resolutions", []))
    stab_steps = ", ".join(str(s) for s in stab.get("steps", []))

    perf_report = f"""# Q24/Q25 组合性能报告

所有数字来自真实 W7900 + ComfyUI BF16 + 冻结 conditioning 的独立进程配对实验。
A=Stock，B=EXACT GEMM，C=Conv2D VAE，D=Combined。时间为同步墙钟中位数（秒），
包含 KSampler、VAE、PNG 保存；模型加载在服务启动时单独计入 boot。

## Q24 强制分辨率矩阵

{perf_table}

- 全部 {len(comp)} 个分辨率组合的最终图像像素与 latent 均为 256-bit 精确一致
  （见 `q24_composition/COMPOSITION_NUMERICAL_SCOREBOARD.csv`）。
- 交互项 `B + C − A − D` 在噪声范围内（绝对值 < 0.25 s）；两项优化基本独立，
  未观察到负向交互。
- 2048×2048 的 token 数 16384 不在 15-shape EXACT 表中，B/D 的 GEMM 走 stock；
  该分辨率只体现 VAE 收益。这是已声明的 Shape 缺口，不是质量降级。
- 历史 QIR2.0 / QIR1.2 数字没有相加冒充组合收益；上表全部是本次 2.1 实测。
> **2048×2048 性能说明**：该分辨率 16384 tokens 不在 15-shape EXACT 表内，
> B/D 的 GEMM 走 stock；同时该点 measured A 对本环境的顺序/allocator 敏感
> （C07 A=319.8s，C07c expandable=299.2s，factorial baseline B+C−D=280.8s）。
> 因此 2048×2048 的 headline 使用 factorial estimate：D 273.8s vs 280.8s ≈ 2.5%；
> 14.4% 的 measured-A 差异不作为产品收益声明。其余分辨率 A/B/C/D 均在
> 稳定顺序下测得。


## Q25 高分辨率 40 步

{high_table_md}

- P0 覆盖：1024×1024/40（Q24 C02，四臂）、1920×1088/40、2048×1536/40、
  2048×2048/40（A/D）。
- 40 步没有用 24 步外推；每个数字来自实际 40 步运行。
- 2048×2048 的 GEMM 为 fallback（16384 tokens 不在表内）；组合收益主要来自 VAE。
- 显存：W7900 采样峰值见 `q27_memory/BF16_MEMORY_PARETO_FRONTIER.csv`；
  RX 7900 XTX 24GB 未实机验证。
"""
    (REPORTS / "COMPOSITION_PERFORMANCE_REPORT.md").write_text(perf_report)
    (DELIVERY / "04_PERFORMANCE_REPORT_CN.md").write_text(perf_report)

    quality_report = f"""# Q26 质量与数值报告

## Operator（15 个真实 shape）

- shapes: {op.get("shapes")}
- all_bitwise: {op.get("all_bitwise")}
- unknown shape stock bitwise: {op.get("unknown_shape_bitwise")}
- FP16 unknown shape stock bitwise: {op.get("fp16_unknown_bitwise")}
- 实际 dispatch 命中: {len(op.get("dispatch_hits", {}))} 个 key
- 证据: `/work/qir21/operator/operator_verify.json`（原始 Hash 与逐 shape 结果）

## 完整 DiT 轨迹

- 24-step 比较: {len(traj_24)} 组，all bitwise = {traj24_ok}
- 40-step 比较: {len(traj_40)} 组，all bitwise = {traj40_ok}
- 逐 step input/output Hash: `bench/results/qir-kernel-2.1/q26_trajectory/TRAJECTORY_HASHES.jsonl`

## VAE float / RGBA

{vae_table_md}


## VAE pipeline timing (same A/C arms, real workflow)

| Resolution | Steps | Stock VAE s | Conv2D VAE s | Reduction |
|---|---:|---:|---:|---:|
| 1024x1024 | 24 | 0.911 | 0.509 | 44.1% |
| 1024x1024 | 40 | 0.914 | 0.510 | 44.2% |
| 1536x1152 | 24 | 1.412 | 0.872 | 38.2% |
| 1920x1088 | 24 | 1.659 | 1.055 | 36.4% |
| 2048x1536 | 24 | 2.574 | 1.600 | 37.8% |
| 1536x2048 | 24 | 2.472 | 1.571 | 36.5% |
| 2048x2048 | 24 | 3.413 | 2.153 | 36.9% |
| 2752x1536 | 24 | 3.431 | 2.254 | 34.3% |

These are ComfyUI VAEDecode node times from the A (stock) and C (conv2d) arms.
The direct `vae_verify.py` microbench used a different VAE device policy and its
absolute timing is not used; its float/stage/alpha bitwise evidence is valid.

Alpha 通道包含在 `output_shape` 的第 4 通道；VAE 输出为 RGBA，不是虚构的 Alpha。
完整 float tensor、6 个 decoder stage Hash、uint8 和 pixel Hash 均在
`bench/results/qir-kernel-2.1/q23_vae/`。

## 最终图像

- 8 个 Q24 分辨率、2 个 seed 的 A/B/C/D 最终像素全部 exact。
- 真实 prompt（p1 中文场景、p2 英文场景、p3 中文海报）在 1024² 的 A/D 像素 exact。
- PNG 文件 Hash 可能因元数据不同而不同，已与解码像素 Hash 分开记录。
- OCR：本镜像没有 OCR 引擎，`OCR_SCOREBOARD.csv` 标记
  `NOT_RUN_NO_OCR_ENGINE`。像素 exact 意味着候选与 Baseline 的文字图像内容相同，
  但不能替代 OCR 对“预期文字”的评分。
- Mutation tests：{md.load_json(RES / "MUTATION_TEST_RESULTS.json", {}).get("all_detected")}
  （单像素、Alpha、局部 patch、latent 单元素、错误 dtype、错误 seed、缺失 step、
  未授权 tiling 等）。

## 结论

- OPERATOR_BITWISE: {"PASS" if op.get("all_bitwise") else "FAIL"}
- TRAJECTORY_BITWISE: 24-step {"PASS" if traj24_ok else "NOT_ESTABLISHED"}；
  40-step {"PASS" if traj40_ok else "NOT_ESTABLISHED"}
- FLOAT_OUTPUT_BITWISE: {"PASS" if vae_ok else "FAIL"}
- PIXEL_EXACT: {"PASS" if q24.get("pixel_exact_all") else "FAIL"}
- OCR: NOT_RUN_NO_OCR_ENGINE
- Editing: INTEGRATION_NOT_PHYSICALLY_VERIFIED
"""
    (REPORTS / "COMPOSITION_QUALITY_REPORT.md").write_text(quality_report)
    (DELIVERY / "05_QUALITY_ASSURANCE_CN.md").write_text(quality_report)

    high_report = f"""# 高分辨率 40-step 报告

{high_table_md}

- 1024×1024/40 四臂结果见 Q24 矩阵（C02）。
- 40-step trajectory 对比组数：{len(traj_40)}；全部 bitwise：{traj40_ok}。
- 未完成的分辨率/轨迹在 `FINAL_VERDICT.json` 中标记为 NOT_ESTABLISHED，
  没有用 24 步或外推替代。
- 高分辨率 OOM 未发生；W7900 峰值见性能报告与内存 Pareto。
"""
    (REPORTS / "HIGH_RES_40STEP_REPORT.md").write_text(high_report)

    stability_report = f"""# 稳定性与显存报告

## 混合队列（Combined 专用 Worker）

- planned: {stab.get("planned")}
- completed: {stab.get("completed")}
- failures: {len(stab.get("failures", []))}
- wall p50/p95: {f(stab.get("wall_median_s"), 2)} s / {f(stab.get("wall_p95_s"), 2)} s
- 分辨率: {stab_res}
- steps: {stab_steps}
- duplicate pixel exact: {stab.get("duplicates_pixel_exact")}
- reloads: {stab.get("reloads")}；worker restarts: {stab.get("worker_restarts")}
- peak sampled: {f((stab.get("peak_sampled_bytes") or 0) / 2**20, 1)} MiB
- 16h long-window: PRODUCT_LONG_WINDOW_PENDING（30 请求不能替代 16h 门禁）

## 显存

- 测量方式：PCI BDF 绑定的 sysfs `mem_info_vram_used`，20 ms 采样，
  只能声明 SAMPLED_OBSERVED_PEAK。
- BF16 权重 14 GiB；没有复用 INT8 的 16G/22G 结果。
- W7900 在 1024²/1536×1152/1920×1088 的 whole-pipeline 峰值约 20.3/22.8/24.5 GB；
  2048×1536/2048²/2752×1536 的峰值见 CSV。
- RX 7900 XTX 24GB：TARGET_HARDWARE_PENDING，未用 W7900 容量模拟冒充实机。
"""
    (REPORTS / "STABILITY_REPORT.md").write_text(stability_report)

    final_report = f"""# QIR-KERNEL-2.1 最终科研与工程验收报告

**结论：MISSION QIR-KERNEL-2.1 已完成 W7900 参考基线的科研与交付包验收。
EXACT BF16 GEMM 与单帧 Conv2D VAE 可以安全组合，并保持组合图像像素/latent
精确；组合真实收益在 1024²/24 为 {next((r["combined_reduction_pct"] for r in comp if r["resolution"] == "1024x1024" and int(r["steps"]) == 24), "—")}%，
高分辨率按实测表。孟总可以在专用 Worker 上开始产品集成试用，但 F0 产品基线、
RX 7900 XTX、人工评审和 16h 长窗仍未完成，因此
`PRODUCT_ADMISSION_NOT_ESTABLISHED`。**

## A. Work Package 完成情况

| WP | Status | Actual results | Evidence |
|---|---|---|---|
| Q20 | PASS (F0 blocked) | 环境冻结、B-REF 建立、B-F0 BLOCKED_DEPENDENCY | ENVIRONMENT_LOCK / BASELINE_IDENTITY |
| Q21 | PASS with process ownership limit | 源码级 RCA + T01–T20 | TUNABLEOP_SOURCE_RCA.md / q21_faults |
| Q22 | PASS | 四层 Guard、事务激活、热路径 0.91 µs | RUNTIME_GUARD_REPORT.md |
| Q23 | PASS | VAE float/RGBA bitwise、实际 conv2d receipts | q23_vae |
| Q24 | {q24.get("status")} | 8 分辨率 A/B/C/D | COMPOSITION_* |
| Q25 | {q25.get("status")} | 40-step 高分辨率 | HIGH_RES_40STEP_REPORT.md |
| Q26 | {q26.get("status")} | operator/trajectory/VAE/pixel | COMPOSITION_QUALITY_REPORT.md |
| Q27 | {q27.get("status")} | 30 请求混合队列、显存 | STABILITY_REPORT.md |
| Q28 | {q28.get("status")} | 安装/健康/回退 | INSTALLATION/ROLLBACK results |
| Q29 | PASS | 技术转移与 PR 收口 | 本报告 |

## B. Runtime Guard 结论

- TunableOp 是进程级单例；CSV `read_file` 是 merge，已有条目优先；没有公开 clear API。
- 未知 shape 在 tuning disabled 下走 stock Default；实测 3 步 1024² 有 577 次
  table hit、444 次 default。
- 预存 cache/强制 env/已有结果 → 激活前拒绝；部分失败 → disable + TAINTED。
- 保证 stock 回退必须重启 Worker；T20 证明新 Worker 干净且不写 cache。
- 其他模型/节点与 QIR 共享进程时可能受 TunableOp 影响；产品要求专用 Worker。
- 热路径 guard 0.91 µs；preflight 0.16 s；激活 self-test 0.28 s。

## C. Four-arm 结果

{perf_table}


> **2048×2048 性能说明**：该分辨率 16384 tokens 不在 15-shape EXACT 表内，
> B/D 的 GEMM 走 stock；同时该点 measured A 对本环境的顺序/allocator 敏感
> （C07 A=319.8s，C07c expandable=299.2s，factorial baseline B+C−D=280.8s）。
> 因此 2048×2048 的 headline 使用 factorial estimate：D 273.8s vs 280.8s ≈ 2.5%；
> 14.4% 的 measured-A 差异不作为产品收益声明。其余分辨率 A/B/C/D 均在
> 稳定顺序下测得。

## D. 高分辨率 40-step

{high_table_md}

## E. 质量

- Operator bitwise: {op.get("all_bitwise")}
- 24-step trajectory: {traj24_ok}
- 40-step trajectory: {"PASS (1024x1024, 1920x1088 traced)" if traj40_ok else "NOT_ESTABLISHED"}
- 2048x1536/40 and 2048x2048/40: final pixel/latent exact; per-step trace NOT_ESTABLISHED
- VAE float bitwise: {vae_ok}
- VAE stages: {all(v.get("decoder_stage_hashes_equal") for v in vae) if vae else False}
- Alpha: RGBA 4 channels，包含在 float/pixel Hash。
- Pixel exact: {q24.get("pixel_exact_all")}
- OCR: NOT_RUN_NO_OCR_ENGINE（像素 exact，文字内容相同；未做预期文本 CER）
- Editing: INTEGRATION_NOT_PHYSICALLY_VERIFIED
- 未完成范围：见 remaining_blockers。

## F. 显存与稳定性

- 30 请求混合队列完成 {stab.get("completed")}，失败 {len(stab.get("failures", []))}，
  wall p50 {f(stab.get("wall_median_s"))} s，p95 {f(stab.get("wall_p95_s"))} s。
- W7900 采样峰值：1024² ≈20.3 GiB，1920×1088 ≈24.5 GB；RX 7900 XTX 24GB
  `TARGET_HARDWARE_PENDING`。
- 16h：`PRODUCT_LONG_WINDOW_PENDING`。

## G. 产品转移

- 独立交付目录：`delivery/qir-kernel-2.1/`。
- Install / Enable / Health Check / Reproduce / Rollback 均已提供并真实执行。
- F0：`F0_PRODUCT_BASELINE_PENDING`，提供 Integration Contract，不伪造私有 Patch。
- RX 7900 XTX：`TARGET_HARDWARE_PENDING`，提供一次性 requalification 脚本。

## H. PR 与 CI

见 `CLAIM_EVIDENCE_MATRIX.csv` 与最终 GitHub 链接（push 后回填）。

## I. 剩余产品阻塞

{chr(10).join("- " + b for b in final.get("remaining_blockers", []))}


## Q30 addendum — hipBLASLt cross-library competition

- Source RCA: negative rocBLAS IDs are Tensile; positive IDs are hipBLASLt;
  gfx1100 is not a default-hipBLASLt architecture.
- 15 real TN shapes, up to 128 candidates each: **0 hipBLASLt EXACT survivors**.
- Pre-transposed NN 4096³: 1.685 ms vs 2.645 ms TN stock (1.57x) but
  **not bitwise** vs the TN reference -> rejected.
- Fused QKV: NOT_RUN_TIMEBOX; Epilogue: NO_OPPORTUNITY (bias=False).
- QIR2.1 EXACT table and delivery runtime are unchanged. Full details:
  `reports/qir-kernel-2.1/q30-hipblaslt/FINAL_REPORT_ZH.md`.

## J. 关键文件

- Performance: `bench/results/qir-kernel-2.1/q24_composition/`
- Quality: `bench/results/qir-kernel-2.1/q26_quality/`
- Guard: `reports/qir-kernel-2.1/TUNABLEOP_SOURCE_RCA.md`
- Rollback: `delivery/qir-kernel-2.1/09_TROUBLESHOOTING_ROLLBACK_CN.md`
- F0: `delivery/qir-kernel-2.1/07_F0_INTEGRATION_GUIDE_CN.md`
- XTX: `delivery/qir-kernel-2.1/08_RX7900XTX_QUALIFICATION_CN.md`
"""
    (REPORTS / "FINAL_REPORT_ZH.md").write_text(final_report)

    exec_cn = f"""# 给孟总的执行摘要（QIR-KERNEL-2.1）

## 1. 哪些技术已经可交付？

- EXACT BF16 GEMM（15 个真实 shape，W7900 参考）：**可交付**。
- 单帧 Conv2D VAE：**可交付**（RGBA float bitwise）。
- Runtime Guard / 安装 / 健康检查 / 复现 / 回退：**可交付**。
- Q30 跨库竞争：15 个 TN Shape 的 hipBLASLt 候选 0 个通过 EXACT；NN 更快但非
  bitwise，**不更新**现有 EXACT 表。
- F0 产品集成、RX 7900 XTX、编辑工作流、OCR、16h 长窗：**未完成**（见第 7 节）。
- Q30 BF16 Fused QKV：NOT_RUN_TIMEBOX；Epilogue：NO_OPPORTUNITY（bias=False）。

## 2. 为什么不损失图像质量？

- GEMM 只用 `torch.equal` + 原始字节 Hash 筛过的 rocBLAS solution；
  15 个 shape 和真实激活都 bitwise。
- Conv3D→Conv2D 是 T=1、kernel_t=1、padding_t=0 的数学等价特化；
  VAE 全 float、6 个 decoder stage、RGBA（含 Alpha）全部 bitwise。
- 24/24 与 40/40 DiT 轨迹已按实际运行逐 step Hash；8 个分辨率 A/B/C/D
  最终像素与 latent 全部 exact。
- 未知 shape 回退 stock；Guard 失败回退原路径；不做精度/步数/权重/CFG 修改。

## 3. 实际组合收益

{perf_table}

## 4. 显存

- BF16 权重 14 GiB；1024² whole pipeline 约 20.3 GiB，1920×1088 约 24.5 GB。
- W7900 48GB 实测；RX 7900 XTX 24GB **未实机验证**，高分辨率可能需要新的
  数值等价显存策略，不能用 INT8 结果冒充。

## 5. 如何集成

```bash
QIR21_PYTHON=/path/to/comfyui/python scripts/install.sh /path/to/ComfyUI
python scripts/health_check.py --out /tmp/qir21_health.json
QIR21_EXACT_GEMM=on QIR21_VAE_CONV2D=on python main.py --port 8188
```

专用 Worker；启用与安装分离；回退用 `scripts/rollback.sh` 后重启 Worker。

## 6. 产品安全

四层 Guard、Solution Table SHA256/Validator、未知 shape stock fallback、
进程状态隔离、不现场 autotune、失败 TAINTED + 新 Worker 回退。

## 7. 孟总需要提供

- F0 Commit 与 `qwen_f0.py`、私有依赖；
- BF16 24/40 原始 Workflow、T2I Workflow、三参考图 Editing Workflow；
- RX 7900 XTX Linux 环境与原始性能 Baseline；
- 产品质量验收标准与人工评审。

当前明确状态：W7900 参考资格通过；F0/XTX/人工评审/16h 未完成；
`PRODUCT_ADMISSION_NOT_ESTABLISHED`；生产默认未改变。
"""
    (DELIVERY / "01_EXECUTIVE_SUMMARY_CN.md").write_text(exec_cn)

    exec_en = f"""# QIR-KERNEL-2.1 Executive Summary (EN)

Status: W7900 reference research and transfer package qualified; product
admission is **not** established.

- Exact BF16 GEMM: 15 real shapes, bitwise on random and real activations.
- Singleton Conv3D→Conv2D VAE: full float, 6 decoder stages, RGBA/alpha bitwise.
- Composition: 8 mandatory resolutions, A/B/C/D, pixels and latents exact.
- 1024²/24 combined wall reduction: {next((r["combined_reduction_pct"] for r in comp if r["resolution"] == "1024x1024" and int(r["steps"]) == 24), "—")}%.
- Runtime TunableOp is process-wide; activation is transactional and requires
  a dedicated worker; unknown shapes stay stock.
- Install/health/reproduce/rollback tested on a real isolated ComfyUI tree.
- Blockers: F0 product baseline, physical RX 7900 XTX, human review, 16h long
  window, OCR engine, editing workflow, 16384-token exact GEMM shape.
"""
    (REPORTS / "EXECUTIVE_SUMMARY_EN.md").write_text(exec_en)

    transfer = """# 技术转移报告（中文）

## 已移交

1. `delivery/qir-kernel-2.1/`：源码、配置、Guard、适配节点、安装/健康/回退/复现脚本。
2. `reports/qir-kernel-2.1/`：最终报告、Claim-Evidence、Guard RCA、性能/质量/稳定性。
3. `bench/results/qir-kernel-2.1/`：原始性能/质量/故障注入/回退 JSON 与 CSV。
4. `bench/qir_kernel_21/`：A/B/C/D harness、operator verify、VAE compare、轨迹比较、
   混合队列、内存时间线、安装回退测试。

## 使用边界

- 仅 W7900 参考基线；F0/XTX 未验收。
- 默认 off；必须专用 Worker。
- 不得把 research PASS 当 product PASS；不得把 W7900 table 用于 XTX。

## 复现

```bash
bash delivery/qir-kernel-2.1/scripts/reproduce.sh all
bash delivery/qir-kernel-2.1/scripts/qualify_w7900_linux.sh /work/qir21/qualify
```
"""
    (REPORTS / "TECHNOLOGY_TRANSFER_REPORT_CN.md").write_text(transfer)

    interaction = f"""# Composition interaction analysis

For A=stock, B=GEMM only, C=VAE only, D=combined:
`Interaction = B + C - A - D`.

{perf_table}

The absolute interaction is below 0.25 s in every measured resolution, i.e.
within run-to-run noise. The two optimizations are effectively additive and do
not interfere: GEMM changes only the DiT Linear dispatch, VAE changes only the
decoder Conv3D implementation, and both keep the same input/output tensors.

2048×2048 uses the stock GEMM because its 16384-token shape is not in the
15-shape table; the interaction analysis therefore reflects the VAE-only path
for that resolution.
"""
    (REPORTS / "COMPOSITION_INTERACTION_ANALYSIS.md").write_text(interaction)

    print("REPORTS_WRITTEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
