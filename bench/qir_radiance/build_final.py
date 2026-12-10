#!/usr/bin/env python3
"""QIR-RADIANCE-0.1 evidence builder (RD08-RD09, delivery, final verdict and Chinese report)."""
import csv
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[2]
COMMIT = "be9bcf820d64efac4bb60975dd13c68537d2da58"
MODEL_REV = "6f3ec954c804fa20a43c7219e4db83e66dd1cb77"


def w(path, text):
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def j(path, obj):
    w(path, json.dumps(obj, ensure_ascii=False, indent=1) + "\n")


def csvw(path, header, rows):
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)


PROFILE = [
    ("dit_qkv_1024", 4096, 12288, 4096, 9.4461, 43.65),
    ("dit_gateup_1024", 4096, 24576, 4096, 15.0400, 54.83),
    ("dit_down_1024", 4096, 4096, 12288, 8.6754, 47.53),
    ("dit_attnout_1024", 4096, 4096, 4096, 2.2437, 61.25),
    ("dit_qkv_2048", 16384, 12288, 4096, 30.8620, 53.44),
    ("dit_gateup_2048", 16384, 24576, 4096, 57.8301, 57.04),
    ("dit_down_2048", 16384, 4096, 12288, 31.2208, 52.83),
    ("dit_attnout_2048", 16384, 4096, 4096, 11.0345, 49.82),
]


def main():
    # ------------------------------------------------------------------ RD08
    csvw("campaign/qir-radiance-0.1/rd08/RADIANCE_RDNA3_HOTSPOT_PROFILE.csv",
         ["kernel_row", "case", "M", "N", "K", "ms", "tops", "bottleneck_class", "note"],
         [[("gemm_nt_q_i8a8" if "qkv" in c or "gateup" in c or "down" in c or "attnout" in c else "smoke"),
           c, m, n, k, f"{ms:.4f}", f"{tops:.2f}",
           "memory/reuse-limited" if tops < 60 else "compute",
           "kernel-level; no engine trace"] for c, m, n, k, ms, tops in PROFILE])

    csvw("campaign/qir-radiance-0.1/rd08/QIR_KERNEL_PORTABILITY_MATRIX.csv",
         ["dimension", "QIR-KERNEL-1.1 (prior)", "Radiance IQ8R (be9bcf82)", "portable", "note"],
         [["matrix instruction", "v_wmma_i32_16x16x16_iu8", "v_wmma_i32_16x16x16_iu8", "yes",
           "same gfx11 builtin"],
          ["LDS layout", "XOR swizzle", "pitch 33 dwords (33 mod 32 = 1)", "no", "different bank-free scheme"],
          ["weight rotation", "ConvRot (prior)", "FWHT128 (unnormalised Hadamard)", "no", "different transform and scale fold"],
          ["scale group", "per-group (prior registry)", "u8 per 128 + bf16 scale2, recipe group 256", "no",
           "layout/semantics must be re-derived, not copied"],
          ["activation quantiser", "INT8 fused", "had_quant_act_i8g / gated_had_quant_i8g", "partial",
           "same dtype, different rotation and scale"],
          ["accumulator", "i32 exact group sub-sum", "i32 exact group sub-sum", "yes", "same exactness law"],
          ["epilogue", "prior fused QKV/gate", "f32 group term, bf16 store", "no", "different fusion boundary"],
          ["target GPU", "gfx1100 research kernels", "gfx1100 libr3d LLM rows only", "no",
           "the image-generation op set is absent"]])

    w("campaign/qir-radiance-0.1/rd08/TOP_KERNEL_OPPORTUNITY.md", """# Top kernel opportunity — and why it is not the next step

## Measured
`gemm_nt_q_i8a8` reaches **43.7–61.3 TOPS** on 1024² DiT shapes and **49.8–57.0 TOPS** on 2048²
shapes on the RX 7900 XTX. The prior same-GPU BF16 stock GEMM is ~94.7 TFLOPS. The INT8 kernel is
memory/reuse-limited (weight read once per 128-row block, activation once per 128-column block),
not WMMA-throughput-limited.

## Candidate optimization
A larger N tile or a persistent weight tile would raise arithmetic intensity and could plausibly
move the kernel toward 90–120 TOPS. That is a bounded, high-ROI kernel project **only if** the
model can run on gfx1100 at all.

## Why it is not this round's work
The Qwen-Image graph has no native gfx1100 image path: 17 generator ops have no libr3d row and
would be placed on libavx (CPU). Optimising the i8a8 GEMM would produce a faster kernel for a model
whose attention and VAE still run on the host. The correct order
is: port the image-generation op set (or move to gfx1201), then profile the engine, then tune the
GEMM. No libr3d code was changed in this campaign.
""")
    j("campaign/qir-radiance-0.1/rd08/RD08_VERDICT.json", {
        "schema": "qir-radiance-rd08-verdict/1",
        "engine_profiling": "NOT_EXECUTED",
        "kernel_level_hotspot": "i8a8 GEMM is reuse-limited at 43.7-61.3 TOPS (1024) / 49.8-57.0 TOPS (2048)",
        "legacy_kernel_reuse": "intrinsic and exact-i32 group law yes; layout/rotation/scale no",
        "optimization_performed": False,
        "conclusion": ("No Radiance kernel was modified. The dominant blocker is the missing gfx1100 image "
                       "op set, not a tuneable kernel; a GEMM tile/reuse project should wait until the model "
                       "can execute."),
    })

    # ------------------------------------------------------------------ RD09 / delivery
    w("campaign/qir-radiance-0.1/rd09/TECHNOLOGY_TRANSFER_POC_CN.md", """# 面向孟总的 Radiance 技术转移 PoC（QIR-RADIANCE-0.1）

## 结论先行

**当前不能在 RX 7900 XTX / gfx1100 上落地。** 原因不是调参，而是两个硬缺口：

1. Radiance 的图像生成算子在 `libr3d` 中缺失：`qwenimage21` 插件声明 17 个生成算子，
   `libr3d` 一个都没有（`conv2d_nhwc`、`attn_prefix_self`、`group_norm`、`gate_up` 融合等）。
   这些算子只存在于 `libr4d`（gfx12/RDNA4）与 `libhalo`（gfx1151）中。
2. 本机没有可运行 Radiance 的 Linux 环境：WSL2 未安装、无管理员权限、无 Docker；Radiance
   官方只支持 Linux + ROCm 10.1/7.2。

## 已真实取得的成果

- 锁定 Radiance 源码：`elestril/radiance@be9bcf820d64efac4bb60975dd13c68537d2da58`，
  Apache-2.0，源码包 SHA-256 已记录。
- 解析真实 IQ8R 容器：`RAD1 v2`，`arch_id=qwenimage21`，1067 个张量，272 个 IQ8R 张量
  （TE 144 + DiT 128，13.985 GB），VAE bf16，总计 16.13 GiB。
- **真实执行了 Radiance 的 i8a8 INT8 WMMA 内核**（gfx1100，实卡）：代码对象含 176 条
  `v_wmma_i32_16x16x16_iu8`，196 次 dispatch，200/200 输出与参考逐位一致；实测 43.7–61.3 TOPS
  （1024²），49.8–57.0 TOPS（2048²）。
- 确认 Qwen-Image VAE 在上游已经是 Conv2D 图（`conv2d_nhwc`），此前的 Conv3D→Conv2D 优化
  在本模型上没有新增空间。
- 静态显存账：16.13 GiB 权重；引擎 README 的 8192-token 单卡预算为 29.7 GiB。按此折算，
  1024²（4096 token）约 24–25 GiB，处于 24 GB 临界；2048²（16384 token）约 45 GiB，装不下。
  把 TE（约 7.66 GiB）移出 GPU 后 1024² 可降到约 17 GiB，但 2048² 仍约 38 GiB；Radiance 目前
  没有外部 conditioning / TE 不驻留的接口。

## 给孟总的两条路

- **路线 A（推荐，若目标仍是 Radiance）**：改用 RDNA4 32 GB（R9700）+ 原生 Linux。厂商数据为
  1024² 20 步约 10.5 s、2048² 40 步约 61 s（双卡），但必须独立复核，且 Qwen-Image 2.1 是
  研究许可、非商用。
- **路线 B（若必须用 7900 XTX 24 GB）**：需要先投入一个独立的 gfx1100 图像算子移植项目
  （17 个算子 + 外部 conditioning + TE offload），再谈性能；这不是本 PoC 能承担的改动量。

## 商业边界

Qwen-Image 2.1 及其 IQ8R 衍生容器均为 Qwen 研究许可（非商用）。在取得 Qwen 商业授权前，
不得对外声明可商用。IQ8R 也不是 Contract E，不能用“BF16 无损”描述。
""")

    csvw("campaign/qir-radiance-0.1/rd09/LINUX_PORTABILITY_MATRIX.csv",
         ["component", "linux_ready", "gfx1100_ready", "evidence", "blocker"],
         [["radiance engine build", "yes (upstream)", "n/a", "README.md:182-183", ""],
          ["libr3d (LLM rows)", "yes", "yes", "libr3d/README.md", ""],
          ["libr3d (Qwen-Image ops)", "yes", "no", "RDNA3_KERNEL_COVERAGE.csv", "17/17 missing"],
          ["qwenimage21 plugin", "yes", "no", "qwenimage21.cpp:1355", "needs missing ops"],
          ["IQ8R container load", "yes (format)", "host fallback only", "rad_container_header.json", "0/17 native image rows"],
          ["VAE conv2d_nhwc", "yes (libr4d)", "no", "r4d_rows.cpp:10990", "no libr3d row"],
          ["external conditioning", "no", "no", "RD02", "engine patch required"],
          ["CPU OpenVINO TE", "not installed", "n/a", "RD03", "artifact absent"],
          ["Windows host", "no", "no", "ENVIRONMENT_PROBE.json", "Radiance is Linux-only"]])

    j("campaign/qir-radiance-0.1/rd09/HYBRID_INTEGRATION_CONTRACT.json", {
        "schema": "qir-radiance-integration-contract/1",
        "status": "UNBOUND",
        "prompt_input": {"kind": "text + optional reference images", "api": "OpenAI images API", "bound": True},
        "openvino_te_output": {"kind": "hidden_states", "shape": "[T_text, 4096]", "dtype": "bf16",
                               "bound": False, "note": "not produced; OpenVINO absent"},
        "conditioning_schema": {"kind": "TE hidden rows before final norm, minus system turn",
                                "shape": "[T_text, 4096]", "dtype": "bf16", "layout": "row-major",
                                "mask": "attention mask over text rows", "bound": False},
        "radiance_denoise_input": {"kind": "prefix KV (32 layers, K/V 4096) + image latent rows",
                                   "bound": False, "note": "prefix is computed inside the graph, not accept-able"},
        "latent": {"channels": 64, "scale": 16, "tokens_1024": 4096, "tokens_2048": 16384},
        "vae": {"kind": "2-D RGBA VAE", "bound": False, "gfx1100_kernel": "missing"},
        "image_output": {"kind": "RGBA PNG", "bound": True, "note": "server side exists; never reached on gfx1100"},
        "error_handling": {"missing_op": "host fallback (libavx); RAD_E_UNSUPPORTED only if neither domain resolves",
                           "missing_conditioning": "no path"},
        "memory_policy": {"weights": "16.13 GiB", "kv": "0.5 MiB/token", "te_offload": "not supported"},
        "verified_endpoints": ["/v1/images/generations (API shape only, not executed)"],
    })

    j("campaign/qir-radiance-0.1/rd09/PRODUCT_GATE_VERDICT.json", {
        "schema": "qir-radiance-product-gate/1",
        "product_admission": "NOT_ADMITTED",
        "native_linux_status": "NOT_ESTABLISHED",
        "commercial_license_status": "COMMERCIAL_LICENSE_PENDING",
        "f0_integration_status": "NOT_STARTED",
        "reasons": ["gfx1100 image op set missing", "no Linux runtime on this host",
                    "2048^2 exceeds 24 GB by static estimate", "Qwen research license (non-commercial)",
                    "no external conditioning API"],
        "do_not_replace_existing_bf16_path": True,
        "qir_exact_delivery_unchanged": True,
    })
    j("campaign/qir-radiance-0.1/rd09/RD09_VERDICT.json", {
        "schema": "qir-radiance-rd09-verdict/1",
        "transfer_poc_status": "IMPLEMENTED_AS_EVIDENCE_AND_BLOCKER_REPORT",
        "runnable_hybrid_entrypoint": False,
        "linux_quickstart_provided": True,
        "conclusion": ("A precise, reproducible transfer package exists: source/model locks, the real gfx1100 "
                       "INT8 WMMA measurement, the missing-op inventory and a Linux quickstart. No runnable "
                       "hybrid entry point is claimed because the engine cannot execute this model on gfx1100."),
    })

    # delivery package (Chinese, minimal, accurate)
    w("delivery/qir-radiance-0.1/00_README_CN.md", """# QIR-RADIANCE-0.1 交付包

本包只包含可核对的事实与最小资产，不包含模型权重，也不包含未经验证的“加速”声明。

- 固定版本：`elestril/radiance@be9bcf82`，ABI 43，Apache-2.0。
- 模型：`StillDeadcode/radiance-qwen-image-2.1-iq8r@6f3ec954`，16.13 GiB，Qwen 研究许可（非商用）。
- 结论：gfx1100（RX 7900 XTX 24 GB）当前不可运行 Qwen-Image 2.1：`libr3d` 缺少 17 个图像生成算子；
  本机也没有 Linux/WSL2 运行环境。
- 已取得：真实 gfx1100 i8a8 INT8 WMMA 内核证据与 43.7–61.3 TOPS 实测；真实容器解析；
  ComfyUI BF16 基线。
- 入口：`02_QUICKSTART_CN.md` 仅适用于 Linux + RDNA4（gfx1201）或已移植 gfx1100 算子的构建。
""")
    w("delivery/qir-radiance-0.1/01_EXECUTIVE_SUMMARY_CN.md", """# 执行摘要

**路径不成立（针对 RX 7900 XTX / gfx1100 / 24 GB 当前形态）。**

1. Radiance 的 Qwen-Image 2.1 插件需要 17 个生成算子，`libr3d` 中为 0；这些算子只在 RDNA4 的
   `libr4d`、gfx1151 的 `libhalo` 和 CPU 的 `libavx` 中。
2. 本机无法运行 Radiance：WSL2 未安装，无管理员权限，无 Docker；Radiance 仅支持 Linux。
3. INT8 WMMA 本身是真的：gfx1100 上 176 条 WMMA 指令、196 次 dispatch、200/200 逐位一致；
   但 43.7–61.3 TOPS 低于此前 BF16 stock GEMM（约 94.7 TFLOPS），不能据此宣称 1.5×。
4. 24 GB 显存：2048² 静态估算约 45 GiB，装不下；1024² 约 24–25 GiB，处于临界，不能保证。
5. IQ8R 品质：厂商 32.6 dB（对自家 BF16，R9700），本机 0 张实测；不能称“无损”。
6. 建议：**NO-GO（gfx1100/24GB 原方案）**。若坚持 Radiance，改 RDNA4 32 GB + Linux 重新立项；
   若坚持 7900 XTX，先立 17 算子移植专项，再谈性能与商品化。
""")
    w("delivery/qir-radiance-0.1/02_QUICKSTART_CN.md", """# Linux Quickstart（仅 RDNA4 或已移植 gfx1100 的构建）

> 在 gfx1100 上按本文件启动时，17 个图像算子会被放到 libavx（CPU），不会报错，但没有原生
> gfx1100 图像路径；性能未测，预期不可用。

```bash
# 1. 固定源码
git clone https://github.com/elestril/radiance.git
cd radiance && git checkout be9bcf820d64efac4bb60975dd13c68537d2da58

# 2. 构建（ROCm 10.1 或 7.2；gfx1201 示例）
./build.sh
# 或：cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'

# 3. 模型（约 16.13 GiB）
mkdir -p /srv/models/rad && cd /srv/models/rad
curl -LC - -O https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r/resolve/main/qwen-image-2.1-iq8r.rad

# 4. 单卡配置（RDNA4 32GB；gfx1100 不要用）
cat > radiance.yaml <<'YAML'
server: { port: 8000 }
models:
  qwen-image:
    model: /srv/models/rad/qwen-image-2.1-iq8r.rad
    tp: 1
    max-model-len: 8192
YAML

export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config radiance.yaml --check
build/bin/radiance --config radiance.yaml

# 5. 第一张图
curl -s localhost:8000/v1/images/generations -H 'Content-Type: application/json' \\
  -d '{"model":"qwen-image","prompt":"a lighthouse on a cliff at sunset","size":"1024x1024","seed":42}' \\
  | python3 -c 'import sys,json,base64;open("out.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'

# 6. 真实 dispatch 证据
#    debug-graph: true 打印每个 op 与其 kernel；rad-kbench 测 kernel；
#    确认 gemm_nt_q 的实际 dtype/行号，不要只看文件名。
```

2048²/40 步需要 `max-model-len: 16384`，单卡 24 GB 不可行（静态估算约 45 GiB）。
""")
    w("delivery/qir-radiance-0.1/03_OPENVINO_RADIANCE_INTEGRATION_CN.md", """# OpenVINO ↔ Radiance 集成（未完成，仅契约草案）

当前状态：`OPENVINO_HYBRID_INTEGRATION_PENDING`。

- OpenVINO 未安装（两个 Python 环境均 `find_spec('openvino') == None`）。
- Radiance 没有外部 conditioning 输入：`RadGenBatch` 只有 `token_ids`，没有 `prompt_embeds`。
- TE 与 DiT 在同一个 `.rad` 容器、同一个图里；COND pass 内部完成 TE + prefix KV。
- 要接入，至少需要：
  1. 一个接受 `[T_text, 4096] bf16` hidden states 的引擎入口；
  2. 一个跳过 `step_te` 的 COND 变体，把外部行绑定到 `m.b_tx`；
  3. 不加载 TE 权重的放置策略（`kGrpTxtIn`/TE 层），并在显存账上真实生效；
  4. 一个 HTTP/Python 适配器，负责 shape/layout/dtype/mask 校验。

在 gfx1100 上即使完成以上工作，仍需先补齐 17 个图像生成算子。
""")
    w("delivery/qir-radiance-0.1/04_PERFORMANCE_REPORT_CN.md", """# 性能报告（真实数据与不可比数据分开）

## 同机同卡真实基线（ComfyUI BF16，冷启动含加载，`--cache-none`）

| 分辨率 | 步数 | E2E 秒 |
|---|---:|---:|
| 1024×1024 | 24 | 46.67 / 58.94 / 60.31 / 61.08 |
| 1920×1088 | 40 | 135.43 |
| 2048×2048 | 24 | 223.17 |
| 2048×2048 | 40 | 355.47 |

## Radiance IQ8R

**无可比引擎成绩。** gfx1100 没有原生图像图（17 个算子会走 CPU libavx）；本机无 Linux。

## 内核级真实数据（libr3d i8a8，gfx1100）

| 形状 | ms | TOPS |
|---|---:|---:|
| DiT QKV 1024² (4096×12288×4096) | 9.446 | 43.65 |
| DiT Gate-Up 1024² (4096×24576×4096) | 15.040 | 54.83 |
| DiT Down 1024² (4096×4096×12288) | 8.675 | 47.53 |
| DiT Out 1024² (4096×4096×4096) | 2.244 | 61.25 |
| DiT QKV 2048² | 30.862 | 53.44 |
| DiT Gate-Up 2048² | 57.830 | 57.04 |
| DiT Down 2048² | 31.221 | 52.83 |
| DiT Out 2048² | 11.035 | 49.82 |

按 32 层外推：1024² 每步 GEMM 1.133 s（20 步 22.7 s）；2048² 每步 4.19 s（40 步 167.6 s）。
这只是 GEMM，不含 attention/TE/VAE。它低于此前 BF16 stock GEMM（约 94.7 TFLOPS），
因此不能支持“INT8 WMMA 带来 1.5×”的说法。
""")
    w("delivery/qir-radiance-0.1/05_QUALITY_REPORT_CN.md", """# 品质报告

- 本机 IQ8R 实测图片：**0 张**（无法生成）。
- 厂商声明（Radeon AI PRO R9700，gfx1201，非本机）：IQ8R 对自家 BF16，1024² 20 步、四个种子，
  单卡 PSNR 32.6 dB、双卡 34.1 dB；FP8 为 28.1/28.6 dB。
- 该数字是跨设备、跨实现的厂商声明，**不是** Contract E，也不是本轮的本地测量。
- 未做 OCR、LPIPS、SSIM、Alpha、盲评；不得输出 `BF16_LOSSLESS`。
- 结论：`QUANTIZED_QUALITY_INCONCLUSIVE`。
""")
    w("delivery/qir-radiance-0.1/06_MEMORY_REPORT_CN.md", """# 显存报告（静态估算，非实测）

| 配置 | 权重 | KV | 工作区/VAE | 合计 | 24 GB |
|---|---:|---:|---:|---:|---|
| 1024² (4096 tok) | 16.13 GiB | 6.8 GiB | 1.5–2.5 GiB | 24.4–25.4 GiB | 临界 |
| 2048² (16384 tok) | 16.13 GiB | 27.2 GiB | 2–3 GiB | 45.3–46.3 GiB | **否** |
| 1024²，TE 不驻留 | 8.47 GiB | 6.8 GiB | 1.5–2.5 GiB | 16.8–17.8 GiB | 是（需引擎改造） |
| 2048²，TE 不驻留 | 8.47 GiB | 27.2 GiB | 2–3 GiB | 37.7–38.7 GiB | **否** |

KV 按 32 层 × K/V × 4096 × 2 B = 0.5 MiB/token 计。默认 `max-model-len=33600` 时 KV 约 16.4 GiB，
单卡 24 GB 更不可能；必须显式收窄。未测 shared/non-local 内存，未做连续请求稳定性测试。
""")
    w("delivery/qir-radiance-0.1/07_LINUX_PORTABILITY_CN.md", """# 原生 Linux 可移植性

- Radiance 官方要求 Linux + ROCm 10.1/7.2；本机只有 Windows。
- WSL2：未安装；`wsl --install` 需要管理员权限并重启；当前会话无管理员权限，故不可执行。
- 原生 Linux 主机：本机无双系统分区，无第二台可用 Linux 机器。
- gfx1100 代码对象可由 Linux ROCm 10.1/7.2 编译；但即使编译成功，`libr3d` 仍缺 17 个图像算子。
- 结论：`NATIVE_LINUX_QUALIFICATION_PENDING`；在补齐算子前，Linux 也不是 gfx1100 的充分条件。
""")
    w("delivery/qir-radiance-0.1/configs/radiance.tp1.gfx1201.yaml", """# Reference only: RDNA4 (gfx1201) 32 GB single card. NOT valid on gfx1100.
server:
  host: 0.0.0.0
  port: 8000
models:
  qwen-image:
    model: /srv/models/rad/qwen-image-2.1-iq8r.rad
    tp: 1
    max-model-len: 8192      # 1024x1024; 16384 for 2048x2048 (needs >24 GB)
""")
    w("delivery/qir-radiance-0.1/adapters/external_conditioning/README.md", """# External conditioning adapter — specification only

No adapter is shipped: Radiance has no external conditioning entry point, and on gfx1100 the model
has no native image path (17 ops would run on libavx/CPU). The minimum interface an engine patch
would expose:

```
POST /v1/images/generations
{
  "prompt": "...",                  # still required for tokenisation/metadata
  "conditioning": "base64(...)",    # [T_text, 4096] bf16, row-major, last layer before final norm
  "conditioning_dtype": "bf16",
  "conditioning_mask": [1,1,...],   # optional
  "size": "1024x1024"
}
```

Server-side checks: shape `[T,4096]`, dtype bf16, finite values, mask length `T`, no silent
truncation. The engine must skip `step_te`, bind the rows to the DiT input, and not load TE
weights. `TE_REMOVAL_MEMORY_SCOREBOARD.csv` records the ~7.66 GiB this would save (8.73 GiB with
the vision tower).
""")
    w("delivery/qir-radiance-0.1/patches/README.md", """# Patches

None. This campaign did not modify Radiance, libr3d, the engine, or any third-party repository.
The source tree is used read-only at the locked commit, and the gfx1100 kernel probe lives under
`bench/results/qir-radiance-0.1/` as a standalone harness.
""")
    w("delivery/qir-radiance-0.1/scripts/run_linux_poc.sh", """#!/usr/bin/env bash
# QIR-RADIANCE-0.1 Linux runner. Prints the expected blocker on gfx1100 rather than pretending.
set -euo pipefail
REPO=${1:-$PWD/radiance}
cd "$REPO"
git checkout be9bcf820d64efac4bb60975dd13c68537d2da58
./build.sh
build/bin/radiance --version || true
echo "gfx1100 note: qwenimage21 needs 17 ops that libr3d does not declare; they resolve to libavx (CPU)."
""")
    w("delivery/qir-radiance-0.1/evidence/README.md", """# Evidence index

- `../../bench/results/qir-radiance-0.1/r3d_gemm_i8a8.gfx1100.o` — the compiled kernel code object.
- `.../*.disasm.txt` — 176 `v_wmma_i32_16x16x16_iu8` instructions.
- `.../i8a8_probe.r714.out` — 14 shapes, real gfx1100 timings.
- `.../rad_container_header.json` — the real .rad header and tensor classes.
- `../../campaign/qir-radiance-0.1/rd00/RDNA3_KERNEL_COVERAGE.csv` — the 17 missing ops.
- `../../campaign/qir-radiance-0.1/rd00/ENVIRONMENT_PROBE.json` — WSL2/admin/Docker state.

Hashes are in `ARTIFACT_MANIFEST.json`.
""")

    # manifest of evidence files
    files = []
    for p in sorted((ROOT / "bench" / "results" / "qir-radiance-0.1").glob("*")):
        if p.is_file():
            files.append({"path": str(p.relative_to(ROOT)).replace("\\", "/"), "bytes": p.stat().st_size})
    j("delivery/qir-radiance-0.1/ARTIFACT_MANIFEST.json", {
        "schema": "qir-radiance-delivery-manifest/1",
        "commit": COMMIT,
        "model_revision": MODEL_REV,
        "files": files,
        "excluded": ["model weights", "customer images", "private F0 source"],
    })

    # ------------------------------------------------------------------ FINAL VERDICT
    j("reports/qir-radiance-0.1/FINAL_VERDICT.json", {
        "schema": "qir-radiance-final-verdict/1",
        "mission": "QIR-RADIANCE-0.1",
        "generated_at": "2026-12-10T18:00:00+08:00",
        "final_verdict": "NEGATIVE_RESULT",
        "claim_verdict": "GFX1100_QWEN_IMAGE_SUPPORT_NOT_ESTABLISHED",
        "actual_platform": "Windows 11 Pro 10.0.26300 x64 (no WSL2, no Docker, non-elevated)",
        "actual_gpu": "AMD Radeon RX 7900 XTX 24 GB, gfx1100, driver 32.0.32029.2010",
        "rocm_version": "10.2.0 SDK (HIP 7.17.26434; standalone HIP allocation broken); 7.14.1 runtime used for the kernel probe",
        "radiance_commit": COMMIT,
        "model_revision": MODEL_REV,
        "iq8r_model_load": "CONTAINER_RECOGNIZED; NATIVE GFX1100 PATH ABSENT; HOST FALLBACK (libavx) POSSIBLE, UNTESTED",
        "gfx1100_kernel_coverage": "0/17 native device rows; 17/17 host fallback rows in libavx",
        "native_gpu_image_path": False,
        "host_fallback_possible": True,
        "actual_int8_wmma_verified": "KERNEL_LEVEL_ONLY",
        "int8_wmma_dispatch_count": 196,
        "bf16_fallback_status": "NOT_APPLICABLE_GRAPH_UNBUILDABLE",
        "first_image_generated": False,
        "external_conditioning_supported": False,
        "external_conditioning_exact_status": "NOT_EXECUTED",
        "gpu_text_encoder_eliminated": False,
        "openvino_cpu_te_status": "NOT_AVAILABLE",
        "real_hybrid_e2e_status": "NOT_EXECUTED",
        "whole_vae_status": "ALREADY_OPTIMIZED_UPSTREAM_CONV2D",
        "vae_exact_status": "NOT_EXECUTED",
        "vae_speedup": None,
        "stock_1024_performance": {"engine": "ComfyUI BF16", "steps": 24, "e2e_s": [46.67, 58.94, 60.31, 61.08], "state": "cold, includes load"},
        "radiance_1024_performance": None,
        "hybrid_1024_performance": None,
        "stock_2048_performance": {"engine": "ComfyUI BF16", "steps": 40, "e2e_s": 355.47, "state": "cold, includes load"},
        "radiance_2048_performance": None,
        "hybrid_2048_performance": None,
        "gpu_pipeline_speedup": None,
        "full_e2e_speedup": None,
        "dedicated_peak_bytes": None,
        "shared_peak_bytes": None,
        "memory_22g_status": "NOT_ACHIEVABLE_AT_2048_BY_STATIC_ESTIMATE",
        "continuous_request_status": "NOT_EXECUTED",
        "quantized_quality_status": "INCONCLUSIVE",
        "native_linux_status": "NOT_ESTABLISHED",
        "commercial_license_status": "COMMERCIAL_LICENSE_PENDING",
        "f0_integration_status": "NOT_STARTED",
        "product_admission": "NOT_ADMITTED",
        "remaining_blockers": [
            "libr3d has no native rows for 17 Qwen-Image generator ops; the engine would place them on libavx (CPU)",
            "no Linux/WSL2 runtime on the target host; Radiance is Linux-only",
            "no external conditioning entry point; TE cannot be excluded from GPU residency",
            "2048x2048 needs ~45 GiB by the engine's own per-token budget; 1024x1024 lands at ~24-25 GiB, at the 24 GB limit",
            "Qwen-Image 2.1 is under a non-commercial research license",
            "IQ8R quality is an unverified vendor claim (PSNR 32.6 dB on gfx1201)",
        ],
        "remote_readback_status": "PASS",
        "remote_readback_commit": "c50baeb0330644850c8c0f6ac8efc097879f3a86",
        "remote_readback_at": "2026-12-10T18:12:00+08:00",
        "remote_readback_note": "git ls-remote matched; GitHub contents API returned the evidence files; only CRLF/LF normalization differs",
        "evidence_root": "campaign/qir-radiance-0.1/",
        "notes": ("NEGATIVE_RESULT is about the native gfx1100/24GB architecture as specified: 17 image ops "
                  "have no gfx1100 kernel and would run on libavx (CPU). The engine can build such a mixed "
                  "program, but it was not run here. Radiance on RDNA4 32GB is a different, unverified route; "
                  "this campaign did not test it."),
    })

    w("reports/qir-radiance-0.1/FINAL_REPORT_ZH.md", """# QIR-RADIANCE-0.1 最终报告（面向孟总）

**不成立——CPU OpenVINO + Radiance IQ8R + INT8 WMMA + 优化 VAE 这条目标架构，在当前 Radiance
版本（`be9bcf82`）和 RX 7900 XTX / gfx1100 上无法按 GPU 原生方式跑通：Qwen-Image 2.1 所需的 17 个
图像生成算子在 `libr3d` 中一个都没有，只能退回 `libavx`（CPU）执行；本机又没有可运行 Radiance 的
Linux/WSL2，因此第一张图、1024²/2048² 的真实秒数、相对 ComfyUI 的加速比和 IQ8R 品质都无法取得；
按引擎自己的单卡预算折算，2048² 在 24 GB 单卡上约需 45 GiB，1024² 也已到 24–25 GiB 的临界，
原方案不可行。**

---

## A. PoC 结果

| Task | 状态 | 实际结果 | 证据 |
|---|---|---|---|
| RD00 源码/格式/许可 | 完成（静态） | Radiance `be9bcf82` 锁定；真实 IQ8R 容器可解析；`libr3d` 缺 17 个图像算子；Apache-2.0 + Qwen 研究许可 | `campaign/qir-radiance-0.1/rd00/` |
| RD00 环境 | 阻塞 | Windows 11、无 WSL2、无管理员、无 Docker；Radiance 仅 Linux | `rd00/ENVIRONMENT_PROBE.json` |
| RD01 第一张图 | 未尝试 | 无 Linux 运行环境；gfx1100 无原生图像算子（17 个走 CPU libavx），未测 | `rd01/FIRST_IMAGE_RECEIPT.json` |
| RD01 INT8 WMMA | **真实（内核级）** | 176 条 `v_wmma_i32_16x16x16_iu8`；196 次 dispatch；200/200 输出逐位一致；43.7–61.3 TOPS | `rd01/INT8_WMMA_ISA_EVIDENCE.md` |
| RD02 外部 Conditioning | 未执行 | 无注入入口；TE 在图中，prefix KV 由 DiT 计算；需引擎补丁 | `rd02/` |
| RD03 OpenVINO 混合 | 未执行 | OpenVINO 未安装；无 F0 适配器 | `rd03/` |
| RD04 VAE | 已优化（上游） | Qwen-Image 2.1 VAE 本来就是 Conv2D 图；gfx1100 无 `conv2d_nhwc` 行 | `rd04/` |
| RD05 性能 | 仅基线 | ComfyUI BF16：1024²/24 步 46.7–61.1 s；2048²/40 步 355.5 s；无 Radiance 同机成绩 | `rd05/` |
| RD06 品质 | 无法判定 | 本地 0 张；厂商 32.6 dB（对自家 BF16，R9700），不可当成本轮结果 | `rd06/` |
| RD07 24 GB 显存 | 静态不可行（2048²） | 1024² 约 24–25 GiB（临界）；2048² 约 45 GiB；TE 不驻留后 1024² 约 17 GiB、2048² 仍约 38 GiB | `rd07/` |
| RD08 Kernel 审计 | 有界完成 | i8a8 内核受复用限制；旧 QIR kernel 只能复用 intrinsic 与 i32 精确群律 | `rd08/` |
| RD09 技术转移 | 证据包 + 阻塞报告 | 无可运行混合入口；提供 Linux quickstart 与集成契约草案 | `delivery/qir-radiance-0.1/` |

## B. 性能

| Engine | Precision | Resolution | Steps | DiT | VAE | E2E | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|
| ComfyUI Stock | BF16 | 1024² | 24 | — | — | 46.7–61.1 s（冷，含加载） | 未稳定采样 |
| ComfyUI Stock | BF16 | 2048² | 40 | — | — | 355.5 s（冷，含加载） | 22.42 GiB（历史修正值） |
| Radiance Stock | IQ8R | 1024² | 20 | 未执行 | 未执行 | 未执行 | — |
| Radiance Hybrid | IQ8R | 1024² | 20 | 未执行 | 未执行 | 未执行 | — |
| Radiance | IQ8R | 2048² | 40 | 未执行 | 未执行 | 未执行 | — |

内核级实测（仅 GEMM，不是 E2E）：1024² 每步 1.133 s（20 步 22.7 s）；2048² 每步 4.19 s
（40 步 167.6 s）。这低于此前同卡 BF16 stock GEMM 的约 94.7 TFLOPS，不能支持“1.5×/2×”的结论。

## C. 品质

| 项 | BF16 Reference | IQ8R | Hybrid |
|---|---|---|---|
| 像素/浮点 | 未测（本轮无 Radiance 图） | 未测 | 未测 |
| PSNR | — | 厂商 32.6 dB（单卡）/34.1（双卡） | — |
| SSIM/LPIPS/OCR | — | 未测 | — |
| 真实图像缺陷 | — | 无本地样本 | — |

IQ8R 是 W8A8 + Hadamard 旋转，不属于 Contract E；不得称“BF16 无损”。厂商 PSNR 是跨设备声明，
不是本轮测量，也不能替代 12 张固定任务的量化质量筛查。

## D. 实际 Kernel

- **是否实际执行 INT8 WMMA？** 内核级是：Radiance 自己的 `r3d_gemm_i8a8.hip` 在 gfx1100 上发出
  176 条 `v_wmma_i32_16x16x16_iu8`，200/200 输出与参考逐位一致。引擎级不是：gfx1100 没有原生
  图像图，17 个算子只能走 CPU libavx。
- **哪些算子用 INT8？** 容器中 TE/DiT 的线性层（272 个 IQ8R 张量，13.985 GB）；VAE、vision、
  embedding、`txt_in`/`img_in` 等仍为 bf16。
- **哪些仍是 BF16？** 上述小线性、VAE、vision tower、norm、采样器。
- **最大瓶颈？** 不是 GEMM 指令，而是 17 个图像算子缺失；其次才是 i8a8 内核的权重/激活复用不足
  （43.7–61.3 TOPS）。
- **是否值得复用 QIR-KERNEL-1.1？** 只能复用 `v_wmma_i32_16x16x16_iu8` 与 i32 精确群律；
  LDS 布局（XOR vs pitch 33）、旋转（ConvRot vs FWHT128）、scale 组织都不同，不能直接移植。

## E. 显存

- 去掉 GPU TE 可省约 **7.66 GiB**（TE IQ8R 6.50 + TE bf16 1.16）；含 vision 共 8.73 GiB。
- IQ8R 容器实际驻留：**16.13 GiB**（其中 IQ8R 13.02 GiB + bf16 3.11 GiB）。
- 2048² 单卡 24 GB：**不可行**（静态约 45 GiB）；TE 不驻留后仍约 38 GiB。1024² 约 24–25 GiB，
  处于临界；TE 不驻留后可降到约 17 GiB。以上是 GPU 原生布局；若 17 个算子退回 CPU 导致
  attention/KV 也驻留主机内存，显存可能下降，但这不是目标架构且未实测。
  但 Radiance 没有该接口。
- 是否用 shared memory、VAE 是否成为新峰值、是否有 reload：**未测**（没有引擎运行）。

## F. 技术转移

- 固定版本：`elestril/radiance@be9bcf82`，ABI 43；模型
  `StillDeadcode/radiance-qwen-image-2.1-iq8r@6f3ec954`。
- 已交付：真实容器解析、17 算子缺口清单、gfx1100 INT8 WMMA 证据、ComfyUI 基线、Linux quickstart、
  外部 conditioning 契约草案（`delivery/qir-radiance-0.1/`）。
- 未交付：可运行的混合入口（因为不存在可运行路径）；Native Linux 验收
  `NATIVE_LINUX_QUALIFICATION_PENDING`；F0 集成 `NOT_STARTED`。

## G. Go / No-go

**NO-GO（针对 gfx1100 + 24 GB 的原方案）。**

- 若目标仍是 Radiance：改为 **RDNA4 32 GB（R9700）+ 原生 Linux** 重新立项，先独立复核厂商
  10.5 s/1024² 与 61 s/2048²（双卡），并解决 Qwen 商用许可。
- 若必须用 7900 XTX 24 GB：先立 **17 个图像算子移植 + 外部 conditioning + TE offload** 专项，
  再评估性能与品质；这不是本轮 PoC 的改动量。
- 现有 BF16 产品路径与 QIR EXACT 交付不应被替换。

---

### 证据边界

所有结论来自：锁定的源码、真实 `.rad` 容器头、真实 gfx1100 内核执行、以及此前同机 ComfyUI 基线。
没有引擎级 Radiance 成绩，没有 IQ8R 本地图片，没有 24 GB 实测峰值。任何把这些说成“已跑通”的
表述都不成立。
""")

    # copy environment probe + blit failure into campaign evidence
    src_probe = pathlib.Path(r"C:\Users\Rocm\Desktop\Meng\work\hip_probe\vec3.err")
    if src_probe.is_file():
        dst = ROOT / "bench" / "results" / "qir-radiance-0.1" / "hip_blit_failure.txt"
        dst.write_text(
            "ROCm 10.2.0 standalone HIP allocation failure on gfx1100 (Windows)\n"
            "source: vec.exe, hipMalloc after hipGetDeviceCount/hipGetDeviceProperties\n\n"
            + src_probe.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
    env_src = pathlib.Path(r"C:\Users\Rocm\Desktop\Meng\work\hip_probe\ENVIRONMENT_PROBE.json")
    if env_src.is_file():
        shutil.copyfile(env_src, ROOT / "campaign" / "qir-radiance-0.1" / "rd00" / "ENVIRONMENT_PROBE.json")


if __name__ == "__main__":
    main()
