#!/usr/bin/env python3
"""QIR-RADIANCE-0.1 evidence builder (RD02-RD07)."""
import csv
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
COMMIT = "be9bcf820d64efac4bb60975dd13c68537d2da58"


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


def main():
    # ------------------------------------------------------------------ RD02
    j("campaign/qir-radiance-0.1/rd02/CONDITIONING_CONTRACT.json", {
        "schema": "qir-radiance-conditioning-contract/1",
        "engine": f"radiance@{COMMIT}",
        "arch_plugin": "arch/qwenimage21/qwenimage21.cpp",
        "status": "SOURCE_DERIVED_NOT_RUNTIME_MEASURED",
        "stages": {
            "tokenizer": {
                "source": "container RadVocabHeader (BPE), Qwen chat template",
                "prompt": "text supplied to /v1/images/generations; the core tokenises it",
                "system_turn": "fixed 'Comprehend and analyze the provided prompt.' dropped by drop_prefix",
                "not_an_embedding_input": True,
            },
            "text_encoder": {
                "model": "Qwen3-VL-8B-Instruct, 36 layers, hidden 4096, 32 heads / 8 KV heads, head_dim 128",
                "output": "last layer BEFORE the final norm, minus the 14-token system turn",
                "source_lines": "qwenimage21.cpp:268-433, :1032-1073",
            },
            "dit_conditioning": {
                "path": "TE hidden rows -> txt_in (RMSNorm[1+w], linear, gelu-tanh, linear) -> DiT blocks at t=0 -> prefix KV",
                "source_lines": "qwenimage21.cpp:407-433, :715, :925-940, :1254-1272",
                "tensor_shape_expected": "[T_text, 4096] bf16 before txt_in; prefix K/V per block [T_prefix, 4096]",
                "runtime_measured": False,
            },
            "prefix_kv_cache": {
                "layers": 32,
                "k_v": 2,
                "width": 4096,
                "dtype": "bf16 (KV cache dtype option i8 exists for LLMs, not verified for qwenimage21)",
                "consumed_by": "DENOISE pass, image rows attend to the cached prefix",
            },
            "image_latents": {
                "vae": "2-D RGBA VAE, 64 latent channels, 16x down",
                "tokens_per_image": "pixels / 1024 * 4 latent tokens (1024x1024 -> 4096; 2048x2048 -> 16384)",
            },
        },
        "external_injection": {
            "supported": False,
            "batch_fields": ["token_ids", "src", "rope", "seg_h", "seg_bidi_h", "seg_cu", "slot_mapping",
                             "px", "px_h", "px_cu", "inp_mask", "sigma", "sigma_next", "cfg", "pair",
                             "lane", "flags", "seed", "cu_seqlens"],
            "embedding_fields": [],
            "api_surface": "OpenAI images API: prompt + up to 10 reference images + mask; no embeddings field",
            "minimum_adapter": [
                "new RadGenBatch/engine field for the TE hidden rows (or prefix K/V)",
                "a COND variant that skips step_te and binds the external rows to m.b_tx",
                "a weight-placement policy that never loads the TE (kGrpTxtIn / TE layers)",
                "an HTTP or Python entry point that accepts the tensor",
            ],
            "changes_required_outside_plugin": True,
            "estimated_scope": "engine change in abi/rad_builder.h, core/gen driver and the plugin; not a config flag",
        },
        "separation": {
            "te_output": "hidden_states before final norm",
            "dit_conditioning": "txt_in(hidden)",
            "dit_prefix_kv": "per-block K/V computed at t=0 from the conditioning rows",
            "warning": "the three are not interchangeable; injecting a TE tensor is not injecting a prefix KV",
        },
    })

    j("campaign/qir-radiance-0.1/rd02/INTERNAL_VS_EXTERNAL_EXACT.json", {
        "schema": "qir-radiance-internal-vs-external/1",
        "status": "NOT_EXECUTED",
        "reason": "the engine cannot run on this host and has no external conditioning input",
        "A_internal": {"status": "NOT_EXECUTED"},
        "B_external": {"status": "NOT_EXECUTED"},
        "compared": [],
        "exact_target": "bit-identical A/B (Contract E for the VAE/data-layout subset; Contract R for IQ8R)",
    })

    j("campaign/qir-radiance-0.1/rd02/GPU_TE_ELIMINATION_RECEIPT.json", {
        "schema": "qir-radiance-gpu-te-elimination/1",
        "status": "NOT_EXECUTED",
        "gpu_te_eliminated": False,
        "reason": "no external conditioning path and no placement option; the engine cannot run here",
        "te_weight_groups": {"kGrpTxtIn": 1000, "note": "TE layers 0.. are movement units; no text-encoder-placement option exists"},
        "static_savings_if_te_never_loaded_gib": 7.66,
    })

    csvw("campaign/qir-radiance-0.1/rd02/TE_REMOVAL_MEMORY_SCOREBOARD.csv",
         ["component", "tensors", "bytes", "gib", "removable_in_t2i", "measured"],
         [["TE IQ8R linears", 144, 6975700992, 6.50, True, False],
          ["TE bf16 (embedding etc.)", 145, 1245267968, 1.16, True, False],
          ["vision tower bf16", 351, 1152776672, 1.07, True, False],
          ["DiT IQ8R", 128, 7009468416, 6.53, False, False],
          ["DiT bf16 (txt_in/img_in/t_mlp/...)", 70, 204488704, 0.19, False, False],
          ["VAE bf16", 226, 661974376, 0.62, False, False]])

    j("campaign/qir-radiance-0.1/rd02/RD02_VERDICT.json", {
        "schema": "qir-radiance-rd02-verdict/1",
        "conditioning_contract_derived": True,
        "external_conditioning_supported": False,
        "external_conditioning_exact_status": "NOT_EXECUTED",
        "gpu_text_encoder_eliminated": False,
        "te_static_memory_saving_gib": 7.66,
        "te_plus_vision_gib": 8.73,
        "conclusion": ("External conditioning is the architecturally correct way to remove ~7.66 GiB of TE "
                       "residency (8.73 GiB with the vision tower) and make 1024x1024 comfortable in 24 GB, "
                       "but Radiance has no injection path: the conditioning is produced inside the graph and "
                       "the prefix KV is computed by the DiT. An engine patch is required before any A/B can "
                       "be attempted."),
    })

    # ------------------------------------------------------------------ RD03
    j("campaign/qir-radiance-0.1/rd03/OPENVINO_TE_ENVIRONMENT.json", {
        "schema": "qir-radiance-openvino-env/1",
        "status": "NOT_AVAILABLE",
        "openvino_installed": False,
        "checked_interpreters": [
            r"C:\Users\Rocm\Desktop\Meng\envs\qir-native-rocm102\Scripts\python.exe",
            r"C:\Users\Rocm\Desktop\image\phase2-comfyui\.venv\Scripts\python.exe",
        ],
        "f0_private_adapter_accessible": False,
        "model_revision": "UNKNOWN",
        "tokenizer": "container BPE (Qwen template)",
        "cpu_device": "Intel Core i7-13700K",
        "reason": "no OpenVINO runtime and no authorised F0 adapter in this environment",
    })
    csvw("campaign/qir-radiance-0.1/rd03/OPENVINO_CONDITIONING_COMPARISON.csv",
         ["source", "shape", "dtype", "max_abs", "rmse", "cosine", "nonfinite", "mask_identity", "status"],
         [["radiance_native_te", "", "", "", "", "", "", "", "NOT_EXECUTED"],
          ["reference_te", "", "", "", "", "", "", "", "NOT_EXECUTED"],
          ["openvino_cpu_te", "", "", "", "", "", "", "", "NOT_AVAILABLE"]])
    j("campaign/qir-radiance-0.1/rd03/HYBRID_FIRST_IMAGE_RECEIPT.json", {
        "schema": "qir-radiance-hybrid-image/1",
        "status": "NOT_GENERATED",
        "pipeline": "prompt -> CPU OpenVINO TE -> external conditioning -> Radiance IQ8R DiT -> VAE",
        "blockers": ["no OpenVINO", "no external conditioning", "no gfx1100 image kernels", "no Linux runtime"],
    })
    j("campaign/qir-radiance-0.1/rd03/HYBRID_E2E_TIMING.json", {
        "schema": "qir-radiance-hybrid-timing/1",
        "status": "NOT_EXECUTED",
        "stages": {},
    })
    j("campaign/qir-radiance-0.1/rd03/RD03_VERDICT.json", {
        "schema": "qir-radiance-rd03-verdict/1",
        "openvino_cpu_te_status": "NOT_AVAILABLE",
        "real_hybrid_e2e_status": "NOT_EXECUTED",
        "marker": "OPENVINO_HYBRID_INTEGRATION_PENDING",
        "conclusion": "No hybrid path is claimed; the frozen-conditioning GPU pipeline was not run either (RD02).",
    })

    # ------------------------------------------------------------------ RD04
    w("campaign/qir-radiance-0.1/rd04/RADIANCE_VAE_SOURCE_RCA.md", """# Radiance VAE source RCA — Qwen-Image 2.1

## Finding: `ALREADY_OPTIMIZED` (upstream)

`arch/qwenimage21/qwenimage21.cpp:22` describes the decoder as "a 2-D VAE, 64 latent channels,
16x down, RGBA in and out". The VAE is built from `arch/common/rad_vae2d.h`, whose every
convolution emits the **`conv2d_nhwc`** op (`rad_vae2d.h:113`). The `Vae` struct defaults to
`VAE_CONV_2D` (`:72`); `qwenimage21` never sets `form = VAE_CONV_CAUSAL`. There is therefore no
T=1 Conv3D redundancy to remove for this model: the Conv3D→Conv2D specialization that the prior
QIR work established is **already the upstream graph here**.

`VAE_CONV_CAUSAL` exists only for models whose checkpoints store causal 3-D kernels (Anima, Krea 2,
Wan); it runs the last temporal tap on one frame. Qwen-Image 2.1 does not take that path.

## What is missing on gfx1100

`libr3d` declares **no `conv2d_nhwc` row** (and no `group_norm`, `l2norm_chan`, `attn_dense` or
`gemm_nt_bias`). The op is implemented in `libr4d/r4d_gen.hip:1485` / `r4d_rows.cpp:10990` for
gfx12 and in `libavx` for the host. A gfx1100 VAE decode therefore cannot be dispatched at all.
`RD04` cannot produce a decoder A/B on this GPU even though the graph is already 2-D.

## Consequence

- No new VAE optimization is claimed by this campaign.
- The prior QIR Conv3D→Conv2D result remains a separate contribution; it does not apply here.
- If gfx1100 image support is ever ported, `conv2d_nhwc` is one of the 17 ops that must come with it.
""")
    csvw("campaign/qir-radiance-0.1/rd04/VAE_OPERATOR_INVENTORY.csv",
         ["op", "role", "libr3d", "libr4d", "libhalo", "libavx", "gfx1100_status"],
         [["conv2d_nhwc", "VAE convolution", 0, 2, 2, 8, "MISSING"],
          ["group_norm", "VAE GroupNorm", 0, 6, 6, 7, "MISSING"],
          ["l2norm_chan", "mid-block channel norm", 0, 2, 2, 4, "MISSING"],
          ["attn_dense", "mid-block single-head attention", 0, 21, 19, 9, "MISSING"],
          ["gemm_nt_bias", "1x1 linear with bias", 0, 3, 3, 6, "MISSING"],
          ["add", "residual add", 4, 23, 22, 21, "PRESENT"],
          ["mul", "elementwise", 4, 17, 16, 16, "PRESENT"]])
    j("campaign/qir-radiance-0.1/rd04/VAE_WHOLE_DECODER_EXACT.json", {
        "schema": "qir-radiance-vae-exact/1",
        "status": "NOT_EXECUTED",
        "reason": "no gfx1100 conv2d_nhwc/group_norm/attn_dense rows; no engine run",
        "upstream_form": "VAE_CONV_2D (already Conv2D)",
    })
    csvw("campaign/qir-radiance-0.1/rd04/VAE_PERFORMANCE_SCOREBOARD.csv",
         ["arm", "latency_ms", "peak_mib", "float_exact", "rgba_exact", "status"],
         [["stock_radiance_vae_gfx1201", "", "", "", "", "NOT_EXECUTED"],
          ["optimized_radiance_vae", "", "", "", "", "NOT_APPLICABLE_ALREADY_2D"],
          ["gfx1100_radiance_vae", "", "", "", "", "NOT_EXECUTABLE_MISSING_KERNELS"]])
    j("campaign/qir-radiance-0.1/rd04/RD04_VERDICT.json", {
        "schema": "qir-radiance-rd04-verdict/1",
        "whole_vae_status": "ALREADY_OPTIMIZED_UPSTREAM",
        "vae_exact_status": "NOT_EXECUTED",
        "vae_speedup": None,
        "gfx1100_vae_executable": False,
        "conclusion": ("Radiance's Qwen-Image 2.1 VAE is already a Conv2D graph, so the prior Conv3D->Conv2D "
                       "opportunity has no target. The gfx1100 kernel library cannot dispatch its convolutions "
                       "at all, so no decoder A/B is possible here."),
    })

    # ------------------------------------------------------------------ RD05
    comfy = [
        ["A", "ComfyUI Stock BF16", "bf16", "1024x1024", 24, 46.67, "", "", "cold E2E incl. model load; --cache-none", "2"],
        ["A", "ComfyUI Stock BF16", "bf16", "1024x1024", 24, 58.94, "", "", "cold E2E incl. model load; --cache-none", "2"],
        ["A", "ComfyUI Stock BF16", "bf16", "1024x1024", 24, 60.31, "", "", "cold E2E incl. model load; --cache-none", "2"],
        ["A", "ComfyUI Stock BF16", "bf16", "1024x1024", 24, 61.08, "", "", "cold E2E incl. model load; --cache-none", "2"],
        ["A", "ComfyUI Stock BF16", "bf16", "2048x2048", 24, 223.17, "", "", "cold E2E incl. model load", "2"],
        ["A", "ComfyUI Stock BF16", "bf16", "2048x2048", 40, 355.47, "", "", "cold E2E incl. model load", "2"],
        ["A", "ComfyUI Stock BF16", "bf16", "1920x1088", 40, 135.43, "", "", "cold E2E incl. model load", "2"],
        ["C", "Radiance Stock IQ8R", "iq8r", "1024x1024", 20, "", "", "", "NOT_EXECUTED: no Linux runtime; no gfx1100 image kernels", ""],
        ["D", "Radiance external conditioning", "iq8r", "1024x1024", 20, "", "", "", "NOT_EXECUTED: no injection path", ""],
        ["E", "Radiance + CPU OpenVINO", "iq8r", "1024x1024", 20, "", "", "", "NOT_EXECUTED: OpenVINO absent", ""],
        ["C", "Radiance Stock IQ8R", "iq8r", "2048x2048", 40, "", "", "", "NOT_EXECUTED", ""],
        ["D", "Radiance external conditioning", "iq8r", "2048x2048", 40, "", "", "", "NOT_EXECUTED", ""],
    ]
    csvw("campaign/qir-radiance-0.1/rd05/RADIANCE_COMFYUI_SCOREBOARD.csv",
         ["arm", "engine", "precision", "resolution", "steps", "e2e_s", "dit_s", "vae_s", "note", "src_evidence"],
         comfy)

    raw = []
    for tag, res, steps, sec, sha in [
        ("bf16_1024_s24", "1024x1024", 24, 61.07653856277466, "b7f1b73db6bbcfdfd486cc5e652493f0d3e15e13dd18ab9583ca2bcd8d0e6bbc"),
        ("bf16_1024_s24_cold", "1024x1024", 24, 46.66945958137512, "68b796cb41ebe1fb3b069dae08c075e676ec756a9dc9c13e98c8f562ece82b36"),
        ("bf16_1024_s24_a", "1024x1024", 24, 58.943655490875244, "ca82d7cf41a0221e2cc1058240d6e3c44f31f7d85854cbb3ff16232702a8a774"),
        ("bf16_1024_s24_b", "1024x1024", 24, 60.309284687042236, "fb5ff2ed7a03e5fd82a8dd548646cd86517f6fb5ad6d7905df30012c41c91732"),
        ("bf16_2048_s24", "2048x2048", 24, 223.17050504684448, "d5abaf905efd12224fc1e6cdf11abbbcc3be03b1866a87e2bbfb0c507a9e1c37"),
        ("bf16_2048_s40", "2048x2048", 40, 355.46603417396545, "19325143adaf21362add229e9c7dfacbd539bc12cb97d8b5189079c0c3872dcd"),
        ("bf16_1920x1088_s40", "1920x1088", 40, 135.4312562942505, "68cf3a2a68ab4a51e20a9eebf3848c90c526f8557b3b8e9589acab195a4144c4"),
    ]:
        raw.append(json.dumps({
            "source": "prior campaign QIR-XTX-1.0 X01 (same GPU, same host)",
            "tag": tag, "resolution": res, "steps": steps, "e2e_s": sec, "image_sha256": sha,
            "attention_mode": "comfyui-default(QIR_SDP unset)", "seed": 42,
            "prompt": "A cinematic photo of a red panda sitting on a mossy rock in a misty forest, soft morning light, ultra detailed",
            "evidence": "repo/campaign/qir-xtx-1.0/windows_native/X01/full_model_runs.jsonl",
        }, ensure_ascii=False))
    w("campaign/qir-radiance-0.1/rd05/PERFORMANCE_RAW_SAMPLES.jsonl", "\n".join(raw) + "\n")

    w("campaign/qir-radiance-0.1/rd05/PERFORMANCE_ATTRIBUTION.md", f"""# Performance attribution — what can and cannot be claimed

**No engine-level Radiance number exists for this GPU.** Radiance cannot run on this host, and its
gfx1100 library has no native rows for 17 Qwen-Image ops (they would fall back to libavx/CPU). The
only same-device measurements are the ComfyUI BF16 baseline (prior QIR-XTX-1.0 X01) and the
kernel-level libr3d i8a8 probe.

## Baseline (same GPU, same host)
ComfyUI BF16, `--cache-none`, E2E including model load:

| resolution | steps | E2E s |
|---|---:|---:|
| 1024x1024 | 24 | 46.67 / 58.94 / 60.31 / 61.08 |
| 1920x1088 | 40 | 135.43 |
| 2048x2048 | 24 | 223.17 |
| 2048x2048 | 40 | 355.47 |

Prior corrected peak for the 2048² path: **22.42 GiB** dedicated (QIR-XTX-1.1 R00 correction).

## Kernel-level projection (not an engine result)
Summing the four DiT GEMMs at 1024² (35.41 ms/block) over 32 blocks gives **1.133 s/step**, i.e.
**22.7 s for 20 steps of GEMM alone**, before attention, TE, VAE and sampling. At 2048² the four
GEMMs are 130.95 ms/block, **4.19 s/step**, i.e. **167.6 s for 40 steps of GEMM alone**.
These projections use the untuned kernel; the engine's tune cache may improve them, but the
measured 43.7–61.3 TOPS is below the prior BF16 stock GEMM (~94.7 TFLOPS), so INT8 WMMA does not
by itself deliver a 1.5x engine win.

## Attribution ledger
1. External conditioning VRAM: **~8.22 GiB** of TE+embedding can be removed in theory (RD02), enough
   to matter at 2048²; **not implemented, not measured**.
2. CPU OpenVINO TE: **not installed**, no E2E.
3. IQ8R + Radiance: **not measured**; vendor card claims 10.5 s at 1024²/20 steps on a 32 GB R9700,
   a different GPU/engine/runtime.
4. Same-precision engine delta: **not measurable** (no Radiance arm).
5. VAE optimization: **no target**, already Conv2D (RD04).

## Verdict
No speedup is claimed. A 1.5x or 2x target cannot be evaluated on gfx1100 until the image op set is
ported and a Linux host exists.
""")

    w("campaign/qir-radiance-0.1/rd05/COLD_WARM_E2E_REPORT.md", """# Cold / warm E2E — what the prior baseline actually shows

The prior X01 runs used ComfyUI with `--cache-none`: every request re-ran every node, so the
`wall_s` values include model load and are **cold E2E**, not steady-state sampling. The one
`warm` run (1.30 s) was fully cached (`execution_cached` lists every node) and is not a sampling
measurement. There is no warm Radiance sample because Radiance never ran.

| tag | wall_s | interpretation |
|---|---:|---|
| bf16_1024_s24 | 61.08 | cold E2E |
| bf16_1024_s24_cold | 46.67 | cold E2E, second load |
| bf16_1024_s24_a | 58.94 | cold E2E |
| bf16_1024_s24_b | 60.31 | cold E2E |
| bf16_1024_s24_warm | 1.30 | all nodes cached; invalid as sampling time |
| bf16_2048_s40 | 355.47 | cold E2E |
| bf16_1920x1088_s40 | 135.43 | cold E2E |

Any comparison with the vendor's Radiance 10.5 s (model resident, 32 GB R9700) would be
cross-engine, cross-GPU and cross-load-state; it is not computed.
""")

    j("campaign/qir-radiance-0.1/rd05/RD05_VERDICT.json", {
        "schema": "qir-radiance-rd05-verdict/1",
        "stock_1024_performance": "46.67-61.08 s E2E (ComfyUI BF16, 24 steps, cold, includes load)",
        "radiance_1024_performance": "NOT_EXECUTED",
        "hybrid_1024_performance": "NOT_EXECUTED",
        "stock_2048_performance": "355.47 s E2E (ComfyUI BF16, 40 steps, cold)",
        "radiance_2048_performance": "NOT_EXECUTED",
        "hybrid_2048_performance": "NOT_EXECUTED",
        "gpu_pipeline_speedup": None,
        "full_e2e_speedup": None,
        "conclusion": ("No same-device Radiance comparison exists. The only fair statement is that the "
                       "ComfyUI BF16 baseline is 46.7-61.1 s at 1024x1024/24 steps and 355.5 s at "
                       "2048x2048/40 steps on this RX 7900 XTX, cold. No 1.5x claim can be made."),
    })

    # ------------------------------------------------------------------ RD06
    j("campaign/qir-radiance-0.1/rd06/QUALITY_FIXTURE_MANIFEST.json", {
        "schema": "qir-radiance-quality-fixtures/1",
        "status": "NOT_EXECUTED",
        "planned_fixtures": 12,
        "coverage": ["portrait", "product", "architecture", "complex scene", "Chinese poster",
                     "English poster", "detail texture", "RGBA/alpha"],
        "executed": 0,
        "reference": "none (no IQ8R image can be generated on gfx1100)",
        "vendor_reference": {"source": "HF model card / docs/ARCHITECTURES.md:2230-2231",
                             "psnr_vs_bf16_one_card_db": 32.6, "psnr_vs_bf16_two_cards_db": 34.1,
                             "fp8_db": [28.1, 28.6]},
    })
    csvw("campaign/qir-radiance-0.1/rd06/IQ8R_QUALITY_SCOREBOARD.csv",
         ["fixture", "bf16_ref", "iq8r", "psnr", "ssim", "lpips", "ocr_cer", "artifact", "alpha", "status"],
         [["vendor_claim_1024_20step", "radiance bf16", "radiance iq8r", 32.6, "", "", "", "", "", "VENDOR_UNVERIFIED"]])
    csvw("campaign/qir-radiance-0.1/rd06/OCR_COMPARISON.csv",
         ["fixture", "text", "bf16_cer", "iq8r_cer", "status"],
         [["chinese_poster", "", "", "", "NOT_EXECUTED"], ["english_poster", "", "", "", "NOT_EXECUTED"]])
    w("campaign/qir-radiance-0.1/rd06/QUALITATIVE_GALLERY.md", """# Qualitative gallery — none produced

No IQ8R image exists for this campaign: Radiance cannot run on this Windows host, and on gfx1100
17 of its ops have no native device row (they would run on libavx/CPU; RD00). The only image-quality
evidence available is the
vendor's claim on a different GPU (Radeon AI PRO R9700, gfx1201): PSNR 32.6 dB on one card and
34.1 dB on two against Radiance's own BF16 container, from the same seeds, four 1024x1024 pictures
at 20 steps. It is recorded as a claim, not as this campaign's measurement.

No `BF16_LOSSLESS` statement is made. IQ8R is W8A8 with a Hadamard rotation and is not Contract E.
""")
    j("campaign/qir-radiance-0.1/rd06/RD06_VERDICT.json", {
        "schema": "qir-radiance-rd06-verdict/1",
        "quantized_quality_status": "INCONCLUSIVE",
        "allowed_label": "QUANTIZED_QUALITY_INCONCLUSIVE",
        "vendor_psnr_db": {"one_card": 32.6, "two_cards": 34.1},
        "local_measurements": 0,
        "contract_e_applies": False,
        "conclusion": ("No local IQ8R quality measurement is possible. The vendor's 32.6 dB is a "
                       "cross-device claim against its own BF16 build, not a Contract-E or product "
                       "qualification."),
    })

    # ------------------------------------------------------------------ RD07
    csvw("campaign/qir-radiance-0.1/rd07/24GB_FEASIBILITY_MATRIX.csv",
         ["arm", "te", "dit", "vae", "status", "peak_gib", "note"],
         [["M0", "GPU native", "IQ8R", "stock", "NOT_EXECUTED", "", "no gfx1100 image kernels; no Linux"],
          ["M1", "external frozen", "IQ8R", "stock", "NOT_EXECUTED", "", "no injection path"],
          ["M2", "CPU OpenVINO", "IQ8R", "stock", "NOT_EXECUTED", "", "OpenVINO absent"],
          ["M3", "CPU OpenVINO", "IQ8R", "optimized", "NOT_EXECUTED", "", "VAE already 2D"],
          ["M4", "CPU OpenVINO", "IQ8R", "exclusive VAE", "NOT_EXECUTED", "", "not attempted"],
          ["static_1024", "GPU native", "IQ8R", "stock", "ESTIMATE_ONLY", "~22-25",
           "16.13 GiB weights + ~6.8 GiB cache (engine's 8192-token grant is 29.7 GiB); marginal on 24 GB"],
          ["static_1024_te_removed", "external", "IQ8R", "stock", "ESTIMATE_ONLY", "~15-17",
           "minus 7.66 GiB TE residency; requires engine patch"],
          ["static_2048", "GPU native", "IQ8R", "stock", "ESTIMATE_ONLY", "~43-45",
           "16.13 GiB weights + ~27 GiB cache at 16384 tokens; not feasible on 24 GB"],
          ["static_2048_te_removed", "external", "IQ8R", "stock", "ESTIMATE_ONLY", "~35-37",
           "minus 7.66 GiB TE residency; still above 24 GB"]])
    w("campaign/qir-radiance-0.1/rd07/MEMORY_PHASE_TIMELINE.jsonl", "")
    w("campaign/qir-radiance-0.1/rd07/CONTINUOUS_REQUEST_RECEIPTS.jsonl", "")
    csvw("campaign/qir-radiance-0.1/rd07/RADIANCE_MEMORY_PARETO.csv",
         ["configuration", "weights_gib", "kv_gib", "workspace_gib", "total_gib", "fits_24gb", "basis"],
         [["1024x1024 (4096 tok)", 16.13, 6.8, "1.5-2.5", "24.4-25.4", "marginal", "engine README: 8192-token grant is 29.7 GiB incl. weights"],
          ["1024x1024, TE not resident", 8.47, 6.8, "1.5-2.5", "16.8-17.8", "yes (estimate)", "requires RD02 engine patch"],
          ["2048x2048 (16384 tok)", 16.13, 27.2, "2-3", "45.3-46.3", "no", "4x the 4096-token cache"],
          ["2048x2048, TE not resident", 8.47, 27.2, "2-3", "37.7-38.7", "no", "TE removal alone does not make 2048^2 fit"],
          ["default max-model-len 33600", 16.13, 55.8, "2-3", "74-75", "no", "README: 55.8 GiB on one card"]])
    j("campaign/qir-radiance-0.1/rd07/RD07_VERDICT.json", {
        "schema": "qir-radiance-rd07-verdict/1",
        "dedicated_peak_bytes": None,
        "shared_peak_bytes": None,
        "memory_22g_status": "NOT_ACHIEVABLE_AT_2048_BY_STATIC_ESTIMATE",
        "continuous_request_status": "NOT_EXECUTED",
        "static_estimate": {
            "weights_gib": 16.13,
            "engine_8192_token_grant_gib": 29.7,
            "1024_gib": "24.4-25.4 (marginal)",
            "1024_with_te_removed_gib": "16.8-17.8",
            "2048_gib": "45.3-46.3",
            "2048_with_te_removed_gib": "37.7-38.7 (still no)",
        },
        "conclusion": ("The engine's own README states a 8192-token Qwen-Image grant of 29.7 GiB on one "
                       "card; 1024x1024 (4096 tokens) lands at ~24-25 GiB with this container, i.e. at or "
                       "over the 24 GB limit, and 2048x2048 (16384 tokens) needs ~45 GiB. Removing the TE "
                       "(7.66 GiB) makes 1024x1024 comfortable but still leaves 2048x2048 at ~38 GiB. "
                       "This is a static estimate from the engine's published budget, not a measured peak; "
                       "the engine never ran. These figures assume the native GPU-resident layout; if the 17 "
                       "missing ops force attention and its KV cache onto libavx (host), VRAM could be lower, "
                       "but that mixed program is untested and is not the target GPU architecture."),
    })


if __name__ == "__main__":
    main()
