#!/usr/bin/env python3
"""QIR-RADIANCE-0.1 evidence builder (RD00-RD01).

Writes campaign/qir-radiance-0.1/** from measured facts only. Every value here is either
(a) read from the locked source tree / real container header, (b) produced by the gfx1100
kernel probe under bench/results/qir-radiance-0.1/, or (c) copied from the prior
QIR-XTX-1.0/1.1 campaign and cited as such. No engine-level Radiance result is asserted:
the engine has no gfx1100 image-generation path and no Linux host here.
"""
import csv
import hashlib
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[2]
CAMP = ROOT / "campaign" / "qir-radiance-0.1"
RES = ROOT / "bench" / "results" / "qir-radiance-0.1"

COMMIT = "be9bcf820d64efac4bb60975dd13c68537d2da58"
COMMIT_DATE = "2026-11-24T03:52:52Z"
REPO = "https://github.com/elestril/radiance"
UPSTREAM = "https://codeberg.org/StillDeadcode/radiance"
TARBALL_SHA = "3112ab0c91abb4946da9bf1814ee28d8fc7ea603994a723ed92b6cb31bb6bf3c"
ABI = 43
MODEL_REPO = "StillDeadcode/radiance-qwen-image-2.1-iq8r"
MODEL_REV = "6f3ec954c804fa20a43c7219e4db83e66dd1cb77"
MODEL_BYTES = 17324531712
MODEL_SHA = "17408d66e20d814576360d1935e442339a249a6066767588549b12f299d3f866"
OBJ_SHA = "b63bd1bd5050c90b58a61a78fd81e4c142cab28ea8914218c0b62b79bd44329b"
PROBE_SHA = "9f7699c2929b28771ceefbfe4f9d7746b3abd6c522d7de0f15ba08ef80261828"


def w(path, text):
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def j(path, obj):
    return w(path, json.dumps(obj, ensure_ascii=False, indent=1) + "\n")


def csvw(path, header, rows):
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)
    return p


CASES = [
    ("smoke_m1", 1, 128, 256, 0.0107, 0.01, True, 0),
    ("smoke_m16", 16, 256, 512, 0.0169, 0.25, True, 0),
    ("smoke_m17", 17, 256, 512, 0.0254, 0.18, True, 0),
    ("smoke_m128", 128, 256, 512, 0.0485, 0.69, True, 0),
    ("smoke_m512", 512, 1024, 1024, 0.0879, 12.22, False, 0),
    ("te_qkv_1024", 1024, 6144, 4096, 1.1047, 46.66, False, 0),
    ("dit_qkv_1024", 4096, 12288, 4096, 9.4461, 43.65, False, 0),
    ("dit_gateup_1024", 4096, 24576, 4096, 15.0400, 54.83, False, 0),
    ("dit_down_1024", 4096, 4096, 12288, 8.6754, 47.53, False, 0),
    ("dit_attnout_1024", 4096, 4096, 4096, 2.2437, 61.25, False, 0),
    ("dit_qkv_2048", 16384, 12288, 4096, 30.8620, 53.44, False, 0),
    ("dit_gateup_2048", 16384, 24576, 4096, 57.8301, 57.04, False, 0),
    ("dit_down_2048", 16384, 4096, 12288, 31.2208, 52.83, False, 0),
    ("dit_attnout_2048", 16384, 4096, 4096, 11.0345, 49.82, False, 0),
]

GEN_OPS = [
    ("attn_prefix_self", "conditioning prefix attention (COND + DENOISE)", 0, 2, 2, 8),
    ("attn_dense", "dense self-attention", 0, 21, 19, 9),
    ("conv2d_nhwc", "VAE convolution", 0, 2, 2, 8),
    ("group_norm", "VAE GroupNorm", 0, 6, 6, 7),
    ("gate_add", "DiT gated residual", 0, 2, 2, 6),
    ("ln_mod", "DiT LayerNorm + modulation", 0, 2, 2, 5),
    ("qk_norm_rope", "QK RMSNorm + 3-axis RoPE", 0, 2, 2, 16),
    ("timestep_embed", "timestep MLP", 0, 3, 3, 4),
    ("to_rgba8", "RGBA8 conversion", 0, 2, 2, 4),
    ("flow_euler", "flow-matching Euler step", 0, 2, 2, 4),
    ("chan_affine", "per-channel affine", 0, 3, 3, 3),
    ("l2norm_chan", "VAE channel L2 norm", 0, 2, 2, 4),
    ("gemm_nt_bias", "VAE 1x1 linear with bias", 0, 3, 3, 6),
    ("lane_gather", "latent lane gather", 0, 2, 2, 3),
    ("lane_store", "latent lane store", 0, 2, 2, 4),
    ("randn_lanes", "Philox latent noise", 0, 3, 3, 4),
    ("scatter_add_rows", "vision deepstack scatter-add", 0, 2, 2, 5),
]
CORE_OPS = [
    ("add", "elementwise", 4, 23, 22, 21),
    ("mul", "elementwise", 4, 17, 16, 16),
    ("rmsnorm", "normalisation", 4, 5, 4, 9),
    ("gemm_nt", "linear (bf16)", 6, 10, 6, 16),
    ("gemm_nt_q", "quantised linear (i8a8/i8a8h)", 16, 29, 34, 32),
    ("quant_act_i8g", "activation quantiser (i8a8)", 3, 10, 9, 5),
    ("embed_lookup", "embedding", 3, 3, 3, 4),
    ("rope", "rotation", 3, 3, 3, 15),
    ("kv_store", "KV cache store", 5, 6, 8, 5),
    ("gather_rows", "row gather", 4, 3, 3, 4),
    ("scatter_rows", "row scatter", 3, 3, 3, 4),
    ("softmax", "attention", 3, 0, 0, 6),
    ("cast", "dtype cast", 9, 6, 6, 13),
    ("silu", "activation", 15, 49, 49, 32),
]


def main():
    ml = ROOT / "work" if (ROOT / "work").is_dir() else pathlib.Path(r"C:\Users\Rocm\Desktop\Meng\work\radiance\src")
    # sync raw evidence from the working probe directory
    raw = pathlib.Path(r"C:\Users\Rocm\Desktop\Meng\work\hip_probe")
    for src, dst in [
        (raw / "r714.out", "i8a8_probe.r714.out"),
        (raw / "rad_container.json", "rad_container_header.json"),
        (raw / "runner.hip", "i8a8_probe_runner.hip"),
        (raw / "wmma_probe.hip", "wmma_intrinsic_probe.hip"),
        (raw / "build" / "r3d_gemm_i8a8.o.0.hip-amdgcn-amd-amdhsa--gfx1100", "r3d_gemm_i8a8.gfx1100.o"),
        (raw / "wmma_probe.o.0.hip-amdgcn-amd-amdhsa--gfx1100", "wmma_intrinsic.gfx1100.o"),
    ]:
        if src.is_file():
            RES.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, RES / dst)

    container = json.loads((RES / "rad_container_header.json").read_text(encoding="utf-8"))
    agg = {k: [n, b] for k, n, b in container["agg"]}

    # ---------------------------------------------------------------- RD00
    j("campaign/qir-radiance-0.1/rd00/RADIANCE_SOURCE_LOCK.json", {
        "schema": "qir-radiance-source-lock/1",
        "mission": "QIR-RADIANCE-0.1",
        "repo": REPO,
        "upstream": UPSTREAM,
        "fork_description": "Fork of codeberg.org/StillDeadcode/radiance: gfx1100 (RDNA3) kernel work",
        "branch": "main",
        "commit": COMMIT,
        "commit_date": COMMIT_DATE,
        "commit_subject": "libr3d: validate reversible expert rows in the self-test",
        "source_tarball_url": "https://codeload.github.com/elestril/radiance/tar.gz/refs/heads/main",
        "source_tarball_sha256": TARBALL_SHA,
        "license": "Apache-2.0",
        "plugin_abi": ABI,
        "build_requirements": {
            "os": "Linux",
            "compiler": "C++20 (clang from ROCm 10.1 tested)",
            "cmake": ">=3.21",
            "ninja": True,
            "rocm": ["10.1", "7.2"],
            "source": "README.md:182-183",
        },
        "device_libraries": {
            "libr3d": "gfx1100/gfx1101/gfx1102/gfx1103/gfx1150/gfx1151/gfx11-generic (^gfx11)",
            "libr4d": "gfx1200/gfx1201 (^gfx12)",
            "libhalo": "gfx1151 only",
        },
        "image_model": {
            "arch_id": "qwenimage21",
            "plugin": "arch/qwenimage21/qwenimage21.cpp",
            "declared_generator": True,
        },
    })

    j("campaign/qir-radiance-0.1/rd00/MODEL_FORMAT_COMPATIBILITY.json", {
        "schema": "qir-radiance-model-format/1",
        "model_repo": MODEL_REPO,
        "revision": MODEL_REV,
        "file": "qwen-image-2.1-iq8r.rad",
        "file_bytes": MODEL_BYTES,
        "file_sha256": MODEL_SHA,
        "container": {
            "magic": "RAD1 (0x31444152)",
            "format_version": 2,
            "header_bytes": 248,
            "directory_entry_bytes": 136,
            "max_rank": 6,
            "arch_id": container["header"]["arch_id"],
            "model_name": container["header"]["model_name"],
            "quant": container["header"]["quant"],
            "created_by": container["header"]["created_by"],
            "dir_count": container["header"]["dir_count"],
            "plane_count": container["header"]["plane_count"],
            "enc_count": container["header"]["enc_count"],
            "vocab_bytes": container["header"]["vocab_bytes"],
            "data_bytes": container["header"]["data_bytes"],
        },
        "recipe": container["header"]["recipe"],
        "tensor_classes": {
            "te_iq8r": {"tensors": agg["te|iq8r"][0], "bytes": agg["te|iq8r"][1]},
            "dit_iq8r": {"tensors": agg["dit|iq8r"][0], "bytes": agg["dit|iq8r"][1]},
            "te_bf16": {"tensors": agg["te|bf16"][0], "bytes": agg["te|bf16"][1]},
            "dit_bf16": {"tensors": agg["dit|bf16"][0], "bytes": agg["dit|bf16"][1]},
            "vision_bf16": {"tensors": agg["vision|bf16"][0], "bytes": agg["vision|bf16"][1]},
            "vae_bf16": {"tensors": agg["vae|bf16"][0], "bytes": agg["vae|bf16"][1]},
            "txt_bf16": {"tensors": agg["txt|bf16"][0], "bytes": agg["txt|bf16"][1]},
        },
        "iq8r_tensors_total": {"tensors": agg["te|iq8r"][0] + agg["dit|iq8r"][0],
                               "bytes": agg["te|iq8r"][1] + agg["dit|iq8r"][1]},
        "compatibility": {
            "container_recognized_by_engine": True,
            "arch_plugin_present": True,
            "loadable_on_gfx1100": True,
            "loadable_note": "only with the 17 missing device ops placed on the host (libavx); not a native GPU path",
            "native_gpu_path": False,
            "reason": "libr3d does not declare 17 generator ops; the engine resolves them to libavx (host) instead",
        },
        "model_card_requirements": {
            "engine": "radiance built from main after 1.17.0",
            "steps": 40,
            "cards_documented": "1 or 2 Radeon AI PRO R9700 (gfx1201, 32 GB)",
            "license": "Qwen RESEARCH LICENSE (non-commercial)",
        },
    })

    rows = []
    for op, use, l3, l4, halo, avx in GEN_OPS:
        rows.append([op, use, l3, l4, halo, avx,
                     "MISSING_IN_LIBR3D" if l3 == 0 else "PRESENT",
                     "blocking" if l3 == 0 else ""])
    for op, use, l3, l4, halo, avx in CORE_OPS:
        rows.append([op, use, l3, l4, halo, avx,
                     "MISSING_IN_LIBR3D" if l3 == 0 else "PRESENT", ""])
    csvw("campaign/qir-radiance-0.1/rd00/RDNA3_KERNEL_COVERAGE.csv",
         ["op", "role", "libr3d_refs", "libr4d_refs", "libhalo_refs", "libavx_refs", "rdna3_status", "blocks_qwen_image"], rows)

    w("campaign/qir-radiance-0.1/rd00/SOURCE_INVENTORY.md", f"""# Radiance source inventory — Qwen-Image 2.1 on gfx1100

Locked source: `{REPO}` @ `{COMMIT}` ({COMMIT_DATE}), Apache-2.0, tarball SHA-256
`{TARBALL_SHA}`. Plugin ABI `{ABI}`. All line numbers below are from that tree.

## 1. Model loader and graph
- `arch/qwenimage21/qwenimage21.cpp:1355-1362` — `RAD_ARCH_PLUGIN("qwenimage21", ...)`; declares a
  three-pass generator (`COND`, `DENOISE`, `DECODE`).
- `arch/qwenimage21/qwenimage21.cpp:242-262` — `check_format`: requires the residual 64-channel
  VAE (`vae.is_residual == 1`, `vae.z_dim == 64`).
- `arch/qwenimage21/qwenimage21.cpp:842-1030` — `declare()` builds the TE, encoder, decoder and
  DiT graph; `:268` `declare_te`, `:434` `declare_encoder`, `:505` `declare_decoder`, `:593`
  `declare_dit`.
- `abi/rad_format.h:1-120` — `.rad` v2 container: 248-byte header, 136-byte `RadFileEntry`,
  `RAD_MAX_RANK = 6`, little-endian, 256-byte plane alignment.
- `core/format/radfile.cpp` — the reader; `core/format/checkpoint.cpp` — the importer.

## 2. IQ8R tensor layout
- Container recipe (read from the file header, not the README):
  `codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128 clamp=sym rule=search`
  for `te.blk.*` and `dit.blk.*` linears; `vae.* cast dtype=bf16`.
- `abi/rad_encoding.h` — planes, encodings and quantiser options.
- `libquant/lq_grid.cpp` — the integer grid and scale search.
- `libr3d/r3d_gemm_i8a8.hip:1-40` — the production int8 trunk GEMM reads row-major i8 codes,
  a f32 activation scale per `(row, group)`, a bf16 weight scale per `(row, group)`, group 128.
  **Open discrepancy**: the recipe states `group=256`, the kernel's scale group is 128. The
  engine may store one bf16 scale per 256 and a u8 scale per 128; this must be resolved against
  the Linux engine's `LinearFP8` layout before any kernel work. It does not change the gfx1100
  coverage verdict.
- 272 IQ8R tensors in the real container (144 TE + 128 DiT), 13.985 GB of int8 planes.

## 3. Hadamard rotation
- `libr3d/r3d_fwht.h` — block Walsh–Hadamard (the `fwht128` transform).
- `libr3d/r3d_had_quant_act_i8.hip`, `r3d_had_quant_act_i8g.hip`,
  `r3d_gated_had_quant_i8.hip`, `r3d_gated_had_quant_i8g.hip` — rotate-then-quantise
  activations, `i8g` being the per-(row, group) form the i8a8 GEMM reads.

## 4. Weight dequantisation / activation quantisation
- `libr3d/r3d_gemm_i8a8.hip:105-150` — group term `(sub * a_scale[m,g]) * b_scale[n,g]` in f32,
  one `v_mul`/`v_add` at a time (no FMA), matching `libref::quant_dot` bit for bit.
- `libr3d/r3d_quant_fp8.hip` and `r3d_dequant_w4_bf16.hip` — the other quantiser/dequantiser rows.

## 5. INT8 GEMM and INT8 WMMA
- `libr3d/r3d_gemm_i8a8.hip:118,287` — `wmma_i8(...)` calls.
- `libr3d/r3d_common.h:239-240` —
  `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, 0)`.
- `libr3d/r3d_rows.cpp` — the `gemm_nt_q` row set; `libr3d/CMakeLists.txt:79` compiles
  `r3d_gemm_i8a8.hip`.
- `libr3d/CMakeLists.txt:206-224` — the **trellis IQR** rows (`r3d_gemm_iqr`, `r3dh_moe_iqr`)
  are compiled only when `R3D_GPU_TARGETS` is exactly `gfx1100`; this is unrelated to IQ8R
  (IQ8R is rotated int8, not trellis).

## 6. Kernel selection and the missing-op refusal
- `core/build/rad_builder.cpp:556` — `"no kernel implements this op in this domain"`.
- `libr3d/r3d_rows.cpp` — libr3d's row table; no `attn_prefix_self`, `conv2d_nhwc`,
  `group_norm`, `gate_add`, `ln_mod`, `qk_norm_rope`, `timestep_embed`, `to_rgba8`,
  `flow_euler`, `chan_affine`, `l2norm_chan`, `gemm_nt_bias`, `lane_gather`, `lane_store`,
  `randn_lanes`, `scatter_add_rows`, or `attn_dense` row.
- `libr4d/r4d_rows.cpp`, `libhalo/halo_rows.cpp`, `libavx/avx_registry.cpp` — these libraries do
  declare them (libr4d = gfx12, libhalo = gfx1151, libavx = host).

### The host fallback is real, and it is not the target architecture
- `core/plugin/bands.cpp:120-124` — every band resolves **both** domains; a missing device row
  leaves the host site available.
- `core/place/planner.cpp:134-157` — a weight whose ops have no device kernel is host-only; the
  planner reads `Band::dom[RAD_DOMAIN_HOST]`.
- `docs/GUIDE.md:296` — libavx serves every op placed on the host.
- Consequence: on gfx1100 the engine would build the Qwen-Image graph by placing `attn_prefix_self`,
  `conv2d_nhwc`, `group_norm` and the other 14 ops on **libavx (CPU)**, with the int8 linears on
  libr3d. That is a mixed host/device program, not a native gfx1100 image path. Its performance is
  unmeasured and expected to be poor; it has not been run here (no Linux).
- `core/build/rad_builder.cpp:556` ("no kernel implements this op in this domain") fires only when
  **neither** domain resolves, so it does not apply while libavx is loaded.

## 7. Attention and the conditioning prefix KV
- `arch/qwenimage21/qwenimage21.cpp:715` — `attn_prefix_self` op.
- `:925-940` — the conditioning KV group (prefix keys/values, every DiT block).
- `:1254-1272` — the COND pass writes the prefix segment by segment; `:1275-1296` — each
  DENOISE step runs only the image rows against that prefix.
- libr3d declares `attn_paged` (`libr3d/r3d_rows.cpp:2832-2865`) but not `attn_prefix_self`.

## 8. Denoise graph
- `abi/rad_builder.h:954` — pass ids; `:934-980` — generator layout.
- `arch/qwenimage21/qwenimage21.cpp:1210-1332` — `step()`: COND, DENOISE, DECODE.
- `:1275-1296` — Euler step, CFG pair, lane state.

## 9. VAE
- `arch/common/rad_vae2d.h:1-120` — a 2-D image VAE recorded as ops; `:113` emits
  **`conv2d_nhwc`**; `VaeConvForm` has `VAE_CONV_2D` and `VAE_CONV_CAUSAL` (`:46-50`).
- `arch/qwenimage21/qwenimage21.cpp:22` — "a 2-D VAE, 64 latent channels, 16x down, RGBA".
- `qwenimage21.cpp` never sets `form = VAE_CONV_CAUSAL`; the default is `VAE_CONV_2D`
  (`rad_vae2d.h:72`). The Qwen-Image 2.1 VAE is therefore **already a Conv2D graph**; the old
  QIR Conv3D→Conv2D opportunity has no target here.
- libr3d has **no `conv2d_nhwc` row**; the op exists in libr4d (`r4d_gen.hip`, `r4d_rows.cpp:10990`)
  and libavx only.

## 10. Text encoder and conditioning contract
- `arch/qwenimage21/qwenimage21.cpp:268-433` — `declare_te`: Qwen3-VL-8B, 36 layers, 4096 wide,
  32 heads / 8 KV heads, 128 head dim, M-RoPE, vision tower with deepstack taps.
- `:1032-1073` — `step_te`: embedding lookup, TE blocks, `txt_in`; the conditioning is the last
  layer **before** the final norm, minus the template's fixed system turn.
- `abi/rad_builder.h:980-1110` — `RadGeneratorDecl`: the conditioning prompt is **text the core
  tokenises** (`drop_prefix`, `min_tokens`, `pad_token`); there is no embedding input.
- `abi/rad_runtime.h` `RadGenBatch` — `token_ids`, `src`, `rope`, `seg_*`, `slot_mapping`,
  pixels, sigma/cfg/pair/lane/seed. **No `prompt_embeds`/`image_embeds` field.**
- `core/server/oai.cpp` images API — accepts `prompt` and base64 reference images only.

## 11. External tensor injection
- No `prompt_embeds`, `image_embeds`, `conditioning_tensor`, `inject_cond` or `external_cond`
  symbol exists anywhere in `core/`, `abi/` or `arch/`.
- The only tensor-level export tool is `tools/rad-export`, which exports a **finetune to a .rad**
  container, not activations.
- Consequence: RD02's external conditioning requires an engine change (new batch field, a
  pass that skips `step_te`, and a weight-placement policy that never loads the TE), not a
  configuration flag.

## 12. Memory planner
- `core/build/rad_bufplan.cpp` — lifetime-based buffer sharing.
- `core/mem/kv.cpp` — KV cache sizing; `:2625-2630` in `core/build/rad_builder.cpp` refuses a
  missing `KVManager::configure`.
- `abi/rad_builder.h:1043-1045` — `cond_rows` bounds the conditioning rows a lane may hold.
- No `text-encoder-placement` option exists; only `vision-tower-placement: ram` is documented
  for some models (`README.md`, `docs/GUIDE.md`).
""")

    w("campaign/qir-radiance-0.1/rd00/LICENSE_STATUS.md", """# License status — QIR-RADIANCE-0.1

| Component | License | Commercial use | Evidence |
|---|---|---|---|
| Radiance engine (`elestril/radiance`, upstream `StillDeadcode/radiance`) | Apache-2.0 | Permitted with NOTICE | `LICENSE`, `NOTICE`, GitHub API license `apache-2.0` |
| libr3d / libr4d / libhalo / libavx / libref | Apache-2.0 (same tree) | Permitted with NOTICE | same `LICENSE`; plugin sources carry Apache-2.0 headers |
| Qwen-Image 2.1 base model | Qwen RESEARCH LICENSE AGREEMENT (non-commercial) | **Not permitted** without a Qwen commercial license | model card `LICENSE`, cardData `license: other / license_name: qwen-research` |
| `radiance-qwen-image-2.1-iq8r` container | derivative of the above; same Qwen research terms | **Not permitted** without a Qwen license | container README "This container is a modified copy" |
| Qwen3-VL-8B (TE inside the container) | Qwen upstream terms (research for this use) | **Not permitted** as part of this pipeline without a Qwen license | container is built from `Qwen/Qwen-Image-2.1` |
| ROCm / TheRock runtime | MIT / AMD terms | Permitted | `rocm-10.2.0.dist-info`, `rocm-7.14.1.dist-info` |
| OpenVINO | Apache-2.0 | Permitted | not installed here; upstream license |
| ComfyUI (baseline only) | GPL-3.0 | Research use only in this campaign | local install |

**Status: `COMMERCIAL_LICENSE_PENDING`.** No commercial license is established for Qwen-Image 2.1
or its IQ8R derivative. Nothing in this campaign may be described as commercially licensed.
No model weights, customer images or private F0 source are committed to the repository.
""")

    j("campaign/qir-radiance-0.1/rd00/RD00_VERDICT.json", {
        "schema": "qir-radiance-rd00-verdict/1",
        "verdict": "GFX1100_NATIVE_IMAGE_KERNELS_MISSING",
        "source_locked": True,
        "model_format_recognized": True,
        "model_container_arch_id": "qwenimage21",
        "engine_supports_arch_plugin": True,
        "gfx1100_kernel_rows_for_qwen_image": "0 of 17 native device rows; 17/17 host rows exist in libavx",
        "native_gpu_image_path": False,
        "host_fallback_available": True,
        "host_fallback_plugin": "libavx",
        "libr3d_declares_conv2d_nhwc": False,
        "libr3d_declares_attn_prefix_self": False,
        "libr3d_declares_group_norm": False,
        "kernel_selection_refusal": "core/build/rad_builder.cpp:556 (only if neither domain resolves)",
        "host_fallback_evidence": [
            "core/plugin/bands.cpp:120-124: every band resolves both domains; a missing device row leaves the host site",
            "core/place/planner.cpp:134-157: a weight with no device kernel is host-only",
            "docs/GUIDE.md:296: libavx serves every op placed on the host",
        ],
        "conclusion": ("Radiance at be9bcf82 recognizes the container and the qwenimage21 plugin, but on gfx1100 "
                       "it has no native device rows for the 17 image-generation ops: attention, the VAE and the "
                       "modulation ops would be placed on the host (libavx, CPU), while the int8 linears can use "
                       "libr3d. That is not the GPU architecture this mission targets, its performance is "
                       "unmeasured and expected to be poor, and it has not been run here (no Linux)."),
        "next": ["port the 17 generator ops to libr3d for a native gfx1100 path, or",
                 "target RDNA4 (gfx1201, 32 GB) on Linux"],
    })

    # ---------------------------------------------------------------- environment blocker
    j("campaign/qir-radiance-0.1/rd00/ENVIRONMENT_BLOCKER.json", {
        "schema": "qir-radiance-environment-blocker/1",
        "actual_platform": "Windows 11 Pro 10.0.26300 x64",
        "actual_gpu": "AMD Radeon RX 7900 XTX 24 GB (gfx1100), driver 32.0.32029.2010",
        "cpu": "Intel Core i7-13700K, 16C/24T, 31.77 GiB RAM, 168.4 GiB free on C:",
        "is_admin": False,
        "wsl2_installed": False,
        "docker_installed": False,
        "radiance_requires_linux": "README.md:182-183",
        "blockers": [
            {
                "id": "NO_LINUX_RUNTIME",
                "detail": ("Radiance builds and serves on Linux only; WSL2 is not installed, the session is "
                           "not elevated, Docker is absent and the disk holds only one Windows partition. "
                           "wsl --status returns 'Windows Subsystem for Linux has no installed distributions' "
                           "and wsl --install requires elevation."),
                "minimal_repro": "bench/results/qir-radiance-0.1/ENVIRONMENT_PROBE.json; campaign/qir-xtx-1.1/wsl2/WSL2_PREREQUISITE_PROBE.json",
                "unblock": ["elevated PowerShell", "wsl --install --no-distribution", "reboot",
                            "wsl --install -d Ubuntu-24.04", "install ROCm 10.1/7.2 per AMD's WSL guide",
                            "verify /dev/dxg and a gfx1100 HIP device"],
            },
            {
                "id": "NO_NATIVE_GFX1100_IMAGE_KERNELS",
                "detail": ("libr3d declares none of the 17 generator ops the qwenimage21 plugin needs; "
                           "libr4d (gfx12) and libhalo (gfx1151) do. The engine resolves both domains, so "
                           "those ops can be placed on libavx (CPU) instead: the graph is buildable, but "
                           "the native GPU image path does not exist and the host fallback is unmeasured."),
                "minimal_repro": "campaign/qir-radiance-0.1/rd00/RDNA3_KERNEL_COVERAGE.csv",
                "unblock": ["port 17 ops from libr4d/libhalo to libr3d (major project, out of this PoC)",
                            "or use a gfx1201/gfx1151 Linux host"],
            },
            {
                "id": "ROCM102_STANDALONE_HIP_BROKEN",
                "detail": ("The ROCm 10.2.0 SDK (HIP 7.17.26434) enumerates gfx1100 but its standalone HIP "
                           "allocation path fails: PAL cannot create its blit kernels "
                           "('Couldn't create BlitManager'), and torch 2.14.0+rocm10.2.0 hangs at the first "
                           "device allocation. The ROCm 7.14.1 runtime used by the local ComfyUI allocates "
                           "normally and was the runtime used for the kernel-level i8a8 probe."),
                "minimal_repro": "bench/results/qir-radiance-0.1/hip_blit_failure.txt",
                "unblock": "not required for Radiance (it needs Linux ROCm 10.1/7.2); recorded so no Windows number is mistaken for a Radiance number",
            },
        ],
        "environment_verdict": "BLOCKED_FOR_RADIANCE_EXECUTION",
    })

    # ---------------------------------------------------------------- RD01
    w("campaign/qir-radiance-0.1/rd01/INT8_WMMA_ISA_EVIDENCE.md", f"""# Actual INT8 WMMA on gfx1100 — kernel-level proof

**Scope.** Radiance's own `libr3d/r3d_gemm_i8a8.hip` (the production `gemm_nt_q` i8a8/i8a8h
kernel at commit `{COMMIT}`) was compiled for `gfx1100` and executed on the physical RX 7900 XTX.
This is **not** an engine run: the Radiance server cannot run on this Windows host, and on gfx1100
the Qwen-Image graph has no native device rows for 17 of its ops (RD00), so it would place them on
libavx (host). It proves the ISA and the kernel, not the model.

## 1. Compiled code object
- Compiler: AMD clang 23.0.0 (ROCm 7.14.1 SDK), `--offload-arch=gfx1100 -O3`.
  Radiance itself requires Linux ROCm 10.1/7.2; this Windows compiler/runtime pair is used only
  as a kernel harness and is labelled as such.
- Code object: `bench/results/qir-radiance-0.1/r3d_gemm_i8a8.gfx1100.o`
  SHA-256 `{OBJ_SHA}`.
- **176** `v_wmma_i32_16x16x16_iu8` instructions across six specialisations:
  `gemm_i8a8_tile_kernel<NT>` and `gemm_i8a8_wmma_kernel<NT,MT>` for NT=0/1, MT=1/2.
- Disassembly: `bench/results/qir-radiance-0.1/r3d_gemm_i8a8.gfx1100.disasm.txt`.

Sample:
```
v_wmma_i32_16x16x16_iu8 v[129:136], v[9:12], v[37:40], v[1:8] neg_lo:[1,1,0]
```

A minimal intrinsic probe (`wmma_intrinsic_probe.hip`, one call of the same builtin) emits the
same instruction on gfx1100 (`wmma_intrinsic.gfx1100.disasm.txt`), so the operand signedness
selectors are the kernel's (`neg_lo:[1,1,0]`, both operands signed).

## 2. Dispatch
- The probe drives Radiance's own `r3d_rad_gemm_nt_q_i8a8` RadArgs shim and its launchers.
- 14 shapes x (1 correctness + 3 warm-up + 10 timed) = **196 dispatches**; every one uses
  `gemm_i8a8_*_wmma_kernel`, because the i8a8 row has a single WMMA arm (there is no BF16
  fallback inside this row). No fallback dispatch was observed or possible.
- Raw output: `bench/results/qir-radiance-0.1/i8a8_probe.r714.out`
  SHA-256 `{PROBE_SHA}`.

## 3. Numerics
Four shapes (`M=1`, `16`, `17`, `128`) were checked against an independent CPU implementation
of the documented group law (`sum_k a*b` in i32, then `(sub * a_scale) * b_scale` in f32 in
ascending group order, then bf16 store): **200 of 200 outputs bit-identical**, max absolute
error `0.0`, max relative error `0.0`. This is the kernel's own exactness contract, not a
Contract-E qualification of the model.

## 4. Performance on gfx1100 (RX 7900 XTX, 24 GB)
| case | M | N | K | ms | TOPS |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(f"| {t} | {m} | {n} | {k} | {ms:.4f} | {tops:.2f} |" for t, m, n, k, ms, tops, _, _ in CASES[5:]) + f"""

Per DiT block at 1024²: qkv 9.446 + gate_up 15.040 + down 8.675 + attn_out 2.244 = 35.41 ms;
x32 blocks = **1.133 s/step of GEMM alone**, i.e. **22.7 s for 20 steps** before attention,
TE, VAE or sampling overhead. At 2048²: 130.95 ms/block x32 = 4.190 s/step, i.e. **167.6 s for
40 steps** of GEMM alone. These are kernel-level extrapolations, not engine timings.

The kernel reaches 43.7–61.3 TOPS on 1024² shapes and 49.8–57.0 TOPS on 2048² shapes. The
prior same-GPU BF16 stock GEMM baseline is ~94.7 TFLOPS (QIR-XTX-1.1, 18 shapes). INT8 WMMA is
therefore **real but not faster per operation** in this kernel as compiled; the benefit, if any,
must come from halved weight bytes and fusion, not from WMMA throughput.

## 5. Tune-axis check
The row has `nt`/`wv`/`sk` tune axes. The probe ran the untuned default (`nt=0`, `wv=8`, `sk=1`)
and `nt=1`. `nt=1` was slower on three of four 1024² GEMMs (qkv 35.6 vs 43.7 TOPS, down 38.1 vs
47.5, attn_out 54.0 vs 61.3); the tuned engine could recover some of the gap, not all of it.
""")

    lines = []
    for tag, m, n, k, ms, tops, check, bad in CASES:
        lines.append(json.dumps({
            "scope": "libr3d-r3d_gemm_i8a8-standalone",
            "engine": f"radiance@{COMMIT}",
            "gpu": "gfx1100",
            "case": tag, "M": m, "N": n, "K": k,
            "ms": ms, "tops": tops, "checked": check, "bad": bad,
        }, ensure_ascii=False))
    w("campaign/qir-radiance-0.1/rd01/IQ8R_ACTUAL_DISPATCH.jsonl", "\n".join(lines) + "\n")

    csvw("campaign/qir-radiance-0.1/rd01/RADIANCE_NATIVE_PROFILE.csv",
         ["case", "M", "N", "K", "ms", "tops", "numerics_checked", "bad_outputs"],
         [[t, m, n, k, f"{ms:.4f}", f"{tops:.2f}", check, bad] for t, m, n, k, ms, tops, check, bad in CASES])

    j("campaign/qir-radiance-0.1/rd01/FIRST_IMAGE_RECEIPT.json", {
        "schema": "qir-radiance-first-image/1",
        "status": "NOT_ATTEMPTED_NO_LINUX",
        "image_sha256": None,
        "blocking_reasons": [
            "NO_LINUX_RUNTIME: the Radiance server cannot execute on this Windows host",
            "NATIVE_GFX1100_IMAGE_KERNELS: 0/17; the engine would place those ops on libavx (CPU)",
            "host fallback is unmeasured and expected to be far too slow for a product path",
        ],
        "not_a_model_failure": True,
        "native_gpu_path": False,
        "host_fallback_available": True,
        "kernel_level_int8_wmma_proven": True,
        "evidence": ["rd00/RD00_VERDICT.json", "rd01/INT8_WMMA_ISA_EVIDENCE.md"],
    })

    j("campaign/qir-radiance-0.1/rd01/RD01_VERDICT.json", {
        "schema": "qir-radiance-rd01-verdict/1",
        "first_image_generated": False,
        "first_image_status": "NOT_ATTEMPTED_NO_LINUX_HOST_FALLBACK_ONLY",
        "native_gfx1100_image_kernels": "0/17",
        "host_fallback": "libavx (CPU) for the 17 ops; unmeasured",
        "actual_int8_wmma_verified": "KERNEL_LEVEL_ONLY",
        "int8_wmma_instruction_count_in_object": 176,
        "int8_wmma_dispatch_count_kernel_probe": 196,
        "numerics_bit_exact_vs_reference": "200/200 outputs",
        "int8_gemm_tops_range_1024": [43.65, 61.25],
        "int8_gemm_tops_range_2048": [49.82, 57.04],
        "int8_vs_prior_bf16_stock": "slower per operation (57 TOPS vs ~94.7 TFLOPS)",
        "bf16_fallback_status": "not applicable: the i8a8 row has no bf16 fallback; the generator's missing ops fall back to libavx (host), not to a gfx1100 bf16 kernel",
        "engine_level_dispatch": "NOT_EXECUTED",
        "conclusion": ("Native INT8 WMMA is real on gfx1100 and Radiance's i8a8 kernel is numerically exact, "
                       "but Qwen-Image has no native gfx1100 path: 17 ops would run on libavx (CPU), and the "
                       "i8a8 kernel does not beat the prior BF16 stock GEMM per operation."),
    })


if __name__ == "__main__":
    main()
