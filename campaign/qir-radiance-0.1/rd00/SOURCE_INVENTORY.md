# Radiance source inventory — Qwen-Image 2.1 on gfx1100

Locked source: `https://github.com/elestril/radiance` @ `be9bcf820d64efac4bb60975dd13c68537d2da58` (2026-11-24T03:52:52Z), Apache-2.0, tarball SHA-256
`3112ab0c91abb4946da9bf1814ee28d8fc7ea603994a723ed92b6cb31bb6bf3c`. Plugin ABI `43`. All line numbers below are from that tree.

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
