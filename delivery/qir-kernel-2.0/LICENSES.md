# Licenses and redistribution

| Artifact | License / status |
|---|---|
| QIR-KERNEL-2.0 source (`src/`, `benchmarks/`, `scripts/`, `tests/`, `integrations/`) | MIT (same as the `qwen-image-rocm` repository) |
| Configs, scoreboards, reports in this directory | MIT / CC-BY-4.0 as declared by the repository (`docs/DATA_LICENSE.md`) |
| Qwen-Image 2.1 and Qwen3-VL model weights | **Not included.** Upstream Alibaba/Qwen licenses apply. |
| ComfyUI | **Not redistributed.** Imported at runtime; GPL-3.0 upstream. |
| PyTorch, rocBLAS, hipBLASLt, Triton, comfy_kitchen | Upstream licenses; not redistributed. |
| rocBLAS solution IDs / TunableOp CSV | Facts about the installed library; no third-party code copied. |
| Generated images and frozen conditioning | Produced by this mission from the frozen model/prompts; included only where they contain no customer data. |

No model weights, private prompts, or customer images are included in this
delivery. The adapter imports ComfyUI; it does not vendor it.
