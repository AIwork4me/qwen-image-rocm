# License status — QIR-RADIANCE-0.1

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
