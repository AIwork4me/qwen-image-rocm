# QIR-KERNEL-1.0 patch set

The production ComfyUI source is **not modified** by the optimization. The
research integration is an opt-in custom node:

| File | Purpose | License |
|---|---|---|
| `integrations/comfyui/qir_fusion/__init__.py` | fused QKV (INT8/BF16), frozen-conditioning loader, trace/profiler instrumentation | MIT (this project) |
| `integrations/comfyui/install_qir_fusion.sh` | copy the node into `custom_nodes/` | MIT |
| `bench/comfyui_client.py` (changed) | 0.1 s result polling (was 1 s) so client E2E is not quantized | project MIT |
| `bench/linux_w7900/server.py` (changed) | fail-closed on an already-bound port / orphan server; boot-log verification | project MIT |
| `bench/linux_w7900/manifests.py` (changed) | QIR experiment IDs | project MIT |
| `bench/linux_w7900/experiments/*.json` | frozen QIR manifests | project MIT |
| `kernels/rdna3/*` | hipBLASLt/rocBLAS sweep tools + Triton GEMM exploration | MIT (tools), Apache-2.0 where derived from ROCm samples |

ComfyUI is GPL-3.0 and is cloned/patched only through `custom_nodes`; no
ComfyUI source is copied into this repository. comfy-kitchen is Apache-2.0 and
is used as an installed dependency, not vendored.

## Revert

Unset `QIR_FUSE_QKV` and restart ComfyUI. No model file or ComfyUI source file
is rewritten; the fused weights are built in memory and the source weights are
released only in the opt-in replace mode.
