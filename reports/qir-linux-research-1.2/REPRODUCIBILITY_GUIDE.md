# Reproducibility Guide

## Environment
* W7900 Dual Slot 48GB, gfx1100, BDF 0000:23:00.0.
* ROCm 7.2.4, amdgpu 7.1.3, PyTorch 2.10.0+rocm7.2.4, ComfyUI b5a4321.
* Repo commit: PR #11 head `dfdb37d` (final tested code); main merge commit is
  recorded in `FINAL_VERDICT.json`.
* VAE: `qwen_image_2.1_vae_bf16.safetensors` SHA-256 `bb21f747…76b7c9`.
* Latents: 1024 `e24ec07f…`, 1536 `910f7780…`, 2048 `8e087bf9…`.

## Commands
The physical harnesses live in `bench/qir_kernel_lab` and the evidence scripts
used for this closure were:
```
# VAE Conv2D guarded vs original (1024/1536/2048)
HIP_VISIBLE_DEVICES=0 QIR12_ALLOW_UNQUALIFIED=1 QIR12_VAE_CONV2D=1 \
  .venv-linux-lab/bin/python <closure harness> --latent <latent.pt>

# F02 timing: 10 warm-up + 30 synchronized-event decodes + reversed recheck
# F03 ablation: bench/qir_kernel_lab/run12.py with QIR_VAE_* env and exclusive residency
# F04 trajectory: bench/qir_kernel_lab/run_ab.py with QIR_TRACE_DIR per arm
# F05 soak: bench/qir_kernel_lab/soak12.py with the 22G profile env
```
The exact command strings and env are recorded in `bench/results/qir-linux-research-1.2/`
raw ledgers and in the corresponding F0x reports. All timing uses
`torch.cuda.Event` with synchronization; profiler runs are excluded.

## Recompute
`PERFORMANCE_EVOLUTION.csv`, `FINAL_VAE_PHYSICAL_SCOREBOARD.csv`,
`FINAL_DIT_PERFORMANCE_SCOREBOARD.csv` and the raw JSONLs can be recomputed
without the GPU. A same-agent self-check was used; independent human recompute
was not performed.
