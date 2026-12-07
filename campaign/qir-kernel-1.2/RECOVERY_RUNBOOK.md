# QIR-KERNEL-1.2 Recovery Runbook

## What is persistent where

* GitHub branch `mission/qir-kernel-1.2-attention-vae-scientific-closure` —
  code, reports, scoreboards, frozen conditioning/latents, manifests.
* NFS `/workspace/qir-kernel-1.2/` — canonical copy of the mission state and
  reports (25 GB volume, 2.3 GB free at start; write/lock verified).
* Local `/opt/work/qir12/` — raw dumps/traces, built libraries, per-run records:
  * `artifacts/h00_baseline/` fresh baseline records + PNGs
  * `artifacts/h01/`, `traces/attn_*/` traces and the 2048 attention dump
  * `artifacts/h02*`, `libs/libqir_attn_ck64.so` attention autotune evidence
  * `artifacts/h05`, `artifacts/h06` VAE profiles and quality images
  * `artifacts/h08` trajectory traces; `artifacts/h09_*` soak/matrix
  * `latents/`, `cond/` frozen inputs; `logs/` build and run logs

## Resume after interruption

1. Verify GPU: `rocm-smi --showproductname`, `rocm-smi --showmeminfo vram`;
   the QIR12 lab resolves the device through the rocm-smi BDF
   (`/sys/bus/pci/devices/<bdf>/mem_info_vram_used`), not sysfs cardN.
2. Kill stale servers: `pgrep -af launch_wrapper` then kill by PID (do not
   `pkill -f` patterns that also match your shell).
3. Re-run any experiment from its command in
   `docs/qir-kernel-1.2/REPRODUCE.md`; every runner accepts `--port` and writes
   a fresh record without touching prior records.
4. The attention kernel build is reproducible:
   `PATH=/opt/work/qir12/toolsvenv/bin:$PATH PYTHONPATH=/opt/work/qir12/pydeps \
    COMFY_KITCHEN_BUILD_HIP=1 /opt/work/venv/bin/python setup.py build_ext \
    --hip --no-cuda --hip-archs=gfx1100 --inplace -j 64`
   in the comfy-kitchen source tree after applying the patch.
5. Interrupted-process exercise: a QIR-1.1 soak was intentionally killed and
   resumed; in QIR-1.2 the soak runner records each image immediately and can
   be restarted with a higher start index (edit `seq` or add `--resume-index`;
   the current script restarts from zero and overwrites its own tagged files,
   never prior runs).

## Known failure modes (see FAILURE_RCA_LEDGER.jsonl)

* `mm.free_memory` + QIR fused QKV: dropping `_qir_fused_weight` breaks the
  next image because the source weights were discarded (replace mode). Keep
  `QIR12_DROP_FUSED=0` until an eviction-capable fusion lands.
* `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` keeps freed device memory
  mapped (device peak rose to 27.5 GB); do not use it for memory profiles.
* `torch.profiler` + ops tables around the VAE can take minutes; the timed
  numbers come from the non-profiled runs.
* MIOpen first-use find on new conv shapes can be very slow; keep the find-db
  and do not time the first call.
