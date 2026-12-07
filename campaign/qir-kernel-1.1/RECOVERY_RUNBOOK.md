# QIR-KERNEL-1.1 Recovery Runbook

## Persistent roots
- NFS evidence mirror: `/workspace/qir-kernel-1.1/` (verified NFS4, 25 GiB quota)
- Working tree: `/opt/work/qir11/repo` (branch `mission/qir-kernel-1.1-full-stack-dit-compute`)
- Model cache: `/opt/work/models` (not committed; SHA pins in `campaign/qir-kernel-1.1/MODEL_IDENTITY_MANIFEST.json`)
- Raw traces/profiles: `/opt/work/qir11/{traces,profiles}` (overlay; indexed by SHA256)

## Resume a GPU run
1. `cd /opt/work/qir11/repo`
2. `python -m bench.qir_kernel_lab.cli capability` (L0/L1 gate)
3. `python -m bench.qir_kernel_lab.cli bench-gemm --shape gate_up` (kernel microbench)
4. `python -m bench.qir_kernel_lab.cli ab --tag <tag> ...` (Contract B A/B)
5. `python -m bench.qir_kernel_lab.cli soak ...` (stability)

## Interrupted soak
`SOAK_RECORDS.jsonl` is appended per generation. Re-run with a new `--out`
directory and merge by `(w,h,prompt,seed)`; never delete partial records.

## GPU recovery
- Check `rocm-smi`; if a server is orphaned: `ss -ltnp | grep 819` then stop it,
  never attach to an unknown listener (ComfyServer refuses a bound port).
- If VRAM is stuck, kill leftover python/comfy processes and wait for `rocm-smi`
  used memory to return to the idle baseline (<0.1 GiB).

## Tamper checks
- `sha256sum` the frozen conditioning files and the built `libqirgemm.so` before
  resuming; evidence identity must match `EXPERIMENT_REGISTRY.jsonl`.
