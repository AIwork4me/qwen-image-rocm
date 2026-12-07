# VAE MIOpen Find/Solver Plan (QIR-1.2 remaining work)

Status: **BLOCKED_TIMEBOX** in QIR-1.2. The measurement that motivates it is in
H05/H06: on this ROCm 7.2.4 stack the bf16 2D VAE convolutions select
`naive_conv_ab_nonpacked_fwd_nchw_*` + `Im2d2Col_v2` + Tensile GEMM, not a
fused implicit-GEMM solver; the 2048² peak carries ~2.8 GiB of non-torch device
memory (workspace) and the convs remain the dominant decode cost.

## Plan (execute once per GPU/ROCm/MIOpen/Shape/dtype/Layout)

1. Enumerate the real conv shapes from `VAE_CONV_SHAPE_INVENTORY.csv` at 1024²
   and 2048².
2. For each shape, run a standalone MIOpen/PyTorch find with
   `torch.backends.cudnn.benchmark=True` (MIOpen find) or `MIOPEN_FIND_MODE` /
   `MIOPEN_FIND_ENFORCE=SEARCH` in an isolated process; persist the find-db.
   Do **not** time the first call; record find time separately.
3. Enforce a workspace cap appropriate for the 22/16 GiB budgets and record
   which solvers are excluded.
4. Re-run the VAE bitwise/quality gate: any solver change is Tier N unless the
   decode output remains byte-identical.
5. Bind the cache to GPU SKU + ROCm + MIOpen + shape + dtype + layout; never
   reuse the W7900 cache on an XTX.
6. Acceptance: same-quality decode faster, or same-speed decode with lower
   peak; otherwise keep the current path.
