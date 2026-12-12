# INCIDENT 001 — E0044 pilot aperture violation (2026-12-12 22:36)

## What happened
E0044 (pilot, research-8g) aborted at wall 34.4s, worker rc=-6 (SIGABRT class).
Signature: GPU stall 30s (rptr=305 wptr=309), error 41, then
`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` on two queues. Host remained healthy;
supervisor recovered VRAM (vram_recovered=true). No WHEA/hardware event.

## Where
Ledger shows: run_begin -> corpus BDU1024 -> (died before ref_done).
Death point = `fp32_ref_chunked` (pure torch chunked matmul/softmax reference),
i.e. a long chain of unsynced torch kernel launches.

## Process-state difference vs QIR-A7-F0 (where the same ref ran safely)
This process imports the FA02 stack (aiter dao_ai -> triton runtime, early
module-level driver init) BEFORE any torch compute. Same env recipe
(HSA_ENABLE_DXG_DETECTION=1, ROCPROFILER_REGISTER_ENABLED=0) was set.
Matches the known E0036/E0037 class on this host: chained unsynced submissions
after nontrivial runtime state changes can wedge a queue -> aperture violation.
Kernel identity not identified by the runtime dump (async error, kernel <not identified>).

## Mitigation (pre-registered before any formal measurement; no gate change)
fac-side wrapper `fp32_ref_chunked_synced` (fac_operator.py): torch.cuda.synchronize()
after EVERY q-chunk of the reference computation. The frozen qaf_common.py is NOT
modified (its hash stays as locked). The reference is untimed (numerics only),
so the sync does not affect any performance protocol. GPU cooldown 60s observed
before next GPU job; vramwait gate re-checked (23GB+) by run_fac.

## Classification
GPU_SAFETY_INCIDENT_RESOLVED_BY_SYNC — consistent with QIR-A7-F0 E0036/E0037
isolation ("每次调用后同步=10/10 通过"). Root cause attribution stays bounded:
sync-after-chunk avoids it; underlying ROCm/WSL2 queue fragility unchanged.
