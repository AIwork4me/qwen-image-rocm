# QIR-A7-FA2 Delivery Index

Branch: `mission/qir-a7-fa2-real-competition` (from QIR-A7-F0 final 227fe3b)
Experiment ledger: E0038–E0060 (machine ledger ~/qir/bf16_12/ledger/, mirror
deliverables/QIR-BF16-1.2/evidence_index/)

## Verdict chain
- MISSION_STATUS: **COMPLETE (with FA01 bounded-build exception documented)**
- Competition gate: PASSED (2 independent public kernel implementations ran
  real gfx1100 GPU kernels; FA02 covered all 4 workpoints; FA01+FA02 official
  routes both attempted with evidence)
- FAC32 final verdict: **E-leaning split** — public FlashAttention (official
  Triton AMD FA2) beats A7 STRICT on 4/4 (practical-behind), beats A7 PERF on
  2/4, ties 1/4, inconclusive 1/4. A7's kernel-only long-seq lead (8%) and
  block-level parity preserved. FA05 (only other runnable public impl)
  disqualified on numerics.
- Research decision: TARGETED_A7_OPTIMIZATION (Report 8).

## Where everything is
- Charter/protocol/gates: MISSION.md, EXPERIMENT_PROTOCOL.md, ACCEPTANCE_GATES.json
- Backend truth: BACKEND_REGISTRY.json, reports/REPORT_2
- Raw measurements: raw_results/ (SHA256SUMS.raw; 27 artifacts)
- Statistics: statistics/FAC_TRACK_P_STATS.json, FAC_TRACK_T_STATS.json,
  FAC_BLOCK_STATS.json
- Reports 1–9: reports/
- Incidents: incident_reports/INCIDENT_001 (aperture-violation, mitigated)
- Safety: FAC27 fault-injection PASS (raw_results/FAC27_supervisor_tests.txt)
- Build recipes (reproduction): benchmarks/fac_build_fa01.py,
  fac_build_fa05.py, fac_backends.py + compatibility_patches/
- Attribution: profiler/ + raw_results/triton_kernel_meta.json

## Machine-side assets (outside repo, referenced)
- ~/qir/a7_fa2/: evidence/, src/ (fa_tar, ck_x2, rocWMMA, RDNA3-minimal),
  fa2_site (FA02 carrier), build/fa05, inc_extra, triton_cache, logs/
- Wheel of record: flash_attn-2.8.4-py3-none-any.whl
  sha256 aa7d8f2fec69970557dc52931e29308e7195b6b6e555a918a31af7c579a57670

## Reproduction quickstart (WSL2, same machine)
1. venv ~/qir/bf16/venv with env recipe
   HSA_ENABLE_DXG_DETECTION=1 ROCPROFILER_REGISTER_ENABLED=0
2. FA02: PYTHONPATH=~/qir/a7_fa2/fa2_site (wheel + carrier as built here)
3. FA05: python missions/QIR-A7-FA2/benchmarks/fac_build_fa05.py (loads
   cached build in ~/qir/a7_fa2/build/fa05)
4. Series: benchmarks/fac_batch.sh trackP|trackT|block (supervised,
   specs auto-generated)
5. Stats: benchmarks/fac_stats.py <jsonls...> out.json
