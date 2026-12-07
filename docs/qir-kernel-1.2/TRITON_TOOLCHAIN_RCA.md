# Triton `libdevice.rint` RCA (QIR-1.2 / H04)

Probe: `bench/qir_kernel_lab/triton_rca.py`, recorded in
`artifacts/h08/triton_rca.json` (local raw store).

Observed on Triton 3.6.0+rocm7.2.4:

```
triton 3.6.0+rocm7.2.4.git4ed88892
torch  2.10.0+rocm7.2.4
triton.language.extra.libdevice: has rint: true
triton.language.extra.hip.libdevice: AttributeError: no attribute 'rint'
compile_and_run: FAIL
```

Interpretation: the historical blocker is real but its location is the
architecture-specific `hip` libdevice wrapper, not the generic one. The HIP
module does not re-export `rint` (it exposes `llrint`/`rint` only in the generic
namespace). The 0.2.42 comfy-kitchen Triton comparison could therefore not be
built without a semantic change to rounding (forbidden) or an upstream fix.
Status: **BLOCKED_TOOLCHAIN (confirmed variant)**. The correct fix is in the
Triton AMD libdevice shim, not in our kernel; no incorrect `rint` replacement is
used.
