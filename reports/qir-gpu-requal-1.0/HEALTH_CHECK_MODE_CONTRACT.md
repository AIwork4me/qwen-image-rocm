# Health Check Mode Contract (QIR-TRANSFER-2.2.1, G01 correction)

Default runtime policy is OFF. `rc=0` never means product admission.
`product_admission` is always `PRODUCT_ADMISSION_NOT_ESTABLISHED` in this
mission unless a separate Gate P program is completed.

| Mode | GPU | VAE | Actual dispatch | Success condition | Failure rc |
|---|---|---|---|---|---|
| `package` | no | no | no | manifest, CSV SHA/validators/entries, evidence refs valid | 5 |
| `preflight` | yes | no | no | platform + stack + table + state guards pass, no activation | 6 |
| `runtime` | yes | no | **not required / not claimed** | activation, table load and numerical self-test pass; rollback disables TunableOp | 7 |
| `physical` | yes | yes | **required** | `runtime` + oracle proves explicit solution on a qualified shape and stock on an unknown shape + strict VAE operator test passes | 8 |
| `off` | no* | no | no | live process has `TunableOp.enabled == False`, no forced `PYTORCH_TUNABLEOP_ENABLED=1`, no loaded results | 7 |

\* `off` only inspects the importing process; it does not enumerate other
processes. A worker that was previously activated still requires a restart;
the mode reports this through the state snapshot and never claims that a
different process was restored.

Specific corrections in this mission:

- `runtime` explicitly records `actual_gemm_dispatch_verified = None` and
  `status = NOT_OBSERVED_NEEDS_TRACE`. A PASS in this mode must not be used as
  a dispatch claim.
- `physical` runs the oracle in a dedicated child process. It fails if the
  oracle is unavailable, if the trace is missing/malformed/stale, or if the
  explicit solution id differs from the CSV.
- `off` no longer treats PyTorch's default tuning flag as a failure when
  TunableOp itself is disabled; it fails when the runtime is actually enabled
  or when `PYTORCH_TUNABLEOP_ENABLED=1` makes stock fallback impossible.
- The VAE self-test uses initialised parameters. The historical test built
  `comfy.ops.disable_weight_init` modules whose `reset_parameters()` is a
  no-op, so it compared uninitialised (sometimes NaN) memory. The current test
  initialises weights, requires finite repeatable stock output, raw-byte
  equality, at least one real Conv2D hit, three guard fallbacks (T=2,
  non-zero temporal padding, non-zeros padding mode), a bitwise rollback, and
  a disabled state after uninstall.
