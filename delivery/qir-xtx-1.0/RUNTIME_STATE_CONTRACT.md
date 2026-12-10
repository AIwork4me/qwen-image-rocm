# RUNTIME_STATE_CONTRACT — QIR-XTX-1.1 / R01.2

This contract defines what `state.json` may say, what each state may claim, and
which transitions are legal. It is enforced by `src/qir_xtx/state.py`
(`state_contract()` mirrors this document) and consumed by
`src/qir_xtx/activation.py` and `scripts/activate_profile.py`.

The core rule: **a state file records a decision, never a runtime fact.** Runtime
facts require dispatch evidence, and this build has no runtime to produce it.

## States

| State | Meaning | Reachable in this build |
|---|---|---|
| `OFF` | No optimization is requested. Stock path only. | yes (initial state) |
| `CANDIDATE` | A profile was named and a solution table was supplied. Nothing validated yet. | yes |
| `CONFIG_VALIDATED` | SDK identity accepted **and** at least one full GEMM signature admitted. Configuration only. | yes (ceiling) |
| `ACTIVE` | A runtime implementation applied the configuration to the process. | **no** — requires a runtime implementation that does not exist |
| `ACTUAL_DISPATCH_VERIFIED` | An observed dispatch receipt matches the claimed solution. | **no** |
| `RESTART_REQUIRED` | Configuration changed in a way the running process cannot adopt; restart needed. | **no** — implies a runtime applied something |
| `TAINTED` | The recorded state cannot be trusted; only rollback to `OFF` is allowed. | yes |

## Allowed transitions

```
OFF                      -> CANDIDATE
CANDIDATE                -> OFF | CONFIG_VALIDATED | TAINTED
CONFIG_VALIDATED         -> OFF | ACTIVE | RESTART_REQUIRED | TAINTED
ACTIVE                   -> OFF | ACTUAL_DISPATCH_VERIFIED | RESTART_REQUIRED | TAINTED
ACTUAL_DISPATCH_VERIFIED -> OFF | TAINTED
RESTART_REQUIRED         -> OFF | TAINTED
TAINTED                  -> OFF
```

Any other transition raises `ILLEGAL_TRANSITION`. `ACTIVE` additionally raises
`ACTIVATION_NOT_IMPLEMENTED` while `RUNTIME_IMPLEMENTATION_AVAILABLE` is false
(it is false in this build); `RESTART_REQUIRED` raises the same code because a
restart only makes sense after a runtime applied a configuration.
`ACTUAL_DISPATCH_VERIFIED` raises
`DISPATCH_EVIDENCE_REQUIRED` unless the evidence carries
`dispatch.status == "ACTUAL_DISPATCH_VERIFIED"`. `TAINTED` and
`RESTART_REQUIRED` require a non-empty reason (`REASON_REQUIRED`).

## Claims per state

Claims are **recomputed from the state on load**; a hand-edited `claims` object
is ignored. `claim_meanings` is written alongside so a reader does not have to
guess.

| State | `optimization_live` | `dispatch_verified` | `config_validated` | `stock_restored` | `activation_implemented` |
|---|---|---|---|---|---|
| `OFF` | false | false | false | false¹ | false |
| `CANDIDATE` | false | false | false | false | false |
| `CONFIG_VALIDATED` | false | false | true | false | false |
| `ACTIVE` | true | false | true | false | true |
| `ACTUAL_DISPATCH_VERIFIED` | true | true | true | false | true |
| `RESTART_REQUIRED` | false | false | true | false | true |
| `TAINTED` | false | false | false | false | false |

¹ `stock_restored` becomes `true` for `OFF` **only** when a rollback supplied a
verified restore artefact (`--stock-restore-evidence`). A plain rollback leaves
it `false`: `OFF` is a recorded decision, not a proof that the stock library
path was restored.

Claim meanings:

- `optimization_live` — the current process is executing an admitted optimized kernel.
- `dispatch_verified` — an observed dispatch receipt matches the claimed solution.
- `config_validated` — signature table admission and SDK identity were checked.
- `stock_restored` — the underlying stock library path was re-verified after rollback.
- `activation_implemented` — a runtime implementation performed the activation.

## What each state may and may not claim

- `CONFIG_VALIDATED` **may** say "the configuration is well formed and the SDK
  identity is the target". It **must not** say "the optimization is enabled",
  "the kernel is dispatched", "performance improved", or "production ready".
- `ACTIVE` (when a runtime exists) may say "a runtime applied the configuration".
  It does **not** prove dispatch: `dispatch_verified` stays false.
- `ACTUAL_DISPATCH_VERIFIED` may say "an observed dispatch matches the claimed
  solution". It does **not** prove byte-exact numerical equality; that is the
  numerical layer's job.
- `OFF` may say "no optimization is recorded as requested". It does **not** prove
  the stock library path is restored; only verified restore evidence may say so.
- `TAINTED` may say nothing except "the previous record is untrusted; roll back".

## Legacy files

The pre-R01 scaffold wrote `{"state": "ENABLED"}`. `ENABLED` was ambiguous
("a CSV row exists" vs "an optimization is live") and is not a contract state.
Such a file loads as `TAINTED` with reason `LEGACY_ENABLED_NOT_TRUSTED`; it can
only be rolled back to `OFF`. Unknown state strings behave the same
(`UNKNOWN_STATE_IN_FILE`).

## File format

```json
{
 "schema": "qir-xtx-runtime-state/2",
 "state": "OFF",
 "profile": null,
 "claims": { "...": false },
 "claim_meanings": { "...": "..." },
 "product_admission": "PRODUCT_ADMISSION_NOT_ESTABLISHED",
 "history": [{"at": "...", "from": "OFF", "to": "CANDIDATE", "reason": "..."}]
}
```

Writes are atomic (temporary file + `os.replace`). History entries are appended,
never rewritten. The default location is `$QIR_XTX_STATE_DIR` or `~/.qir_xtx`.

## Activation outcome in this build

With an admitted signature table and an accepted SDK identity, activation
returns:

```json
{"status": "ACTIVATION_NOT_IMPLEMENTED",
 "state_after": "CONFIG_VALIDATED",
 "claims": {"optimization_live": false, "dispatch_verified": false,
            "config_validated": true, "stock_restored": false,
            "activation_implemented": false}}
```

and exit code 10. This is a refusal to pretend, not a partial success.
