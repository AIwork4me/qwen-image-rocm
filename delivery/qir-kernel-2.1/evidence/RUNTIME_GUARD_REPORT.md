# Q22 — Runtime Guard and Transactional Activation

## Design

Four independent layers, all fail-closed, evaluated once at activation:

| Layer | Checks | Evidence field |
|---|---|---|
| L1 Platform | Linux, HIP visible, gfx1100, VRAM range (W7900 48GiB), VBIOS/PCI recorded | `platform.*` |
| L2 Environment | live TunableOp validators (PT/HIP/HIPBLASLT/ROCBLAS/GCN), torch/hip/rocblas stack, CSV SHA256, product status, no forced env, no external filename | `environment.*` |
| L3 Operator | strict CSV parse, TN layout `lda=k, ldb=k, ldc=m`, BF16 op signature, explicit solutions, exact 15-shape set | `operator.*` |
| L4 State | TunableOp not already enabled, no forced-enable env, zero pre-existing results, no readable default cache with GEMM rows | `state.*` |

The W7900 profile has `auto_enable_allowed=false`: `QIR21_EXACT_GEMM=auto`
does not activate it. `on` still requires every guard. Default is `off`.

## State machine

```
DISABLED -> PREFLIGHT -> VALIDATED -> ACTIVATING -> ACTIVE
                 |            |            |
                 v            v            v
           SAFE_FALLBACK   ROLLED_BACK   TAINTED
```

* Preflight performs no TunableOp mutation. The result-manager probe runs on a
  non-existent sentinel filename so a user cache is never read during
  inspection.
* If the process is not pristine (results, cache file, forced env, another
  component enabled TunableOp), activation is refused before loading anything.
* If loading or self-test fails after `read_file`, TunableOp is disabled again,
  a reason code is emitted, and the process is marked TAINTED. Guaranteed stock
  recovery then requires a worker restart (PyTorch has no clear API).
* Repeated activation is idempotent; concurrent activation is serialised by a
  process lock (T16/T17).

## Physical overhead (W7900, this build)

| Measurement | Value |
|---|---:|
| status lookup (median) | 0.08 µs |
| hot dispatch guard (median) | 0.91 µs |
| hot dispatch guard (p95) | 0.96 µs |
| preflight warm (table+state) | 0.16 s |
| CSV load into TunableOp | 0.10 ms |
| activation self-test (2 GEMMs) | 0.28 s |
| full activation including self-test | 0.63 s |
| cold first-touch preflight (includes HIP context) | 1.78 s |

Guard overhead is outside the generation hot path. The dispatch guard is not
called per GEMM by the adapter (TunableOp itself is the dispatch); it is used by
health checks and by any host that wants a cheap liveness check.

## Actual dispatch / fallback rate

3-step 1024² BF16 run, table active, verbose=3:

* 577 table hits (`ResultEntry found`) for the three 4096-token shapes;
* 444 `no result, using default` calls for prefix/unknown shapes;
* no tuning, no untuned recording.

The unknown-shape path is the stock PyTorch `Default` GEMM; direct microbench
and full pipeline pixel hashes confirm it.

## Known limitation

The TunableOp singleton is process-wide. Another ComfyUI node or custom code
can re-enable or disable it after QIR2.1 activation (T18 detects but cannot
prevent this). Product admission therefore requires a dedicated worker process;
the adapter does not claim multi-tenant process isolation.
