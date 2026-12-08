# Q12 — Stability, Failure Recovery & Long-window Status

## 1. Bounded mixed queue (executed)

A 30-request mixed queue was executed on the qualified exact-GEMM path:

- prompts: p1-zh-scene, p2-en-scene, p3-poster-text (cycling);
- seeds: 30 values (42, 1337, 20261030, 7, 11, …, 1009);
- resolutions: 24× 1024×1024, 4× 1536×1152, 2× 1920×1088;
- 24 Euler-simple steps, CFG 1, batch 1, frozen conditioning;
- one fresh ComfyUI server, all requests in one window;
- every request recorded in `MIXED_QUEUE_LEDGER.jsonl`; failures are not
  deleted or retried silently.

Result: **30/30 PASS, 0 failures**, peak sampled VRAM 24,439.9 MB, wall p50
38.79 s / p95 75.94 s. The ledger is
`delivery/qir-kernel-2.0/evidence/MIXED_QUEUE_LEDGER.jsonl`; summary and
scoreboard are `STABILITY_SUMMARY.json` / `STABILITY_SCOREBOARD.csv`.
The soak is a bounded stability observation, **not** the 16-hour product gate.

## 2. Failure policy

- Any failed request is recorded with `status=FAIL` and the error string.
- No implicit retry hides a first failure.
- The `runtime_memory_guards.py` OOM helper reports the first failure and only
  retries the explicitly requested number of times.
- The fallback path is the stock PyTorch GEMM; it is exercised by
  `tests/test_fallback.py` and by unknown shapes.

## 3. Memory

- Peak sampled VRAM per request is recorded in the ledger. The 1024² block
  stays ~20.27 GB; the 1536×1152 requests ~22.75 GB; the 1920×1088 requests
  ~24.43 GB. Per-resolution peaks are stable; the later requests are the
  scheduled 1536/1920 cases, not a leak. No monotonic within-resolution growth
  was observed across the 30-request window.
- Allocator fragmentation / leak over a 16h window is **not** established.
- 24GB OOM/recovery on RX 7900 XTX is `TARGET_HARDWARE_PENDING`.

## 4. Not run

- 16h long-window release-candidate stability: `PRODUCT_LONG_WINDOW_PENDING`.
- Cancellation, invalid tuning config, version-mismatch, model-switch stress:
  not executed on the real product runtime (source inaccessible).
- Multi-process concurrent serving: not executed.

## 5. Verdict

- Bounded 30-request mixed queue: **PASS** (0 failures, 30/30).
- Exact numbers: `STABILITY_SUMMARY.json`, `STABILITY_SCOREBOARD.csv`.
- Product long-window: `PRODUCT_LONG_WINDOW_PENDING`.
