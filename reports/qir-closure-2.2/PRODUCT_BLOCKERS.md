# Product Blockers

`PRODUCT_ADMISSION_NOT_ESTABLISHED` remains mandatory until every item below has
real product-owner acceptance.

| Blocker | Status | Required evidence |
|---|---|---|
| Real F0 source/workflows | `F0_PRODUCT_BASELINE_PENDING` | F0 commit, qwen_f0.py, dependencies, T2I and editing workflows |
| RX 7900 XTX 24GB | `TARGET_HARDWARE_PENDING` | 12-step XTX qualification with new CSV, 24GB memory, stability |
| 2048x2048/24 controlled performance | `NOT_ESTABLISHED_CONTROLLED_REMEASUREMENT_REQUIRED` | Independent A baseline, controlled order/allocator/cache/clock |
| BF16 high-resolution memory on 24GB | `NOT_ESTABLISHED` | Physically validated memory strategy; W7900 48GB peaks >24GiB |
| Native Editing / three-reference workflow | `INTEGRATION_NOT_PHYSICALLY_VERIFIED` | F0 editing A/B/C/D and semantics review |
| OCR acceptance | `OCR_NOT_RUN` | OCR engine output comparison; pixel exact is not text semantics |
| Human review | `HUMAN_REVIEW_PENDING` | Product-owner visual review package |
| 16h long window | `PRODUCT_LONG_WINDOW_PENDING` | 16h stability, worker restart/recovery |
| Corrected harness real-shape qualification | `PENDING` | L3 stock reference identity + L4 controlled benchmark |
| Solution optimality | `NOT_ESTABLISHED` | Per-shape bounded/exhaustive candidate competition for all 15+3 shapes |

The exact table, default-off runtime and W7900 reference receipts do not satisfy
these product blockers by themselves.
