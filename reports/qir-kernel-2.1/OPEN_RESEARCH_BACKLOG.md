# Open research / product backlog

| ID | Item | Why open | Next action |
|---|---|---|---|
| B01 | F0 product baseline A/B/C/D | F0 source and workflows inaccessible | obtain F0 commit/deps; run `F0_INTEGRATION_CONTRACT` |
| B02 | RX 7900 XTX 24GB requalification | no physical XTX | run `qualify_rx7900xtx_linux.sh`, build target CSV |
| B03 | 16384-token exact GEMM (2048²) | not in 15-shape table; C07 falls back | bounded rocBLAS enumeration + bitwise selection; new table hash/profile |
| B04 | 16h product long-window | bounded 30-request mixed queue only | dedicated long-window gate on product hardware |
| B05 | Human quality review | pending | review A/D contact sheets for portraits/text/products |
| B06 | OCR engine scoreboard | no OCR engine in lab image; pixel exact | install approved OCR engine and score candidate/baseline vs expected text |
| B07 | Multi-seed high-res 40-step | one seed per resolution | add 3 seeds at 1920/2048x1536/2048² |
| B08 | Editing / multi-reference workflow | F0 editing unavailable | verify ref_latents order, identity preservation, conditioning semantics |
| B09 | 100-request mixed queue | 30-request bounded queue | extend on product worker |
| B10 | Process-wide multi-tenant safety | TunableOp singleton cannot be cleared | keep dedicated-worker requirement; investigate worker pool isolation |
| B11 | 40/40 trajectory at high resolution | final pixel/latent exact measured; per-step trace only where scheduled | run trace A/D at 1920/2048x1536/2048² |
| B12 | LPIPS / full reference metrics | not admission criteria here | add when pixel differences appear |
| B13 | Reset W7900 compute queue and rerun corrected Q30 | early Q30 harness `ldc=n` OOB wedged the queue | host PCIe reset / amdgpu debugfs recovery / pod reschedule; run `cross_library --preflight` first |
| B14 | Close 15-shape EXACT provenance | only 6/15 have QIR2.0 per-shape enumeration; 3/6 delivery IDs differ from ledger fastest | full `rocblas_gemm_ex_get_solutions` + stock raw-byte screen + ABBA |
| B15 | Correct NN / weight prepack qualification | old NN claim retracted; prepack break-even unknown | run corrected NN descriptor, record duplicate bytes and break-even |
| B16 | BF16 fused QKV GPU qualification | CPU algebra only; +3 GiB duplicate | run fused N=12288 vs 3x EXACT with split/copy accounting |
| B17 | RX 7900 XTX 24GB Q30 requalification | no physical XTX | after W7900 Q30 closure, run 24GB peak and QKV residency tests |
