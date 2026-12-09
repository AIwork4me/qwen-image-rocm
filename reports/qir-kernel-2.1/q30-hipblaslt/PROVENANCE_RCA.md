# Q30 EXACT Solution Provenance RCA

This is a reconciliation of existing physical receipts. It is not a new GPU run.

- Delivery table: `/work/qwen-image-rocm/delivery/qir-kernel-2.1/configs/gemm_exact_w7900_linux.csv`
- Table SHA256: `f7386f47bd2f318ff4536507d4751420d7ec9c9ac60f5c409dcb9124ae0e4afb`
- QIR2.0 selection ledger: `/work/qwen-image-rocm/delivery/qir-kernel-2.0/evidence/GEMM_SELECTION_W7900.jsonl` (SHA256 `77ba7fecf78db2c83cecaf75a95aeb0a1c2d7627eec3b2aca446c86395049408`)
- Delivery rows: **15**
- Rows with a QIR2.0 per-shape enumeration: **6**
- Rows without a per-shape enumeration: **9**
- Rows where the QIR2.0 fastest EXACT differs from the delivered ID: **3**

## Findings

1. The QIR2.0 selection ledger is a 6-shape representative sweep (`4096x4096x4096`, `4096x16512x4096`, `24576x4096x4096`, `24576x16512x4096`, `4096x4096x12288`, `4096x16512x12288`), 160 candidates each.
2. The 15-row QIR2.1 table includes 9 token sizes that were never in that sweep. Their exact-solution IDs are supported only by the later 15-shape microbench, not by a candidate competition.
3. In 2 of the 6 enumerated shapes the delivered ID is not the fastest EXACT candidate in the same ledger; the later microbench re-ranks the candidates. The differences are small (mostly <3%) and cross-run. A controlled A/B is required.
4. The QIR2.1 `qualified_shapes.json` evidence pointer (`evidence/GEMM_SELECTION_W7900.jsonl`) is not present in the QIR2.1 package. The only copy is the QIR2.0 6-shape ledger.

## Per-shape status

| shape | delivered | stock ms | exact microbench ms | enum? | candidates | exact | fastest EXACT | fastest ms | status |
|---|---|---:|---:|---|---:|---:|---|---:|---|
| 4096x4096x4096 | Gemm_Rocblas_-1140856068 | 2.655 | 1.836 | yes | 160 | 74 | -1140856063 | 1.942 | EVIDENCE_FASTEST_DIFFERS_FROM_DELIVERY |
| 4096x4096x12288 | Gemm_Rocblas_-1140856068 | 8.412 | 5.992 | yes | 160 | 74 | -1140856068 | 6.462 | EVIDENCE_PRESENT |
| 4096x6912x4096 | Gemm_Rocblas_-1140856068 | 4.191 | 3.081 | **no** | 0 | 0 | - | - | NO_PER_SHAPE_ENUMERATION |
| 4096x6912x12288 | Gemm_Rocblas_-1140856068 | 14.055 | 10.326 | **no** | 0 | 0 | - | - | NO_PER_SHAPE_ENUMERATION |
| 4096x8160x4096 | Gemm_Rocblas_-1140856068 | 4.987 | 3.673 | **no** | 0 | 0 | - | - | NO_PER_SHAPE_ENUMERATION |
| 4096x8160x12288 | Gemm_Rocblas_-1140856068 | 16.254 | 12.370 | **no** | 0 | 0 | - | - | NO_PER_SHAPE_ENUMERATION |
| 4096x12288x4096 | Gemm_Rocblas_-1140856068 | 7.184 | 5.519 | **no** | 0 | 0 | - | - | NO_PER_SHAPE_ENUMERATION |
| 4096x12288x12288 | Gemm_Rocblas_-1140856068 | 24.754 | 20.260 | **no** | 0 | 0 | - | - | NO_PER_SHAPE_ENUMERATION |
| 4096x16512x4096 | Gemm_Rocblas_-1140856068 | 9.622 | 7.475 | yes | 160 | 74 | -1140856068 | 7.682 | EVIDENCE_PRESENT |
| 4096x16512x12288 | Gemm_Rocblas_-1140856068 | 32.326 | 27.312 | yes | 160 | 74 | -1140856068 | 28.693 | EVIDENCE_PRESENT |
| 24576x4096x4096 | Gemm_Rocblas_-1140856061 | 13.734 | 11.465 | yes | 160 | 74 | -1140856068 | 12.225 | EVIDENCE_FASTEST_DIFFERS_FROM_DELIVERY |
| 24576x6912x4096 | Gemm_Rocblas_-1140856061 | 24.601 | 20.450 | **no** | 0 | 0 | - | - | NO_PER_SHAPE_ENUMERATION |
| 24576x8160x4096 | Gemm_Rocblas_-1140856061 | 29.457 | 24.152 | **no** | 0 | 0 | - | - | NO_PER_SHAPE_ENUMERATION |
| 24576x12288x4096 | Gemm_Rocblas_-1140856061 | 44.247 | 36.385 | **no** | 0 | 0 | - | - | NO_PER_SHAPE_ENUMERATION |
| 24576x16512x4096 | Gemm_Rocblas_-1140856061 | 60.098 | 49.109 | yes | 160 | 74 | -1140856063 | 49.706 | EVIDENCE_FASTEST_DIFFERS_FROM_DELIVERY |

## Consequence

Q30 cannot close the provenance gap without a new controlled candidate sweep. The corrected `cross_library.cpp` is the tool for that sweep; the physical run was blocked by the W7900 compute-queue wedge documented in `LT_GPU_WEDGE_RCA.md`.
The QIR2.1 delivery table remains unchanged; no row is deleted.
