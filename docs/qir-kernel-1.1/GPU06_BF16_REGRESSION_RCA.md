# GPU06 — GEMM Sweep Recovery & BF16 Regression Closure

## 1. Sweep tool repair (B01/B02)

Root cause: the layout/numeric check copied `cm*cn*2` bytes of **bf16** output
into a `std::vector<float>` and compared the bit pattern as float. Both rocBLAS
and hipBLASLt tools had the same bug. The GEMMs themselves were correct.

Fix:
- decode bf16 (`uint16 << 16` → float) before comparison;
- independent small problem 7×5×3 with asymmetric data;
- transpose negative control must NOT match;
- `LAYOUT_CHECK PASS` on both tools.

This reopens the 1.0 sweep data: the libraries were not wrong; the checker was.

## 2. BF16 algorithm sweep

| Shape | torch default | rocBLAS best | hipBLASLt best | TunableOp |
|---|---:|---:|---:|---:|
| 4096³ | 52.5 | 56.4 | 52.0 | 68.8 |
| 4096×24576×4096 | 59.5 | 69.8 | 37.2 | 71.6 |
| 4096×4096×12288 | 50.7 | 74.4 | 40.8 | 72.8 |
| 16384×24576×4096 | 57.0 | — | — | 70.7 |

The rocBLAS default heuristic chooses a clearly slower solution for these TN
shapes. TunableOp selects `Gemm_Rocblas_-1140856079` for all tuned DiT shapes.
The results file (`tunableop_results0_full.csv`, 72 entries including VAE/attention
NN shapes) is bound to gfx1100/ROCm 7.2.4/torch 2.10 and must be regenerated after
any stack change.

## 3. BF16 regression RCA

- Current stack fresh BF16 40-step = 62.341 s DiT (1.0: 62.413 s); historical
  Windows lab was 53.88 s DiT / 55.21 total.
- The gap is **algorithm selection**, not a broken kernel: the same current stack
  reaches 69.8–74.4 TFLOPS with explicit rocBLAS solutions and 68.8–72.8 with
  TunableOp, versus 50.7–59.5 default.
- No ROCm stack bisect was run (B08 NOT_RUN); a single-stack A/B was not possible
  without breaking the environment. The library-level evidence is sufficient for
  the performance RCA.

## 4. 40-step revalidation

| | DiT | Total | cached | VAE |
|---|---:|---:|---:|---:|
| Fresh baseline | 62.341 | 63.663 | 1.559 | 0.912 |
| TunableOp | **52.385 (−16.0%)** | **53.682 (−15.7%)** | **1.309** | 0.869 |
| Historical target | — | 55.21 | — | — |

Performance target exceeded; ≤50 s stretch not reached.

## 5. Numerical verdict

Tier R. 8-step fixed-cond trajectory: max|Δ| 0.133→2.07, cosine 0.9984, which
violates the inherited Tier-N gate (0.05 / 0.9999). Image-level: LPIPS 0.0023–0.011,
SSIM 0.99+, OCR exact. The candidate is not admitted to Safe; it is an opt-in
performance mode pending human review and, if desired, a separately pre-registered
image-level numeric contract in a future mission.

## 6. Upstream minimal reproducer

`kernels/rdna3/hipblaslt_sweep.cpp` and `rocblas_sweep.cpp` are self-contained
reproducers with the corrected checks. The rocBLAS solution IDs and TunableOp CSV
are included as evidence, not as a portable production dependency.
