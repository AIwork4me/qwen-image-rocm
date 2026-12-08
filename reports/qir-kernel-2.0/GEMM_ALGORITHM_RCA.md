# QIR-KERNEL-2.0 — BF16 GEMM Algorithm Selection RCA

## 1. Original bottleneck

The frozen BF16 1024x1024 baseline spends most of a cached DiT step inside
`aten::mm` calls (QKV, attention-out, MLP gate/up, MLP down). Prior QIR-1.1
evidence already showed that the stock ROCm heuristic does not select the
fastest rocBLAS solution for these TN shapes, and a TunableOp search reached
+16% DiT speed at the cost of a numerical tier failure. That candidate was
never admitted.

## 2. Source-level root cause

PyTorch's ROCm GEMM path routes `at::cuda::blas::gemm` through rocBLAS (or
hipBLASLt) and lets the library heuristic choose a solution. The heuristic
optimizes a different objective (broad applicability) than "fastest legal
solution for this exact M/N/K on gfx1100". The libraries expose 160 explicit
rocBLAS solutions for each of the Qwen shapes.

Crucially, the solutions are not all numerically equivalent:

* solutions that keep the per-output sequential K accumulation order reproduce
  the stock result bit-for-bit;
* fast split/reassociated-K solutions differ by one or a few BF16 ULP in
  ~0.3% of elements.

The previous mission compared the fastest solution to the stock output and
correctly rejected it as Tier R. The missing step was a **quality-constrained
selection**: keep only bitwise-identical solutions, then choose the fastest
survivor. That candidate is numerically identical at operator level and is an
EXACT candidate, not an approximation.

## 3. Selection algorithm

For each real shape (TunableOp key = weight_rows x target_tokens x K):

1. Compute stock `torch.mm` output `C0`.
2. Enumerate `rocblas_gemm_ex_get_solutions` (160 solutions).
3. Run every solution on the same real weight and activation tensor.
4. Keep only `torch.equal(C, C0)` survivors.
5. Benchmark survivors with HIP events and pick the fastest.
6. Ship the solution ID in a TunableOp CSV bound to exact PT/HIP/rocBLAS/
   hipBLASLt/gfx validators; tuning is disabled at runtime.

## 4. Selected solutions and isolated GEMM gains

W7900-class 48GiB, real Qwen-Image 2.1 BF16 weights, random activations,
HIP-event medians. `qkv/out` uses `Gemm_Rocblas_-1140856068`; `gate/up` uses
`Gemm_Rocblas_-1140856061`; `down` uses `Gemm_Rocblas_-1140856068`.

| shape (weight rows × tokens × K) | stock ms | exact ms | reduction | bitwise |
|---|---:|---:|---:|---|
| 4096×4096×4096 | 2.655 | 1.836 | 30.9% | yes |
| 4096×6912×4096 | 4.191 | 3.081 | 26.5% | yes |
| 4096×8160×4096 | 4.987 | 3.673 | 26.3% | yes |
| 4096×12288×4096 | 7.184 | 5.519 | 23.2% | yes |
| 4096×16512×4096 | 9.622 | 7.475 | 22.3% | yes |
| 24576×4096×4096 | 13.734 | 11.465 | 16.5% | yes |
| 24576×6912×4096 | 24.601 | 20.449 | 16.9% | yes |
| 24576×8160×4096 | 29.456 | 24.152 | 18.0% | yes |
| 24576×12288×4096 | 44.247 | 36.385 | 17.8% | yes |
| 24576×16512×4096 | 60.098 | 49.109 | 18.3% | yes |
| 4096×4096×12288 | 8.413 | 5.992 | 28.8% | yes |
| 4096×6912×12288 | 14.055 | 10.326 | 26.5% | yes |
| 4096×8160×12288 | 16.254 | 12.370 | 23.9% | yes |
| 4096×12288×12288 | 24.754 | 20.260 | 18.2% | yes |
| 4096×16512×12288 | 32.326 | 27.312 | 15.5% | yes |

Source: `delivery/qir-kernel-2.0/evidence/GEMM_MICROBENCH_W7900.csv` (same-process
stock vs exact, HIP Event medians; 15 shapes, all bitwise).
The solution-selection sweep (960 rows) is in
`evidence/GEMM_SELECTION_W7900.jsonl`.

The absolute fastest solutions were often **not** bitwise (for example
`Gemm_Rocblas_-1140856080` at 1.841 ms on 4096³, vs the selected 1.875 ms
bitwise solution). They are excluded from the product table.

## 5. End-to-end effect on the frozen BF16 reference baseline

| resolution | steps | DiT baseline | DiT exact | reduction | decoded pixels |
|---|---:|---:|---:|---:|---|
| 1024x1024 | 24 | 37.459 s | 32.422 s | 13.45% | identical |
| 1024x1024 | 40 | 62.437 s | 52.390 s | 16.09% | identical |
| 1536x1152 | 24 | 73.818 s | 65.011 s | 11.93% | identical |
| 1920x1088 | 24 | pending | pending | pending | pending |
| 12288 tokens | 24 | pending | pending | pending | pending |
| 2752x1536 | 24 | 276.626 s | 259.793 s | 6.09% | identical |

At 1024 the cached step falls from ~1.558 s to ~1.348 s (24 steps) and from
~1.559 s to ~1.308 s (40 steps). VAE decode is unchanged. The high-resolution
gain is diluted by full attention, which this candidate does not touch.

## 6. Negative and excluded results

* Fastest-overall rocBLAS/hipBLASLt solutions that are not bitwise: excluded.
* `Gemm_Rocblas_-1140856079` (the historical TunableOp winner) is not bitwise
  on these shapes; its 8-step trajectory failed the inherited 0.05/0.9999 gate.
  It is not used.
* Tuning on the customer device is prohibited and disabled; unknown shapes fall
  back to the stock PyTorch path.
* hipBLASLt explicit algorithms were slower on the tested TN shapes and are not
  used.

## 7. Limitations

* Qualified only for the exact W7900-class gfx1100 48GiB stack fingerprint.
* The RX 7900 XTX 24GB is `TARGET_HARDWARE_PENDING`; the CSV must not be copied.
* Step-0 shapes (prefix + target) are not in the table and stay stock.
* The product F0 attention backend could not be frozen in this environment;
  the measured percentages are relative to the reconstructed SDPA baseline.
