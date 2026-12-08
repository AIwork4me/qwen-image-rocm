# LT00 — Backend Source-level RCA (ROCm 7.2.4 / rocBLAS 5.2.0.70204)

**Verdict up front:** on this stack, a **negative** rocBLAS solution index is a
**Tensile** solution, and a **positive** index is a **hipBLASLt** solution.
The QIR2.0/2.1 EXACT IDs (`-1140856068`, `-1140856061`) are therefore Tensile
kernels.  The previous "hipBLASLt vs rocBLAS" framing must be read as
"hipBLASLt vs rocBLAS/Tensile"; Q30 tests direct hipBLASLt as a genuinely
different backend.

Source: `ROCm/rocm-libraries` tag `rocm-7.2.4`, project `rocblas`
(installed packages `rocblas 5.2.0.70204`, `hipblaslt 1.2.2.70204`).

## 1. rocBLAS solution-index encoding

`projects/rocblas/library/src/include/tensile_host.hpp:61-70`:

```cpp
inline constexpr bool rocblas_default_solution_index(rocblas_int i) {
    return i == c_rocblas_default_solution || i == -1;
}
inline constexpr bool rocblas_hipblaslt_index(rocblas_int i) { return i > 0; }
inline constexpr bool rocblas_tensile_index(rocblas_int i) {
    return i < -c_rocblas_solutions_reserved;   // -10
}
```

`projects/rocblas/library/src/include/definitions.hpp:33-34`:

```cpp
const int c_rocblas_solutions_reserved = 10;
const int c_rocblas_bad_solution_index = 0x7fffffff;
```

`hipblaslt_host.cpp:555-565` maps a hipBLASLt algo to rocBLAS index as
`getIndexFromAlgo(algo) + 1` (one-based positive). `tensile_host.cpp:1082-1092`
maps Tensile index to `-(idx + 1) - 10` (negative).

## 2. Which backend does a call use?

`tensile_host.cpp:1143-1190`:

- `algo == rocblas_gemm_algo_solution_index` + negative index → `TensileOnly`;
- positive index → `hipBLASLtOnly`;
- otherwise (default/algo standard) → try hipBLASLt only if `useHipBLASLt(prob)`
  or `tryHipBLASLt`, else Tensile.

`handle.hpp:284-322`: `isDefaultHipBLASLtArch()` returns true only for
gfx1200/gfx1201/gfx950. **gfx1100 is not default-hipBLASLt.** With no
`ROCBLAS_USE_HIPBLASLT` env, W7900 default calls go to Tensile; setting
`ROCBLAS_USE_HIPBLASLT=1` forces the hipBLASLt path. QIR exact negative IDs
remain Tensile even with that env (`TensileOnly`).

## 3. Enumeration APIs

- PyTorch `GemmRocblas.h` uses `rocblas_gemm_ex_get_solutions_by_type`
  (beta) to get all matching solution IDs, then wraps each as
  `Gemm_Rocblas_<id>`.
- rocBLAS `rocblas_gemm_ex_get_solutions_by_type` (header
  `rocblas/internal/rocblas-beta.h:181-223`) returns solution indices, not
  algorithm descriptors; the installed rocBLAS links `libhipblaslt.so.1`
  and can return positive hipBLASLt indices too.
- Direct hipBLASLt `hipblaslt_ext::getAllAlgos` + `algoGetHeuristic` returns
  `hipblasLtMatmulHeuristicResult_t`; `getSolutionNameFromAlgo` and
  `getKernelNameFromAlgo` expose the actual kernel identity.

## 4. Library identity

| Library | Path | SHA256 |
|---|---|---|
| rocBLAS | `/opt/rocm/lib/librocblas.so.5.2.70204` | `3f0e5b227d6cf340ac94b08c3061429064f58e18ef62c883bbb543248e1e814b` |
| hipBLASLt | `/opt/rocm/lib/libhipblaslt.so.1.2.70204` | `4c89a592944beafe388d21cd491c654820baba3d0c12d35fb8fe7020722bb950` |
| rocBLAS gfx1100 code object | `rocblas/library/Kernels.so-000-gfx1100.hsaco` | `d12599c8d692d29e35eb41cab2a46075c8f060be4da57c5a6943de65becb1a93` |
| hipBLASLt gfx1100 code object | `hipblaslt/library/Kernels.so-000-gfx1100.hsaco` | `cf667872aa42800216383f4f9c95a5c07f982dc90b4361f86c67d898f14b2328` |

`ldd libtorch_hip.so` resolves both libraries to `/opt/rocm/lib` — no mixed
ROCM tree was observed.

## 5. Consequences for Q30

1. QIR2.1 EXACT rocBLAS = Tensile; direct hipBLASLt is a real cross-library
   candidate, not a re-label of the current table.
2. Positive rocBLAS solution indices can select hipBLASLt through rocBLAS;
   direct hipBLASLt enumeration gives the full algorithm space and kernel
   names.
3. The stock baseline on gfx1100 is Tensile default unless
   `ROCBLAS_USE_HIPBLASLT=1`; our fair benchmark keeps the environment
   unforced and records the actual backend for each arm.

## 6. Q30 corrected enumeration design (not executed)

The corrected `cross_library.cpp` uses:

- `rocblas_gemm_ex_get_solutions` on the concrete problem (beta API) and
  executes every returned ID with `rocblas_gemm_algo_solution_index`;
- direct `hipblaslt_ext::getAllAlgos` + `algoGetHeuristic` with the corrected
  TN/NN descriptors;
- a GPU uint16 compare kernel against the stock reference (no D2H per
  candidate);
- ABBA 10 warmup / 30 timed for stock, QIR2.1 exact, fastest rocBLAS exact,
  fastest hipBLASLt exact and fastest hipBLASLt overall;
- a CPU `--preflight` that rejects `ldc != m`, inner-dimension mismatch, and
  the old `opB=T` NN mutation before any GPU allocation.

The first layout self-test wedged the W7900 compute queue because an early
helper passed `ldc = n` (tokens) instead of `ldc = m` (output features). The
source is fixed and guarded; the fresh run is `BLOCKED_DEPENDENCY`. See
`LT_GPU_WEDGE_RCA.md`.
