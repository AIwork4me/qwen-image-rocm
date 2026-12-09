# Q30 hipBLASLt / rocBLAS competition lab

**Status: BLOCKED** — the W7900 compute queue wedged during the first corrected
layout self-test. The source and CPU oracles are retained and guarded; the
fresh GPU run must be repeated after a host-level reset or pod reschedule.
See `reports/qir-kernel-2.1/q30-hipblaslt/LT_GPU_WEDGE_RCA.md`.

## Build

```sh
hipcc -O3 -std=c++17 -I/opt/rocm/include cross_library.cpp \
  -L/opt/rocm/lib -lhipblaslt -lrocblas -o cross_library
```

## Safety preflight (CPU only, no GPU allocation)

```sh
./cross_library --preflight --mode tn --M 4096 --N 24576 --K 4096
./cross_library --preflight --mode nn --M 4096 --N 4096 --K 4096
# mutations must be rejected:
./cross_library --preflight --mode tn --M 17 --N 13 --K 11 --mutate ldc_tokens
./cross_library --preflight --mode nn --M 64 --N 64 --K 64 --mutate old_nn_opb_t
./cross_library --preflight --mode nn --M 48 --N 40 --K 56 --mutate old_nn_opb_t
```

`--preflight` is mandatory before any device run. It rejects:
`ldc != m`, inner-dimension mismatch, and the old NN `opB=T` mutation.

## Correct competition

Inputs are raw BF16 `a.bin` (M,K), `b.bin` (TN: N,K; NN: K,N), and `ref.bin`
(M,N) written by `prep_case.py`. The stock reference is produced by PyTorch
stock BF16 on the same tensors.

```sh
./cross_library --mode tn --a .../a.bin --b .../b.bin --ref .../ref.bin \
  --out harness.json --M 4096 --N 4096 --K 4096 \
  --workspace-mb 512 --rocblas-solution -1140856068 \
  --warmup 10 --iters 30
```

The program:

1. runs the stock rocBLAS default and compares it to `ref` bitwise;
2. runs the supplied QIR2.1 solution id with
   `rocblas_gemm_algo_solution_index`;
3. enumerates the concrete problem with `rocblas_gemm_ex_get_solutions` and
   executes every returned negative Tensile / positive hipBLASLt id;
4. enumerates direct hipBLASLt algorithms for the TN/NN descriptor;
5. compares on GPU against `ref` and records bitwise/diffs/max_abs;
6. benchmarks the final arms in ABBA order (10 warmup, 30 timed).

## Layout / algebra oracles (CPU only)

```sh
python3 layout_oracle.py       # TN/NN descriptors + old-bug retraction
python3 qkv_fusion_oracle.py  # QKV concat/split bit identity
python3 model_memory.py       # 24GB residency accounting
python3 build_provenance.py   # QIR2.0/QIR2.1 provenance chain
python3 build_scoreboards.py  # corrected scoreboards
python3 retrospective.py      # retained first-run TN screen
```

Outputs go to `bench/results/qir-kernel-2.1/q30-hipblaslt/` and
`reports/qir-kernel-2.1/q30-hipblaslt/`.

## Legacy files

`hipblaslt_exact*`, `run_cross_library.py`, `nn_layout_test.py`,
`fused_qkv.py` and `q30_summarize.py` belong to the superseded first Q30 run.
They now refuse to run unless `Q30_ALLOW_LEGACY_INVALID=1`; do not use them for
new evidence. Their raw results are retained only for the retraction audit.
