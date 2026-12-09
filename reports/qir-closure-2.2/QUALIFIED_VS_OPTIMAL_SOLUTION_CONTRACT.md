# Qualified vs Optimal Solution Contract

Three independent qualifications are never interchangeable.

## Correctness qualification

The selected solution produced raw-byte identical output to the stock reference
on the tested input for that shape.

- Evidence: `delivery/qir-kernel-2.1/evidence/OPERATOR_VERIFY.json`
- Scope: 15/15 historical W7900 shapes; 3 real activation, 12 frozen random.
- This says nothing about whether another solution is faster.

## Performance qualification

The selected solution was measured faster than stock on the historical W7900
microbench.

- Evidence: `delivery/qir-kernel-2.0/evidence/GEMM_MICROBENCH_EXACT.jsonl` and
  `..._STOCK.jsonl`
- Scope: historical W7900 frozen stack; absolute ms not transferable to XTX.

## Optimality qualification

The selected solution was proven fastest among a defined candidate space under a
controlled measurement protocol.

- Evidence: `EXACT_SOLUTION_PROVENANCE_MATRIX.csv`
- Current state:
  - 3/15: bounded 160-candidate ledger fastest matches delivery;
  - 3/15: delivered ID differs from ledger fastest;
  - 9/15: no per-shape enumeration.
- Therefore: **global optimality is NOT established.** The bounded category-1
  result is the strongest current statement.

## Allowed / forbidden language

Allowed:

> "15 个已测真实 BF16 GEMM Shape 的经过数值验证且具有性能收益的 Solution Table。"

Forbidden:

> "15 个 Shape 已经过所有候选算法穷举，证明全部是最快 EXACT Solution。"

## Change control

The current CSV must not be changed without a new physical GPU receipt. Future
optimality claims require the controlled candidate competition defined in
`GPU_REQUALIFICATION_BACKLOG.md`, including all 15 shapes (plus 16384-token
extensions) and a pre-registered tie-break/ABBA protocol.
