# Evidence index

## R01 (work package) evidence — this subtree

| Path | Content |
|---|---|
| `evidence/R01_PYTEST.txt` | raw pytest output for `delivery/qir-xtx-1.0/tests` including the summary line |
| `evidence/R01_QUALIFY_CLI.json` | real `python -m qir_xtx.qualify` runs: argv, exit code, stdout |
| `evidence/R01_HEALTH_CHECK.json` | real `scripts/health_check.py` + `scripts/preflight.py` runs on the Windows host |

Package-level deliverables: `TRANSFER_SCAFFOLD_RCA.md`,
`SDK_IDENTITY_CONTRACT.json`, `RUNTIME_STATE_CONTRACT.md`,
`HEALTH_CHECK_MUTATION_RESULTS.json`, `DELIVERY_CPU_ACCEPTANCE.json`,
`R01_GATE_VERDICT.json`.

**No Linux GPU physical qualification was performed.** The Windows host has an
RX 7900 XTX with ROCm 7.14.1; its GPU was used only for the stock numerical
self-test and baseline, never as a qualification of the Linux target.

## Campaign evidence (outside this subtree, repository root)

The authoritative raw campaign evidence lives in the campaign directory:

| Path | Content |
|---|---|
| `campaign/qir-xtx-1.0/windows_native/X00/` | GPU identity, capability matrix, ROCm/library identity |
| `campaign/qir-xtx-1.0/windows_native/X01/` | full-model runs, images, reproducibility |
| `campaign/qir-xtx-1.0/windows_native/X03/` | 18-shape GEMM runs, scoreboard, summary |
| `campaign/qir-xtx-1.0/windows_native/X04/` | attention backend results + RCA |
| `campaign/qir-xtx-1.0/windows_native/X06/` | VAE Conv3d/Conv2d operator result |
| `campaign/qir-xtx-1.0/windows_native/X07/` | memory timeline + RCA |
| `campaign/qir-xtx-1.0/windows_native/X08/` | fused QKV result + report |
| `campaign/qir-xtx-1.0/windows_native/X09/` | factorial result (stock only) |
| `campaign/qir-xtx-1.0/wsl2/X00/` | WSL2 absence proof |
| `campaign/qir-xtx-1.0/cross_platform/` | blocked cross-platform statement |
| `docs/qir-xtx-1.0/research/` | ROCm 10.2 official-source registry, model source audit |

No private weights, customer images, tokens or keys are stored here.
