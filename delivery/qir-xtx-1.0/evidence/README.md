# Evidence index

The authoritative raw evidence lives in the campaign directory (repository root):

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
