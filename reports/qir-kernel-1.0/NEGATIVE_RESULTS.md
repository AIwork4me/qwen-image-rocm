# Negative Results & Rejected Directions

| Hypothesis | Implementation | Test | Result | Root cause | Next decision |
|---|---|---|---|---|---|
| Dual-stream 6→2 QKV | source audit | read pinned 2.1 model | NOT_APPLICABLE: 2.1 is single-stream, no add_* | model changed vs brief | re-scope to 3→1 |
| Fused QKV is a big win | custom node | 3×3 paired benchmark | +1.46% DiT, below 2% gate | only 23% of GEMM FLOPs and 3→1 launch/quant | retain Tier S research, not default |
| 2048² QKV fusion helps | same node at 2048 | 3×3 paired | DiT −0.44%, total +0.13%, mixed | attention/memory dominates at S=16384; fused N less efficient | no 2048 admission |
| Forced CK attention is free speed | `--use-ck-attention` | 3×3 + fixed-cond | +1.02% DiT but Tier R (maxΔ=1.09, cos 0.9967) | block 0 int8 attention quantization changes trajectory | reject |
| INT8 path dequantizes weights | source RCA + profile | safetensors metadata + kernels | false: real INT8 WMMA, no BF16 materialization | historical assumption outdated | close direction |
| Bigger GEMM library win | `torch._int_mm`, comfy-kitchen | microbench | both ~85 TOPS; dequant epilogue makes `_int_mm` slower | already at measured ceiling | need new kernel, not library swap |
| hipBLASLt algorithm win | C++ sweeps | enumerate/bench | INCONCLUSIVE: layout validation fails (3.38) | row/col-major descriptor bug | fix tool, re-run |
| torch.compile/HIP graph | bounded review | profiling | rejected: 98.9%/99.5% GPU busy | no host headroom | no action |
| Prefix KV cat fusion | analysis | profile | 9 ms/step (~1%); needs split-KV kernel | bandwidth-bound copy | combine with other >1% work only |
| QK norm+RoPE epilogue fusion | analysis | profile | 9.4 ms/step (~1%); complex CK change | memory-bound fused kernel | future |
| CK chunked/Sol attention | backend probe | microbench | sol requires q_len=k_len (prefix cache breaks it) | shape contract | not applicable |
| BF16 2048² on 48 GB | manifest | capacity gate | not run: VAE/attention memory risk | 44 GB at INT8 already | mark capacity-gated |
| 24 GB all-resident | memory analysis | measured residency | impossible: ~24.3 GB weights alone | physical capacity | staged/INT8 TE |
| Baseline bitwise reproducible | two servers | same prompt/seed | false: LPIPS up to 0.051 | TE AOTriton reduction nondeterminism | frozen-conditioning protocol / upstream fix |

All failures remain reproducible from the recorded manifests; none was deleted
or relabelled as PASS.
