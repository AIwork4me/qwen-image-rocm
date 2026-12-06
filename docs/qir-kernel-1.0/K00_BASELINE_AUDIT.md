# K00 — Baseline, Research Contract & Evidence Freeze

**Mission:** QIR-KERNEL-1.0 · **Date:** 2026-12-06 · **Status:** see `K00_GATE_VERDICT.json`

## 1. Repository audit (remote, re-queried at mission start)

| Ref | SHA | Note |
|---|---|---|
| `main` | `acc318fc593c1be331f81de1a03a9ce15cffd314` | unchanged vs mission design |
| `feat/linux-w7900-optimization-lab` | `538aca6eaaa0a6b3b734ea93948fdf1e58c35203` | PR #8 head, unchanged |
| `refs/pull/8/head` | `538aca6e…` | PR #8 open, `mergeable: true`, base `main` |
| `refs/pull/8/merge` | `65a1748d…` | test merge commit exists |

PR #8 is **not merged**. This mission therefore starts from the audited PR #8
head (`538aca6…`) as a stacked research branch and must not merge PR #8 itself.

Network reality in this container: `git ls-remote`/GitHub REST work through the
egress proxy, but `git clone`/`git push` pack transfers are terminated
mid-stream (GnuTLS recv error). The repository worktree was reconstructed from
the GitHub tree API (1,329 blobs in ComfyUI, 1,138 entries in the Qwen repo)
and byte-selected files from the pinned commit. Remote delivery is performed
through the authenticated GitHub Git Data API (blobs/trees/commits/refs), which
was verified to have `admin/push` permission; every published blob and the
final tree are re-read and SHA-checked (see `GITHUB_DELIVERY_STATE.json`).

## 2. Software identity (measured, not assumed)

| Component | Value | Evidence |
|---|---|---|
| OS / kernel | Ubuntu 24.04 family, Linux 6.8.0-79-generic x86_64 | `HARDWARE_IDENTITY.json` |
| CPU | AMD EPYC 9334 32-Core (128 threads visible) | `rocminfo` |
| Host RAM | 503 GiB; cgroup limit 55 GiB (59,055,800,320 B) | `/sys/fs/cgroup/memory.max` |
| GPU | AMD gfx1100, 96 CU, 48 GB, UUID `GPU-20ce0bf9cd50a8c2`, BDF `0000:23:00.0`, PCIe 4.0 x16 | `rocminfo`, `rocm-smi`, sysfs |
| ROCm driver | 7.1.3.31500000 | `rocm-smi --showdriverversion` |
| HIP runtime | 7.2.53211 | `torch.version.hip` |
| PyTorch | 2.10.0+rocm7.2.4.git3d3aa833 (pre-installed base env) | `torch.__version__` |
| Triton | 3.6.0+rocm7.2.4 | import probe |
| hipBLASLt | 1.2.70204 (`/opt/rocm/lib/libhipblaslt.so.1.2.70204`) | file probe |
| rocBLAS | 5.2.70204 | file probe |
| ComfyUI | 0.43.0, commit `b5a432157de6b8884f81104cd02926adf4d597e4`, git tree `283f983d…` matches GitHub API exactly | `git rev-parse HEAD^{tree}` |
| comfy-kitchen | 0.2.40 (requirements pin; HIP backend registered) | import + `list_backends()` |
| Profilers | rocprofv3 1.1.0, rocprof-compute, rocprof-sys, PyTorch profiler | `which`, `--version` |

**Deviation from the historical lab:** the pre-installed stack is ROCm userspace
7.2.4 / torch 2.10.0, not the historical ROCm 7.2.1 / torch 2.9.1. Per the
mission rules the system was **not** upgraded/downgraded. The lab uses an
isolated venv bridged read-only to the base ROCm torch (`/opt/work/venv` with
`_rocm_base_env.pth`); the base environment is untouched. Historical numbers are
therefore labelled historical and are not mixed into this round's medians.

## 3. Storage and persistence

`/workspace` is a real NFSv4.1 mount (`nfs-ws-18…:/disk0/pvc-…`, `hard`,
`rsize/wsize=1 MiB`), **25 GiB total, 2.8 GiB free** at mission start. The
container overlay (`/`, 190 GiB) is ephemeral. Policy:

- transient weights, ComfyUI checkout, venv, raw GPU traces → overlay;
- model identity (SHA256), run records, scoreboards, reports, patches, images
  selected as evidence, and git bundles → NFS `QIR_PERSIST_ROOT=/workspace/qir-kernel-1.0`;
- every published artifact is content-addressed in `ARTIFACT_MANIFEST.json`;
- model weights are never committed to GitHub (licenses + size).

Atomic publish (`write tmp + fsync + rename`) was verified on NFS. See
`PERSISTENCE_AND_RECOVERY_REPORT.md`.

## 4. ComfyUI / model source facts that change the research plan

The mission brief describes Qwen-Image's **dual-stream** attention
(`to_q/k/v` + `add_q/k/v`, 6 projections/block). The pinned ComfyUI 0.43.0
implementation for **Qwen-Image 2.1** (`comfy/ldm/qwen_image21/model.py`) is
materially different:

- **single-stream** joint sequence (text + references + image tokens), one
  `Attention` module with `to_q`, `to_k`, `to_v` — no `add_*` projections;
- **exact prefix KV cache** for text/reference rows (t=0 modulation, causal
  text segment); from the second denoising step only target image rows are
  recomputed;
- already fused: SwiGLU gate/up into one GEMM (`SwiGLUFeedForward.fused`),
  RMSNorm+RoPE (`ck.rms_rope`), AdaLN (`ck.adaln`), gated residual
  (`torch.addcmul_`), and a shared modulation across all 32 blocks;
- INT8 ConvRot checkpoint: `int8_tensorwise` + `convrot`, per-row weight scale,
  dynamically quantized activations in `comfy_kitchen.int8_linear`
  (HIP backend), i.e. **actual INT8 GEMM**, not BF16 dequant-then-GEMM;
- inference attention default is `attention_pytorch`; `--use-ck-attention`
  selects `comfy_kitchen.int8_attention` (quantized attention), not Sol-Attn.

Consequences recorded before optimization results: (a) the dual-stream QKV
fusion target is re-scoped to the real single-stream 3-GEMM → 1-GEMM fusion;
(b) "dequantization fusion" must be investigated against the actual
dynamic-INT8 path, not assumed from the historical report; (c) the prefix cache
is exact and must be preserved by any fusion.

## 5. Frozen baseline profiles

| ID | Precision | Steps | Attention | Purpose |
|---|---|---|---|---|
| REF-BF16-40 | BF16 | 40 | pytorch SDPA | historical B0 equivalent |
| REF-TURBO-BF16-8 | BF16 turbo | 8 | pytorch SDPA | turbo baseline |
| REF-TURBO-INT8-8 | INT8 ConvRot turbo | 8 | pytorch SDPA | historical BEST/LF2 equivalent |
| REF-TURBO-INT8-CK-8 | INT8 ConvRot turbo | 8 | Comfy Kitchen int8 | attention backend control |

Contract: prompts `bench/prompts.json` (3 × seeds 42/1337/20261030), euler /
simple / cfg 1.0, 1024², same models/TE/VAE, ComfyUI pinned, cold/warmup/warm/
fresh-prompt separated. Quality contract is frozen in `QUALITY_CONTRACT.json`
before any optimization result was inspected.

## 6. Fresh reproduction

Populated by the K00 run records in `bench/results/qir-kernel-1.0/` (this file is
regenerated with the measured medians after the baseline runs). Historical
values are kept in the historical repo and are not overwritten.
