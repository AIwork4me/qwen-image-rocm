# Linux RX 7900 XTX 24 GB — Migration Guide

**Scope:** native Linux + ROCm + PyTorch ROCm + ComfyUI. Windows/WSL/DirectML
are out of scope. No RX 7900 XTX was physically present in this campaign; every
step below that has not been executed on the target is marked
**REQUIRES_PHYSICAL_VALIDATION**.

## 1. Hardware/software contract

Both W7900 and RX 7900 XTX are `gfx1100`, but they differ in board power,
clocks, cooling, CU residency at boost, physical VRAM (48 vs 24 GB) and
therefore sustained GEMM/attention ceilings. Do not copy W7900 algorithm or
memory conclusions blindly.

Requirements:
- RX 7900 XTX 24 GB, Linux kernel with amdgpu, ROCm 7.x userspace.
- PyTorch ROCm build with working `torch.cuda` on gfx1100 (validated here:
  torch 2.10.0+rocm7.2.4 / HIP 7.2.53211; historical lab used 2.9.1+rocm7.2.1).
- ComfyUI 0.43.0 pinned `b5a432157de6b8884f81104cd02926adf4d597e4`
  (tree `283f983d…`), comfy-kitchen 0.2.40.
- ~35 GB free disk for weights + build artifacts (weights are not committed).

## 2. Verify the GPU before anything else

```bash
rocminfo | grep -E 'Name: +gfx|Compute Unit'
rocm-smi --showproductname --showuniqueid --showmeminfo vram
python -c "import torch; p=torch.cuda.get_device_properties(0); print(p.gcnArchName, p.total_memory/2**30)"
```
Expected: `gfx1100`, ~24 GiB. Fail closed if not.

## 3. Install the stack (isolated venv)

```bash
python3 -m venv --system-site-packages /opt/qir-venv
echo /opt/venv/lib/python3.12/site-packages > /opt/qir-venv/lib/python3.12/site-packages/_rocm_base_env.pth
# clone ComfyUI at the pin
git clone https://github.com/Comfy-Org/ComfyUI && git -C ComfyUI checkout b5a4321...
/opt/qir-venv/bin/pip install -r ComfyUI/requirements.txt    # minus comfyui-workflow-templates media assets if the mirror lacks them
/opt/qir-venv/bin/pip install comfy-kitchen==0.2.40
```
If a non-gfx1100 wheel is installed, comfy-kitchen's HIP backend will not
register; `python -c "import comfy_kitchen; print(comfy_kitchen.list_backends())"`
must show `hip available`.

## 4. Weights (never committed)

Source `Comfy-Org/Qwen-Image-2.1` revision `aacf31a6d48e707f352ecba714cee0680da3479b`.
Fast profile: turbo INT8 DiT (7.26 GB), BF16 TE (17.53 GB) or INT8 TE (9.35 GB),
VAE (0.68 GB). Verify every file against `MODEL_IDENTITY_MANIFEST.json` SHA256.
ModelScope was ~10–50× faster than hf-mirror in this environment and served the
exact bytes (etag = SHA256); use ranged parallel downloads with SHA verification.

## 5. Start ComfyUI (fail-closed)

```bash
QIR_FUSE_QKV=1 /opt/qir-venv/bin/python main.py --listen 127.0.0.1 --port 8188 \
  --extra-model-paths-config /path/extra_model_paths.yaml
```
ComfyUI must report `Using Comfy Kitchen attention` for the INT8 checkpoint
(blocks 1–31 have embedded attention configs) and an AMD device in
`/system_stats`. Do not benchmark if the device is missing or a server was
already bound on the port.

## 6. 1024² smoke

Run the repository harness:
```bash
python -m bench.linux_w7900 run --experiment QIR-S1-FUSED-QKV --smoke --date xtx-smoke
python -m bench.qir_kernel.trace_run --cond-path cond/p1_s42.pt ...   # controlled A/B
```
Expect (W7900 reference): DiT ~7.29 s, total ~8.45 s with BF16 TE resident.
On 24 GB, use **staged TE** (encode then free) or INT8 TE; measure the peak
with rocm-smi, not just torch.

## 7. Numerical qualification on the target

- Fixed conditioning, same seed: fused QKV must be bitwise identical at all
  steps and pixel-identical. On a different hipBLASLt/comfy-kitchen build,
  this must be re-established; if not bitwise, the candidate falls to Tier N
  and requires the Tier-N error/image gates.
- Force `QIR_FUSE_QKV=0` for the reference.
- `--use-ck-attention` is Tier R (rejected); do not include it in a safe profile.

## 8. 1024² benchmark

```bash
python -m bench.linux_w7900 run --experiment REF-TURBO-INT8-8 --date xtx-base
python -m bench.linux_w7900 run --experiment QIR-S1-FUSED-QKV --date xtx-fused
```
Report DiT median, total median, P95, VAE, VRAM (torch and device), attention
backend evidence, and paired bootstrap CI. Do not compare a 24 GB run against a
48 GB historical number without labelling the hardware.

## 9. 2048² attempt (high risk on 24 GB)

Measured W7900 48 GB: 45.7 s warm, 44.2 GB device peak, O(S²) attention at
S=16384. On 24 GB this is expected to OOM unless: INT8 TE + staged TE, CK
chunked attention or reduced attention workspace, VAE tiling, and explicit
workspace caps. Record the actual OOM; do not silently reduce resolution.
**REQUIRES_PHYSICAL_VALIDATION.**

## 10. 24 GB profiles

| Profile | Weights | Measured W7900 proxy | Feasibility |
|---|---|---|---|
| XTX-Fast-24G (BF16 TE + `--lowvram`/staged) | DiT 7 + VAE 0.6, TE offloaded | device peak **9.4–10.1 GB**, warm cached 8.41 s, fresh prompt +14–25 s | capacity feasible; fresh-prompt latency cost |
| XTX-Fast-INT8TE-24G | 7 + 9.35 + 0.68 = 17.3 GB | device peak **18.5–20.8 GB**, warm 8.42–8.74 s | only all-resident option; typography human gate mandatory |
| XTX-HighRes-24G | INT8 TE + reductions | device peak **35.7–35.9 GB** at 2048² | **NOT_ESTABLISHED**; still needs ~12–14 GB scratch reduction |
| XTX-Quality-24G | BF16 40-step 14.2 + 17.5 + 0.68 > 24 | not run | **BLOCKED** without staging/offload |

## 11. OOM recovery and stability

- Catch request failure, call `/free`, unload models, retry once with a new
  request ID; keep both records.
- Soak 100×1024 and 20×2048 on the target; record VRAM slope, host RAM,
  crashes, NaNs, invalid PNGs, timeouts.
- A logical allocator cap or `--lowvram` on the 48 GB card is **not** a
  physical 24 GB qualification.

## 12. Rollback

Unset `QIR_FUSE_QKV` and restart. The node is inert; no ComfyUI source or model
file is modified. The original three-GEMM path is the fallback.

## 13. Target validation checklist

- [ ] gfx1100 + 24 GiB physical detected
- [ ] comfy-kitchen HIP backend available
- [ ] weights SHA256 verified
- [ ] 1024² baseline + fused, 3×3, two processes
- [ ] fixed-conditioning bitwise / Tier-N qualification
- [ ] 1024² peak device VRAM ≤ 22 GB with headroom
- [ ] OCR + human verdict (PENDING on W7900)
- [ ] 2048² either passes with measured peak or records OOM
- [ ] 100×1024 / 20×2048 soak with no leak
- [ ] exact-head CI and PR review
