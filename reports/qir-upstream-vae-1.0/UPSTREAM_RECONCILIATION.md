# U00 — Latest Upstream Reconciliation

Captured 2026-12-07 (UTC) from the GitHub API, then reconstructed locally and
blob-verified. This document freezes exactly what was tested.

## 1. Frozen upstream identities

| Item | Value |
|---|---|
| ComfyUI repository | https://github.com/Comfy-Org/ComfyUI |
| ComfyUI master | `237920dcce5b5c100e91789f9058c486ceeb60cc` (2026-12-06T13:09:13Z) |
| PR #17906 title | **Speed up MiniMax and Wan VAE convs on ROCm** |
| PR #17906 head | `427eebc836cebac17903dd5d35642e1b87de88b5` (2026-12-07T08:28:42Z) |
| PR #17906 base | `237920dcce5b5c100e91789f9058c486ceeb60cc` |
| PR #17906 state | OPEN, not draft, mergeable_state `clean`, 3 files, +12/−12 |
| PR #17906 CI at tested head | 17/17 check-runs completed with `success` |
| PR #16524 head | `c494a7c17bae8b19b9a651638a89e8ac89335271` (open, +125/−2) |
| Comfy Kitchen #378 | **MERGED** 2026-12-01T21:12:20Z, merge commit `fb39ade8c98f20a1ba2369401faf631116df65b9` |
| Kitchen v0.2.42 tag | `6022b48b7`, predates #378; does **not** contain the pointwise linear dispatch |
| Installed Kitchen | 0.2.40; #17906 pins `comfy-kitchen==0.2.42` |

The PR-head source tree was reconstructed locally and every one of its 1,380
blob SHA-1s was verified byte-for-byte against the GitHub tree. All benchmarks
therefore ran on the exact head content, not on a stale checkout.

## 2. What #17906 currently contains

`comfy/ops.py` now has a single-frame branch in
`disable_weight_init.Conv3d._conv_forward`:

```python
if autopad == "causal_zero":
    weight = weight[:, :, -input.shape[2]:, :, :]
    if input.shape[2] == 1 and torch.version.hip and self.padding_mode == "zeros" and self.padding[0] == 0:
        return torch.nn.functional.conv2d(
            input.squeeze(2), weight.squeeze(2), bias,
            self.stride[1:], self.padding[1:], self.dilation[1:], self.groups).unsqueeze(2)
```

The same PR also changes MiniMax VAE NDHWC selection and centralizes HIP fp16
linear eligibility (`_fp16_linear_wanted`). The latter is unrelated to the
conv specialization and was kept identical in arms A, B and C.

`#16524` contains a stricter guard (device, ndim, dtype, `QuantizedTensor`,
`args/kwargs`) plus four `tests/test_conv3d_singleton.py` tests. The guard in
this report (arm C) is the #16524 guard, re-verified against the current head.

## 3. Semantic contract of the real call path

`comfy/ldm/wan/vae.py::CausalConv3d.forward` is the only caller that supplies
`autopad="causal_zero"` in the Qwen-Image 2.1 WanVAE path:

```python
if cache_x is None and x.shape[2] == 1:
    return super().forward(x, autopad="causal_zero")
```

* `CausalConv3d.__init__` rewrites `self.padding` to `(0, p_h, p_w)` and stores
  the real causal padding in `_padding`.
* The weight temporal slice happens **inside** `_conv_forward`, before any
  fast-path decision. For a T=1 input the sliced weight has temporal extent 1.
* A real temporal cache (`cache_x` non-None, or a non-None `cache_list[idx]`)
  takes the concatenation branch. It never reaches `causal_zero`, so the
  specialization cannot bypass cache semantics.
* T>1 takes the padded Conv3D branch for the same reason.

## 4. Implementation differences that matter

| Guard property | #17906 (B) | Conservative C |
|---|---|---|
| T==1 | yes | yes |
| HIP build | yes | yes (`torch.version.hip is not None`) |
| input on GPU | **no** | yes (`input.device.type == "cuda"`) |
| padding_mode zeros / temporal pad 0 | yes | yes |
| 5-D input and 5-D weight | **no** | yes |
| `weight.shape[2] == 1` after slicing | **no** | yes |
| `input.dtype == weight.dtype` | **no** | yes |
| BF16 only | **no** | yes |
| `QuantizedTensor` excluded | **no** | yes |
| `args`/`kwargs` empty | **no** | yes |

Consequence verified in U02: on a ROCm PyTorch build `torch.version.hip` is a
non-None string even for CPU tensors. B therefore takes the Conv2D branch for
CPU T=1 calls. C falls back to the original Conv3D path. B also takes the branch
for FP16 and FP32 HIP inputs; C restricts the verified production scope to BF16.
No numerical failure was observed for those B cases inside the tested Wan BF16
model, but they are outside this mission's validated scope.

## 5. GPU identity (physical, not inferred from gfx)

| Field | Value |
|---|---|
| OS marketing string | `AMD Radeon Graphics` (generic) |
| Board / IFWI | `D70709 Navi31 XTW-C A0 GDDR6 48GB 2Slot`, PART `113-D7070910-100` |
| Card identity | AMD Radeon PRO W7900 Dual Slot 48 GB (matching board/part) |
| PCI ID | `1002:744B`, subsystem `1002:0E0C` |
| BDF used | `0000:23:00.0` |
| gfx | `gfx1100` |
| CUs (amd-smi) | 96 |
| VRAM | 51,522,830,336 bytes (47.98 GiB) |
| UUID | `GPU-20ce0bf9cd50a8c2` |
| Kernel driver | amdgpu 7.1.3.31500000 |
| ROCm userspace | 7.2.4 |
| PyTorch | 2.10.0+rocm7.2.4.git3d3aa833, HIP 7.2.53211 |

The GPU model is reported from the board/IFWI identity, not from the `gfx1100`
architecture code alone.

## 6. Frozen inputs

| Artifact | SHA-256 |
|---|---|
| `qwen_image_2.1_vae_bf16.safetensors` (675,509,688 B) | `bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9` |
| `qsafe11_s42_1024.pt` (1,64,64,64 fp32) | `e24ec07ff7e89f78196ab028b40fd06834805b3201d3252b4c4c2ef5ce9992d1` |
| `qsafe11_s42_2048.pt` (1,64,128,128 fp32) | `8e087bf91efa91bb4695d8160d4a6bb96d8a511d53e49042e7a92ef5c1bad492` |

## 7. Historical research vs current upstream

The QIR-1.2 monkey patch intercepted `CausalConv3d.forward` and required
`self.weight.shape[2] == 1`; it bypassed ComfyUI's cast/offload context. It is
not used here. The production candidate is the `_conv_forward` specialization
that runs after `CastBiasWeightContext` has produced the effective weight/bias.
The historical 39.85 % / 35.32 % numbers are reference only; this mission's
numbers were re-measured from raw timings (U03).
