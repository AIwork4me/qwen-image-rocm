# Optional source-level VAE patch

This patch matches the safety contract of ComfyUI PR #17906
(`comfy/ops.py: Conv3d._conv_forward`, inside `CastBiasWeightContext`).
It is NOT required by the delivery adapter: `src/vae_dispatch.py` installs the
same conditions at runtime and can be removed without touching ComfyUI source.

Use the source patch only if your product policy requires a static diff:

```bash
cd /path/to/ComfyUI
git apply /path/to/safe_single_frame_conv2d.patch
```

After applying it, the adapter detects the native path and refuses to
double-specialize (`NATIVE_UPSTREAM_PATH_PRESENT`).
