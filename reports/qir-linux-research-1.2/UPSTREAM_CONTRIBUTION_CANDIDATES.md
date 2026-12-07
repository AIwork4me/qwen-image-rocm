# Upstream Contribution Candidates

## ComfyUI #17906 — single-frame Conv3d→Conv2d in `comfy/ops.py`

Independently validated on a physical W7900 at exact head `427eebc…`:
44.41 %/37.19 % VAE decode reduction at 1024²/2048², raw VAE output bitwise
identical, native `VAEDecode` workflow pixel exact. One comment with evidence
was posted:
https://github.com/Comfy-Org/ComfyUI/pull/17906#issuecomment-7486138416

Finding: the current guard also fires on CPU T=1 calls on a ROCm build and
lacks dtype/QuantizedTensor checks. A conservative guard was provided as a
reference patch; it has no measurable W7900 cost. This is not a duplicate PR.

## ComfyUI #16524 — older strict-guard PR

Provides the strict guard and tests used as the C arm reference. Still open.
No duplicate PR was created. Its guard was re-verified against the current
#17906 head and the final QIR code.

## Research repository PR #12

`QIR-UPSTREAM-VAE-1.0` evidence package, independent of PR #11.

## Not recommended for upstream in this round

The QIR monkey-patch VAE path, custom attention .so, fused QKV node and local
memory profiles are research-only and not proposed as upstream changes.
