# Human Quality Review Package (QIR-1.2)

Status: **REVIEW_NOT_PERFORMED — PENDING_HUMAN_REVIEW.**
No human reviewer was available in this mission window. Nothing below is a
result; it is the exact package a reviewer should use.

## Why a review is required

The admitted untiled/conv2d profiles are pixel-byte identical to the reference,
so they need no perceptual review. Review is required only for the **tiled VAE**
and **fp16 VAE** research candidates, which are *not* admitted.

## Blind A/B/C package (per sample)

For each of 3 prompts (p1 Chinese scene, p2 English scene, p3 Chinese
typography), 2 seeds, at 2048²:

| slot | content |
|---|---|
| A | untiled reference (3D bf16, stock) |
| B | random permutation of {T=1 conv2d candidate, tiled 1536} |
| C | the remaining candidate |

Files: `artifacts/h06/pareto/untiled2048_r0.png`,
`artifacts/h06/conv2d_fast/conv2d_fast_r1.png`,
`artifacts/h06/pareto/t1536_r0.png` (and the frozen reruns described in
REPRODUCE.md). Randomise the A/B slot order before sending.

## Crops per sample

* full 2048×2048 PNG;
* typography crop (p3): centre 1024×512 region containing the title, 1:1;
* seam crop: 512×512 around the pre-declared tile boundary (x = 1472 for
  tile1536);
* high-frequency detail crop: 512×512 on the most textured region.

## Rubric (per pair, 3 levels)

1. **无感 / imperceptible** — no difference seen at 100% and 200% zoom.
2. **略降 / slight** — detectable only when flipping A/B, no semantic/layout
   change, text still legible.
3. **不可接受 / unacceptable** — visible seam, colour/brightness shift, text or
   fine detail loss.

Also record: seam visibility (yes/no), text legibility (same/worse/broken),
colour cast (none/visible).

## Current objective evidence for the reviewer

* conv2d candidate vs untiled: MAE 0, SSIM 1.0, LPIPS 0 — should be
  indistinguishable (the review is a sanity check, not a quality claim).
* tiled 1536: PSNR 47.41, SSIM 0.99786, LPIPS 0.00092, seam max 0.118.
* tiled 1024: PSNR 46.33, SSIM 0.99698, seam 0.114.
* tiled 512: PSNR 40.81, SSIM 0.99276, seam 0.224.
* fp16: PSNR 53.79, SSIM 0.99846, LPIPS 0.00027.

Any review outcome must be stored as a new file; it must not overwrite this
status line.
