# F0 Integration Contract (not physically verified)

Status: `F0_PRODUCT_BASELINE_PENDING`.

Required from the product owner: F0 commit, `qwen_f0.py` and private deps,
BF16 24/40-step workflow, T2I workflow, three-reference editing workflow,
original performance baseline, RX 7900 XTX Linux host, product acceptance
criteria.

Minimum integration: install the package with the product ComfyUI Python,
launch a dedicated worker, then enable `QIR21_EXACT_GEMM=on` and/or
`QIR21_VAE_CONV2D=on`. Do not share the TunableOp process with other models.
Run F0 A/B/C/D with paired seeds, 24/24 and 40/40 trajectories, VAE float/RGBA,
pixel/OCR, then the real editing workflow. No private patch is fabricated here.
