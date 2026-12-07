# Reproduce QIR-KERNEL-1.0

1. **Hardware/stack:** single gfx1100 48 GB; ROCm 7.2.x; torch ROCm; ComfyUI
   0.43.0 commit `b5a432157de6b8884f81104cd02926adf4d597e4`; comfy-kitchen
   0.2.40. See `campaign/qir-kernel-1.0/ENVIRONMENT_LOCK.json`.
2. **Weights:** `Comfy-Org/Qwen-Image-2.1` @ `aacf31a6…`; verify all files
   against `MODEL_IDENTITY_MANIFEST.json` SHA256.
3. **Install research node:**
   `integrations/comfyui/install_qir_fusion.sh /path/to/ComfyUI`.
4. **Baselines:**
   `python -m bench.linux_w7900 run --experiment REF-TURBO-INT8-8 --date base`
   (and REF-BF16-40 / REF-TURBO-BF16-8 / REF-TURBO-INT8-CK-8).
5. **Candidate:**
   `python -m bench.linux_w7900 run --experiment QIR-S1-FUSED-QKV --date fused`.
6. **Controlled numerical A/B:**
   `python -m bench.qir_kernel.trace_run --cond-path cond/p1_s42.pt ...`
   with and without `--env QIR_FUSE_QKV=1`; compare with
   `bench.qir_kernel.numerics.compare_traces`.
7. **Profiling:** `QIR_PROFILE_DIR=... QIR_PROFILE_CALL=2` on trace_run.
8. **Microbench:** `python -m bench.qir_kernel.microbench --out ... --bandwidth`.
9. **Quality:** `python -m bench.qir_kernel.quality_report --a ... --b ...`.
10. **Soak:** `python -m bench.qir_kernel.soak --runs 30 --out ...`.
11. **Scoreboards:** `python -m bench.qir_kernel.scoreboard --run-id ...`.
12. **Tests:** `pytest tests/qir_kernel -q` (mutation/evaluator controls).
