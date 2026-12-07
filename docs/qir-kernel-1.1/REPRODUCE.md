# Reproduce QIR-KERNEL-1.1

## Environment (verified, do not silently upgrade)

- Physical AMD gfx1100 48 GB W7900-class, 96 CU / 48 WGP.
- ROCm 7.2.4 userspace, driver 7.1.3, HIP 7.2.53211.
- PyTorch 2.10.0+rocm7.2.4, ComfyUI 0.43.0 `b5a4321`, comfy-kitchen 0.2.40.
- Weights: Qwen-Image 2.1 turbo INT8 ConvRot / turbo BF16 / VAE; SHA pins in
  `campaign/qir-kernel-1.1/MODEL_IDENTITY_MANIFEST.json`. Weights are not committed.

## Build

```bash
cd kernels/rdna3
/opt/rocm/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1100 -shared -fPIC \
  -o libqirgemm.so qir_gemm.hip
# or
python -m bench.qir_kernel_lab.cli build
```

## Framework

```bash
python -m bench.qir_kernel_lab.cli capability
python -m bench.qir_kernel_lab.cli bench-gemm --shape gate_up --cfg 3
python -m bench.qir_kernel_lab.cli numerical --cfg 3
python -m bench.qir_kernel_lab.cli autotune
python -m bench.qir_kernel_lab.cli recompute
```

`numerical` runs an independent int64 integer reference on sampled rows/cols, a
full-tensor bitwise comparison vs comfy-kitchen, repeated-run stability, and the
four mutation configs (40 wrong scale, 41 missing K step, 42 skipped partial tile,
43 missing barrier), which must be rejected.

## ComfyUI opt-in integration

```bash
integrations/comfyui/qir_gemm11/install.sh /path/to/ComfyUI
QIR_GEMM11=1 QIR_FUSE_QKV=1 python main.py --listen 127.0.0.1 --port 8188 \
  --extra-model-paths-config .../extra_model_paths.yaml
```

Inert without `QIR_GEMM11=1`; the fused-QKV node is separately controlled by
`QIR_FUSE_QKV=1` and also inert by default.

## Contract A/B A/B test (frozen conditioning)

```bash
python -m bench.qir_kernel_lab.cli ab --width 1024 --height 1024 --steps 8 \
  --seeds 42,1337,20261030 --prompt p1-zh-scene \
  --cond-path /opt/work/cond/p1_s42.pt --rounds 3 --order base,cand \
  --labels "base=QIR_GEMM11=0;cand=QIR_GEMM11=1" \
  --out /opt/work/qir11/results/ab --tag repro_1024
```

Resolution matrix and soak:

```bash
python -m bench.qir_kernel_lab.cli matrix --cond-path /opt/work/cond/p1_s42.pt \
  --env QIR_GEMM11=1 --out /opt/work/qir11/results/matrix_repro
python -m bench.qir_kernel_lab.cli soak --out /opt/work/qir11/results/soak_repro \
  --n1024 100 --n2048 20 --tile2048 1024
```

## BF16 TunableOp

```bash
export PYTORCH_TUNABLEOP_ENABLED=1
export PYTORCH_TUNABLEOP_TUNING=0
# results file: bench/results/qir-kernel-1.1/tunableop_results0_full.csv
# copy to the server cwd as tunableop_results0.csv
```

The CSV is bound to gfx1100 / ROCm 7.2.4 / torch 2.10 / CK 0.2.40. Regenerate on a
different stack. Never leave TUNING=1 in production: unseen shapes triggered a
455 s VAE tuning stall in this campaign.

## Scoreboards

`python tools/build_qir11_scoreboards.py && python tools/build_qir11_evidence.py`
recompute CSVs/JSON from raw records. Never hand-edit a scoreboard.

## Caveats

- Contract C (CPU OpenVINO TE → full E2E) is NOT_ESTABLISHED.
- Historical 9.02 s / 8.535 s polling differences are not kernel gains.
- RX 7900 XTX requires physical re-validation; this repo only has a W7900 proxy.
