# QIR-KERNEL-1.2 Reproduce — verified one-command entries

All commands below were executed in this mission on gfx1100 with the pinned
stack. Paths assume:
`REPO=/opt/work/qir12/repo`, `LAB=/opt/work/qir12`, venv `$REPO/.venv-linux-lab`
(symlink to the validated ROCm torch venv). `P1=$LAB/cond/p1-zh-scene.pt`.

## Baseline (Contract A/B)

```bash
cd $REPO
.venv-linux-lab/bin/python bench/qir_kernel_lab/run_ab.py \
  --width 2048 --height 2048 --steps 8 --seed 42 --seeds 42,1337,20261030 \
  --prompt p1-zh-scene --cond-path $P1 --rounds 3 --order base,safe \
  --labels "base=;safe=QIR_GEMM11=1,QIR_FUSE_QKV=1" \
  --out $LAB/artifacts/repro --port 8194 --tag i8_2048
```

## Attention dump + trace (H01/H02)

```bash
.venv-linux-lab/bin/python bench/qir_kernel_lab/run12.py --mode gen \
  --width 2048 --height 2048 --rounds 1 --seed 42 --cond-path $P1 --skip-vae \
  --env QIR_GEMM11=1 --env QIR_FUSE_QKV=1 \
  --env QIR12_ATTN_DIR=$LAB/traces/attn_2048_repro \
  --env QIR12_ATTN_DUMP_STEP=1 --env QIR12_ATTN_DUMP_BLOCK=10 \
  --tag attn2048 --out $LAB/artifacts/repro --port 8196
.venv-linux-lab/bin/python bench/qir_kernel_lab/h01_analyze.py \
  --out $LAB/artifacts/repro/h01 --step-ms "2048:5008" \
  2048=$LAB/traces/attn_2048_repro
```

## Attention standalone bench / autotune one candidate

```bash
.venv-linux-lab/bin/python bench/qir_kernel_lab/attn12_bench.py \
  --dump $LAB/traces/attn_2048_repro/attn_dump_s1_b10.pt \
  --out $LAB/artifacts/repro/bench_ck64.json --label ck64 \
  --baseline-out $LAB/artifacts/repro/out_stock.pt \
  --attn-lib $LAB/libs/libqir_attn_ck64.so --ref-heads 2
```

Building the patched kernel (comfy-kitchen source tree with
`patches/qir-kernel-1.2/attention_ctaq64.patch` applied):

```bash
cd <comfy-kitchen-source>
PATH=/opt/work/qir12/toolsvenv/bin:$PATH PYTHONPATH=/opt/work/qir12/pydeps \
COMFY_KITCHEN_BUILD_HIP=1 /opt/work/venv/bin/python setup.py build_ext \
  --hip --no-cuda --hip-archs=gfx1100 --inplace -j 64
cp comfy_kitchen/backends/hip/_C.abi3.so $LAB/libs/libqir_attn_ck64.so
```

## VAE-only matrix (Contract V)

```bash
.venv-linux-lab/bin/python bench/qir_kernel_lab/vae12_matrix.py \
  --out $LAB/artifacts/repro --latent-2048 $REPO/campaign/qir-kernel-1.2/frozen/qsafe11_s42_2048.pt \
  --configs "untiled:exclusive:0:0:0:t2048,t1536:exclusive:1:1536:64:t2048,t512:exclusive:1:512:64:t2048" \
  --rounds 1 --port 8212 --tag pareto --env QIR12_VAE_STAGE_EMPTY=1
.venv-linux-lab/bin/python bench/qir_kernel_lab/vae_quality.py \
  --ref $LAB/artifacts/repro/pareto/untiled_r0.png \
  --candidates "t1536=$LAB/artifacts/repro/pareto/t1536_r0.png" \
  --tiles "t1536=1536" --out $LAB/artifacts/repro/quality.json
```

## Memory-profile pipeline (22 GiB / 16 GiB)

```bash
# 22 GiB: fused QKV + ck64 + T=1 conv2d + exclusive + stage release
.venv-linux-lab/bin/python bench/qir_kernel_lab/run12.py --mode gen \
  --width 2048 --height 2048 --rounds 2 --seed 42 --cond-path $P1 \
  --vae-mode lab --residency exclusive \
  --env QIR_GEMM11=1 --env QIR_FUSE_QKV=1 --env QIR12_VAE_STAGE_EMPTY=1 \
  --env QIR12_VAE_CONV2D=1 --env QIR12_ATTN_LIB=$LAB/libs/libqir_attn_ck64.so \
  --tag mem22 --out $LAB/artifacts/repro --port 8203
# 16 GiB: same but QIR_FUSE_QKV=0
```

## Full pipeline matrix / soak / mutations / recompute

```bash
.venv-linux-lab/bin/python bench/qir_kernel_lab/final_matrix12.py --out $LAB/artifacts/repro/matrix \
  --port 8220 --env QIR_GEMM11=1 --env QIR_FUSE_QKV=1 --env QIR12_VAE_STAGE_EMPTY=1 \
  --env QIR12_VAE_CONV2D=1 --env QIR12_ATTN_LIB=$LAB/libs/libqir_attn_ck64.so
.venv-linux-lab/bin/python bench/qir_kernel_lab/soak12.py --out $LAB/artifacts/repro/soak \
  --port 8219 --env QIR_GEMM11=1 --env QIR_FUSE_QKV=1 --env QIR12_VAE_STAGE_EMPTY=1 \
  --env QIR12_VAE_CONV2D=1 --env QIR12_ATTN_LIB=$LAB/libs/libqir_attn_ck64.so
.venv-linux-lab/bin/python bench/qir_kernel_lab/mutations12.py --mode attn \
  --dump $LAB/traces/attn_2048_repro/attn_dump_s1_b10.pt --out $LAB/artifacts/repro/mut_attn.json
.venv-linux-lab/bin/python bench/qir_kernel_lab/recompute12.py
```

## Recovery

`campaign/qir-kernel-1.2/RECOVERY_RUNBOOK.md`.
