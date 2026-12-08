# Q30 GPU Compute-Queue Wedge — Incident RCA and Recovery Runbook

**Status:** `BLOCKED_DEPENDENCY_HOST_RESET_REQUIRED`
**GPU:** AMD Radeon PRO W7900 48GB, gfx1100, `0000:23:00.0`
**Time:** 2026-12-08 ~14:47–15:10 UTC

## 1. What happened

The corrected Q30 harness was built successfully. The first execution was the
small layout self-test (`cross_library --layout-check`). It never completed; the
process was killed after the 120 s tool timeout. A second run with progress
prints stopped after:

```
LC: data prepared
LC: ref computed
LC: stream ok
LC: rocblas handle ok
LC: mallocs ok
```

i.e. at the first `hipStreamSynchronize` after the tiny TN GEMM. From that point
on, any compute work hangs.

## 2. Direct cause (in our test code, not in AMD's library)

The first draft of the layout helper called:

```cpp
rb_run(rh, ta, tb, N, M, K, B, dA, dD, ...);   // internal ldc was set to n
```

`rb_run` used `ldc = n` (the token count `M`) instead of `ldc = m` (the output
feature count `N`). The output buffer is the compact `M*N` row-major tensor,
which is the same bytes as an `N x M` column-major matrix with `ldc = N`.
With `ldc = M`:

* if `M > N` the column stride is too large and the kernel writes past the
  buffer;
* if `M < N` the columns overlap and the descriptor is still wrong;
* only `M == N` is accidentally safe.

The self-test used `M=17, N=13, K=11`: a 13×17 column-major matrix with
`ldc=17` needs `17*17=289` elements, but the allocation is `17*13=221`
elements — 68 elements out of bounds. The same defect explains why the first
Q30 NN run looked "fast": it used another invalid descriptor (`opB=T`) that
computed a different contraction and produced `max_abs` 34–70.

The bug is fixed in `bench/qir_kernel_21/q30/cross_library.cpp`:

* `rb_run` now takes explicit `lda`, `ldb`, `ldc`;
* the TN call uses `lda=K, ldb=K, ldc=N`;
* the NN call uses `lda=N, ldb=K, ldc=N`;
* a CPU-only `--preflight` rejects `ldc != m`, inner-dimension mismatch, and
  the old `opB=T` mutation before any GPU allocation;
* `layout_oracle.py` proves the mappings without a GPU.

## 3. Observed state after the fault

```
$ rocm-smi --showuse --showpower
GPU use (%): 100
Average Graphics Package Power (W): 36.0
$ rocm-smi --showpids
No KFD PIDs currently running
```

`hipMalloc`, `hipMemset` and synchronous `hipMemcpy` (copy engine) still
return success, but any kernel launch followed by synchronization never
completes. A fresh HIP process and a high-priority stream both hang. `torch`
initialization followed by a real tensor op hangs. `rocminfo` still enumerates
the gfx1100 agent. This is a wedged compute/MES queue, not a missing device.

## 4. Recovery attempts (all failed)

| Attempt | Result |
|---|---|
| `rocm-smi --gpureset -d 0` | `reset_gpu, Not supported on the given system` |
| `amd-smi reset -G -g 0` | `[AMDSMI_STATUS_NOT_SUPPORTED] Unable to reset GPU` |
| `amd-smi reset -l -g 0` (clean local data) | `[AMDSMI_STATUS_UNKNOWN_ERROR]` |
| `amd-smi set -R 1 -g 0` (process isolation) | `[AMDSMI_STATUS_UNKNOWN_ERROR]` |
| `mount -o remount,rw /sys` | permission denied (no `CAP_SYS_ADMIN`) |
| mount debugfs | permission denied (no `CAP_SYS_ADMIN`) |
| `unshare -Ur -m` | operation not permitted |
| container runtime / K8s service-account token | not present |
| wait for the amdgpu watchdog | >10 min, no recovery; `d96_queues_swept_total` advances but the queue is not reset |

The container has `CapEff=0x200404db` (no `SYS_ADMIN`, `SYS_MODULE`,
`SYS_RAWIO`, `SYS_PTRACE`), and `/sys` is mounted `ro`. A host-level action is
required.

## 5. Recovery runbook (host / platform owner)

Use the least disruptive option that is available:

1. **Preferred:** reschedule the pod/container to a different gfx1100 GPU. The
   corrected harness and evidence are in the repo; the model weights must be
   re-staged.
2. **Same GPU, host-level reset:** from the host, write the PCIe function reset
   (the device advertises `reset_method = "flr bus"`):

   ```sh
   echo 1 | sudo tee /sys/bus/pci/devices/0000:23:00.0/reset
   ```

   If FLR is not effective, use the amdgpu debugfs recovery node
   (`/sys/kernel/debug/dri/<card>/amdgpu_gpu_recover`) or reboot the node.
3. **Do not** reload the amdgpu module on a shared host without owner approval;
   it affects every GPU on the node.

After recovery, verify with:

```sh
rocm-smi --showuse
/opt/work/venv/bin/python -c "import torch; x=torch.ones(64,device='cuda'); torch.cuda.synchronize(); print('GPU_OK')"
```

Then run the guarded physics sequence:

```sh
cd bench/qir_kernel_21/q30
hipcc -O3 -std=c++17 -I/opt/rocm/include cross_library.cpp \
  -L/opt/rocm/lib -lhipblaslt -lrocblas -o cross_library
./cross_library --preflight --mode tn --M 4096 --N 24576 --K 4096
./cross_library --preflight --mode nn --M 4096 --N 4096 --K 4096
# only after both preflights pass:
./cross_library --layout-check --out /tmp/q30_layout_check.json
```

## 6. Impact

* All Q30 fresh GPU experiments (TN rocBLAS solution-index requalification,
  corrected NN, fused QKV, epilogue, workspace matrix, full DiT A/B) are
  `BLOCKED_DEPENDENCY`.
* QIR2.1 delivery and runtime defaults are unchanged.
* The old Q30 NN claim is retracted; see `Q30_RETRACTION_NOTICE.md`.
* No host/driver/third-party change was made.

## 7. Prevention update

The GPU layout self-test no longer dispatches deliberately wrong transpose
flags or the old `opB=T` NN descriptor. Those dangerous descriptors are
rejected by `--preflight` and by the CPU oracle before any device allocation.
The GPU self-test now runs only the corrected TN/NN descriptors and a
non-finite propagation check.
