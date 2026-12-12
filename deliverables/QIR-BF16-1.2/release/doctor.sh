#!/usr/bin/env bash
# PT04 — 组件级环境体检（Native Linux 用 release/native_linux/native_linux_doctor.sh 全量版）
set -u
PY=${QIR_PY:-python3}
$PY - <<'PYX'
import torch
ok = True
try:
    import triton
    print(f"torch={torch.__version__} triton={triton.__version__}")
except ImportError as e:
    print("FAIL triton:", e); ok = False
if not torch.cuda.is_available():
    print("FAIL cuda/rocm not available"); ok = False
else:
    print("gpu:", torch.cuda.get_device_name(0))
    free = torch.cuda.mem_get_info()[0] / 2**20
    print(f"free_vram={free:.0f} MiB" + ("" if free > 2048 else "  WARN < 2GiB"))
raise SystemExit(0 if ok else 1)
PYX
