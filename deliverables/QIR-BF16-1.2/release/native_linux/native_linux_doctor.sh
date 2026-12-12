#!/usr/bin/env bash
# PT05/N01 — Native Linux 环境体检（ROCm/GPU/库/Python 栈）
set -u
PASS=0; FAIL=0
ck() {  # ck <名称> <命令> <期望包含>
  local name="$1" cmd="$2" want="$3"
  local out
  out=$(eval "$cmd" 2>&1 | head -3 | tr '\n' ' ')
  if echo "$out" | grep -qi "$want"; then
    echo "PASS  $name: ${out:0:100}"; PASS=$((PASS+1))
  else
    echo "FAIL  $name: got [${out:0:100}] want [$want]"; FAIL=$((FAIL+1))
  fi
}
echo "== QIR-BF16-1.2 Native Linux Doctor =="
ck "OS"         "uname -a" "Linux"
ck "GPU gfx1100" "rocminfo 2>/dev/null | grep -m1 gfx" "gfx1100"
ck "GPU name"   "rocminfo 2>/dev/null | grep -m1 'Marketing Name'" "7900"
ck "ROCm 10.2"  "cat /opt/rocm/.info/version 2>/dev/null || rocminfo --version" "10.2"
ck "KFD"        "ls /dev/kfd" "kfd"
ck "torch"      "python3 -c 'import torch; print(torch.__version__)'" "rocm"
ck "GPU visible" "python3 -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'" "True"
ck "triton"     "python3 -c 'import triton; print(triton.__version__)'" "3.9"
ck "rocblas"    "ls /opt/rocm/lib/librocblas.so*" "rocblas"
echo "== $PASS PASS / $FAIL FAIL =="
exit $([ $FAIL -eq 0 ] && echo 0 || echo 1)
