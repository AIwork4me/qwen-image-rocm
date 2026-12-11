#!/bin/bash
source "$(dirname "$0")/_common.sh"
say "host"
uname -a; free -g; df -h / | tail -1
say "wsl / devices"
ls -la /dev/dxg 2>&1; ls -la /dev/kfd 2>&1
say "rocm"
grep -h . /opt/rocm/.info/version 2>/dev/null; dpkg -l | grep -E "hsa-rocr|hip|librocdxg|rocblas" | awk '{print $2, $3}'
say "gpu"
HSA_ENABLE_DXG_DETECTION=1 /opt/rocm/bin/hipcc --version | head -2
HSA_ENABLE_DXG_DETECTION=1 "$QIR_WORK/w01/free_vram" 2>/dev/null || echo "build tests/hsa_probe first (01_probe_runtime_capabilities.sh)"
say "model"
ls -la "$QIR_MODEL" || die "model not found at $QIR_MODEL"
sha256sum "$QIR_MODEL" | awk '{print "sha256", $1}'
say "source"
cd "$QIR_SRC" && git log --oneline -1 2>/dev/null || echo "(no git metadata: tarball)"
say "build"
ls -la "$QIR_BUILD/bin/radiance" 2>/dev/null || echo "not built (run 02_build_radiance_wsl2.sh)"
ls -la "$RADIANCE_HOME/kernels" 2>/dev/null | head