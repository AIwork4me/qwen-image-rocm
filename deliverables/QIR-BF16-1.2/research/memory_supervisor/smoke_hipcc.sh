#!/usr/bin/env bash
# S00 GPU 健康冒烟 — 项 5/6：Code Object 加载 + ISA 反汇编（gfx1100 + BF16 指令证据）
set -u
V=$HOME/qir/bf16/venv
CORE=$V/lib/python3.12/site-packages/_rocm_sdk_core
DEVLIB="--rocm-path=$CORE --rocm-device-lib-path=$CORE/lib/llvm/amdgcn/bitcode"
D=$HOME/qir/bf16_12/smoke
mkdir -p "$D"
cd "$D"
FAIL=0

cat > smoke_kernel.cu <<'EOF'
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
__global__ void bf16_axpy(const __hip_bfloat16* x, __hip_bfloat16* y,
                          __hip_bfloat16* o, float a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) o[i] = __float2bfloat16(__bfloat162float(x[i]) * a + __bfloat162float(y[i]));
}
extern "C" int run_smoke() {
  int n = 1 << 20; size_t bytes = n * sizeof(__hip_bfloat16);
  __hip_bfloat16 *x, *y, *o;
  hipMalloc(&x, bytes); hipMalloc(&y, bytes); hipMalloc(&o, bytes);
  hipLaunchKernelGGL(bf16_axpy, dim3(n / 256), dim3(256), 0, 0, x, y, o, 1.25f, n);
  hipError_t e = hipDeviceSynchronize();
  hipFree(x); hipFree(y); hipFree(o);
  return (int)e;
}
EOF

echo "=== hipcc build (gfx1100) ==="
$V/bin/hipcc $DEVLIB --offload-arch=gfx1100 -O2 -c smoke_kernel.cu -o smoke_kernel.o 2>&1
build_rc=$?
echo "build rc=$build_rc"
[ $build_rc -ne 0 ] && FAIL=1

echo "=== one-time SDK fix: unversioned libamdhip64.so symlink ==="
[ -e $CORE/lib/libamdhip64.so ] || ln -s $CORE/lib/libamdhip64.so.7 $CORE/lib/libamdhip64.so
ls -la $CORE/lib/libamdhip64.so

echo "=== code object load test ==="
cat > load_test.cpp <<'EOF'
#include <hip/hip_runtime.h>
#include <cstdio>
extern "C" int run_smoke();
int main() {
  int e = run_smoke();
  printf("SMOKE_KERNEL_RUN rc=%d (%s)\n", e, hipGetErrorString((hipError_t)e));
  return e;
}
EOF
$V/bin/hipcc $DEVLIB --offload-arch=gfx1100 -O2 -x hip load_test.cpp -x none smoke_kernel.o -o load_test 2>&1
link_rc=$?
echo "link rc=$link_rc"
[ $link_rc -ne 0 ] && FAIL=1
HSA_ENABLE_DXG_DETECTION=1 ROCPROFILER_REGISTER_ENABLED=0 ./load_test
run_rc=$?
echo "run rc=$run_rc"
[ $run_rc -ne 0 ] && FAIL=1

echo "=== ISA disassembly（设备段：先解包 gfx1100 bundle 再反汇编）==="
OBJDUMP=$CORE/lib/llvm/bin/llvm-objdump
echo "objdump=$OBJDUMP"
rm -f smoke_kernel.o.*gfx1100*
[ -x "$OBJDUMP" ] && $OBJDUMP --offloading smoke_kernel.o >/dev/null 2>&1
DEVOBJ=$(ls smoke_kernel.o.*gfx1100* 2>/dev/null | head -1)
echo "device_object=$DEVOBJ"
if [ -n "$DEVOBJ" ]; then
  $OBJDUMP --disassemble "$DEVOBJ" > smoke_kernel.isa.txt 2>&1
  grep -m2 "gfx1100" smoke_kernel.isa.txt | head -2
  echo "-- bf16 evidence instructions --"
  BF16CNT=$(grep -cE "global_load_u16|global_store.*_b16|v_cvt.*bf16|v_pk_|v_fmac_f32" smoke_kernel.isa.txt || true)
  echo "bf16_related_instructions=$BF16CNT"
  [ "${BF16CNT:-0}" -lt 1 ] 2>/dev/null && FAIL=1
  grep -m6 -E "v_cvt|global_load|global_store" smoke_kernel.isa.txt | head -6
else
  echo "DEVICE_OBJECT_EXTRACT_FAIL"; FAIL=1
fi
echo "SMOKE_HIPCC_DONE FAIL=$FAIL"
exit $FAIL
