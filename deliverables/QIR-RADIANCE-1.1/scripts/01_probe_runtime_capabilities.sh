#!/bin/bash
source "$(dirname "$0")/_common.sh"
T=$QIR_WORK/w01
mkdir -p "$T"
cp "$QIR_DELIV/tests/hsa_probe"*.cpp "$QIR_DELIV/tests/free_vram.hip" "$T"/ 2>/dev/null
cd "$T"
cat > vadd.hip <<'EOF'
#include <hip/hip_runtime.h>
extern "C" __global__ void vadd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
extern "C" __global__ void smark(unsigned* out, unsigned v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) out[0] = v;
}
EOF
/opt/rocm/bin/amdclang++ -x hip --offload-arch=gfx1100 --cuda-device-only -c vadd.hip -o vadd_bundle.o
python3 - <<'PY'
import struct
d = open('vadd_bundle.o','rb').read()
i = d.find(b'\x7fELF', 4096)
assert i > 0 and struct.unpack_from('<H', d, i+18)[0] == 224, 'no amdgpu code object'
shoff = struct.unpack_from('<Q', d, i+40)[0]; shentsize = struct.unpack_from('<H', d, i+58)[0]
shnum = struct.unpack_from('<H', d, i+60)[0]
end = shoff + shentsize*shnum
for k in range(shnum):
    o = shoff + k*shentsize
    so = struct.unpack_from('<Q', d, i+o+24)[0]; ss = struct.unpack_from('<Q', d, i+o+32)[0]
    if so: end = max(end, so+ss)
open('vadd.co','wb').write(d[i:i+end])
print('code object', end, 'bytes')
PY
g++ -O2 -I/opt/rocm/include hsa_probe6.cpp -o hsa_probe6 -L/opt/rocm/lib -lhsa-runtime64 -Wl,-rpath,/opt/rocm/lib
g++ -O2 -I/opt/rocm/include hsa_probe3.cpp -o hsa_probe3 -L/opt/rocm/lib -lhsa-runtime64 -Wl,-rpath,/opt/rocm/lib
/opt/rocm/bin/hipcc -O2 free_vram.hip -o free_vram
say "AQL dispatch matrix"
HSA_ENABLE_DXG_DETECTION=1 ./hsa_probe6 ./vadd.co | tee "$QIR_DELIV/evidence/W01/hsa_aql_dispatch_matrix.txt"
say "barrier packets / queues"
HSA_ENABLE_DXG_DETECTION=1 ./hsa_probe3 | tee "$QIR_DELIV/evidence/W01/hsa_barrier_packets.txt"
say "free vram"
HSA_ENABLE_DXG_DETECTION=1 ./free_vram | tee "$QIR_DELIV/evidence/W01/vram_free.txt"
grep -q "correct=1024" "$QIR_DELIV/evidence/W01/hsa_aql_dispatch_matrix.txt" || die "AQL dispatch did not produce correct results"
echo "G01 PASS"
