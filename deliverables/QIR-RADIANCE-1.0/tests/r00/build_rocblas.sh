#!/bin/bash
set -euxo pipefail
export PATH=/opt/rocm/bin:$PATH
cd /home/rocm/qir/r00
cp /mnt/c/Users/Rocm/Desktop/Meng/work/r00/r00_rocblas.hip .
hipcc -O2 -std=c++17 --offload-arch=gfx1100 r00_rocblas.hip -o r00_rocblas -lrocblas -lhipblaslt
echo BUILD_OK
