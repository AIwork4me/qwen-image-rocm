#!/bin/bash
set -euxo pipefail
export PATH=/opt/rocm/bin:$PATH
mkdir -p /home/rocm/qir/r00
cp /mnt/c/Users/Rocm/Desktop/Meng/work/r00/r00_core.hip /home/rocm/qir/r00/
cd /home/rocm/qir/r00
hipcc -O2 -std=c++17 --offload-arch=gfx1100 r00_core.hip -o r00_core
echo BUILD_OK
