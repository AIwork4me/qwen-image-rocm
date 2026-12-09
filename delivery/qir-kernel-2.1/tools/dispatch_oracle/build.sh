#!/bin/sh
# Reproducible build of the LD_PRELOAD actual-dispatch oracle.
# Requires gcc and the Linux dynamic loader; it does not link ROCm libraries.
set -eu
cd "$(dirname "$0")"
cc -shared -fPIC -O2 -Wall -Wextra -o libqir_dispatch_oracle.so qir_dispatch_oracle.c -ldl
sha256sum libqir_dispatch_oracle.so
