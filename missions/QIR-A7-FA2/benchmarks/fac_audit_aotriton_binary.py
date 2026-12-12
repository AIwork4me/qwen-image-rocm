#!/usr/bin/env python3
"""FAC06 evidence — binary-level audit of torch's AOTriton fatbin arch coverage (v2).

Counts bare gfx target tokens in libaotriton_v2.so and dumps the context of any
gfx1100-family hit to identify which op family (if any) ships RDNA3 code objects.
Also scans for embedded AMDGPU ELF magics as a cross-check of code-object count.
CPU-only.
"""
import json
import re
from collections import Counter
from pathlib import Path

import torch

SP = Path(torch.__file__).parent
OUT = {"torch": torch.__version__, "hip": torch.version.hip}

tok = re.compile(rb"gfx1[0-9]{3}[a-z0-9]*")
elf = re.compile(rb"\x7fELF")
for lib in ("libaotriton_v2.so", "libtorch_hip.so"):
    p = SP / "lib" / lib
    data = p.read_bytes()
    c = Counter(m.group().decode() for m in tok.finditer(data))
    ctx1100 = []
    for m in re.finditer(rb"gfx110[0-9]", data):
        s = max(0, m.start() - 120)
        ctx = data[s:m.end() + 120]
        ctx1100.append(re.sub(rb"[^\x20-\x7e]", b".", ctx).decode())
        if len(ctx1100) >= 8:
            break
    OUT[lib] = {
        "size_mib": round(len(data) / 2**20, 1),
        "gfx_token_counts": dict(sorted(c.items(), key=lambda kv: -kv[1])[:15]),
        "elf_magic_count": len(elf.findall(data)),
        "gfx1100_contexts": ctx1100,
    }
print(json.dumps(OUT, indent=1))
