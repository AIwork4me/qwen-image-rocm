#!/usr/bin/env python3
"""FAC03 — FA01 build: official ROCm flash-attention CK backend for gfx1100.

Reproduces the repo's own setup.py CK branch (tridao @2.8.4) with:
  GPU_ARCHS=gfx1100, OPT_DIM=128 (official env knobs; our head_dim)
  + CK from source tree at ~/qir/a7_fa2/src/ck_x (composable_kernel develop)
Sources = csrc/flash_attn_ck/* + generate.py-produced build/fmha_*.cpp
(RDNA bf16 default override injected exactly as setup.py does).
Build via torch cpp_extension (isolated build dir; nothing installed).
"""
from __future__ import annotations
import glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

import torch
import torch.utils.cpp_extension  # noqa: F401

HOME = Path.home()
FA = HOME / "qir/a7_fa2/src/fa_tar"          # flash-attention 2.8.4 (tridao)
CK = HOME / "qir/a7_fa2/src/ck_x2"           # composable_kernel develop (full coherent tree)
BUILD = HOME / "qir/a7_fa2/build/fa01"
OUTDIR = FA / "build"                        # generate.py output_dir (repo convention)

FMHA_DIR = CK / "example/ck_tile/01_fmha"
assert (FMHA_DIR / "generate.py").exists(), "CK source missing"

# ---- 1. codegen (exactly the setup.py invocation; cwd=01_fmha so `import codegen` resolves) ----
targets = "gfx1100"
optdim = os.environ.get("OPT_DIM", "128")
t0 = time.time()
for direction in ["fwd", "fwd_appendkv", "fwd_splitkv", "bwd"]:
    subprocess.run([sys.executable, str(FMHA_DIR / "generate.py"),
                    "-d", direction, "--output_dir", str(OUTDIR), "--receipt", "2",
                    "--optdim", optdim, "--targets", targets], check=True, cwd=str(FMHA_DIR))
print("codegen done", round(time.time() - t0, 1), "s")

# ---- 2. RDNA bf16 override detection (setup.py logic) ----
cfg = (CK / "include/ck_tile/core/config.hpp").read_text()
modes = set(re.findall(r"^#define\s+CK_TILE_FLOAT_TO_BFLOAT16_[A-Z0-9_]+\s+(\d+)\s*$", cfg, re.M))
rdna_default = "5" if "5" in modes else "0"
default_mode = os.environ.get("CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT", "3")
print("bf16 modes", sorted(modes), "rdna_default", rdna_default, "default", default_mode)

# ---- 3. rename generated cpp->cu with RDNA override preamble (setup.py semantics) ----
gen = sorted(glob.glob(str(OUTDIR / "fmha_*wd*.cpp")))
assert gen, "no generated fmha sources"
for entry in gen:
    p = Path(entry)
    dst = p.with_suffix(".cu")
    if re.search(r"_gfx1[12][^/]*\.cpp$", p.name):
        dst.write_text("#undef CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT\n"
                       f"#define CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT {rdna_default}\n" + p.read_text())
    else:
        shutil.copy(p, dst)

# ---- 4. build ----
sources = [str(FA / f"csrc/flash_attn_ck/{n}") for n in
           ["flash_api.cpp", "flash_common.cpp", "mha_bwd.cpp", "mha_fwd_kvcache.cpp",
            "mha_fwd.cpp", "mha_varlen_bwd.cpp", "mha_varlen_fwd.cpp"]]
sources = [s[:-4] + ".cu" for s in sources]
sources += sorted(glob.glob(str(OUTDIR / "fmha_*wd*.cu")))
# rename csrc flash_attn_ck cpp->cu in place (setup.py does the same via rename_cpp_to_cu)
for s in [str(FA / f"csrc/flash_attn_ck/{n}") for n in
          ["flash_api", "flash_common", "mha_bwd", "mha_fwd_kvcache", "mha_fwd",
           "mha_varlen_bwd", "mha_varlen_fwd"]]:
    src, dst = s + ".cpp", s + ".cu"
    if not Path(dst).exists():
        shutil.copy(src, dst)

os.environ["PYTORCH_ROCM_ARCH"] = "gfx1100"
BUILD.mkdir(parents=True, exist_ok=True)
cc_flag = ["--offload-arch=gfx1100",
           "--rocm-device-lib-path=" + str(Path(torch.__file__).parent.parent / "_rocm_sdk_core/lib/llvm/amdgcn/bitcode"),
           "-DCK_CMAKE_GPU_TARGET_IDS=0x1100",
           "-O3", "-std=c++20", "-Wno-unknown-warning-option", "-fbracket-depth=1024",
           "-DCK_TILE_FMHA_FWD_FAST_EXP2=1", "-fgpu-flush-denormals-to-zero",
           "-DCK_ENABLE_BF16", "-DCK_ENABLE_BF8", "-DCK_ENABLE_FP16", "-DCK_ENABLE_FP32",
           "-DCK_ENABLE_FP64", "-DCK_ENABLE_FP8", "-DCK_ENABLE_INT8",
           "-DCK_USE_XDL", "-DUSE_PROF_API=1", "-D__HIP_PLATFORM_HCC__=1",
           f"-DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT={default_mode}",
           # hip>6.2 flags from setup.py (hip 7.17 here)
           "-mllvm", "--lsr-drop-solution=1", "-fno-offload-uniform-block",
           "-mllvm", "-enable-post-misched=0",
           "-mllvm", "-amdgpu-early-inline-all=true", "-mllvm", "-amdgpu-function-calls=false"]

t0 = time.time()
ext = torch.utils.cpp_extension.load(
    name="flash_attn_2_cuda",
    sources=sources,
    extra_cuda_cflags=cc_flag,
    extra_cflags=["-O3", "-std=c++20", "-DCK_CMAKE_GPU_TARGET_IDS=0x1100",
                  "-DCK_TILE_FMHA_FWD_FAST_EXP2=1", "-D__HIP_PLATFORM_HCC__=1"],
    extra_include_paths=[str(CK / "include"), str(CK / "library/include"),
                         str(CK / "example/ck_tile/01_fmha"),
                         str(HOME / "qir/a7_fa2/inc_extra")],  # thrust shim (torch complex.h)
    build_directory=str(BUILD), verbose=True)
print(json.dumps({"build_s": round(time.time() - t0, 1), "n_sources": len(sources),
                  "rdna_bf16": rdna_default, "status": "OK"}, indent=1))
