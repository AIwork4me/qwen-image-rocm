#!/usr/bin/env python3
"""inventory_code_objects.py -- STATIC (CPU-only) inventory of Radiance gfx1100 code objects.

Mission QIR-BF16-1.2-FINAL / F05.1 "Code Object Inventory" + "GPU Symbol Discovery".

What it does (no GPU, no HIP initialisation, nothing is executed on a device):
  * walks a Radiance build's `radiance_home/kernels/` directory,
  * for every `*.hipv4-amdgcn-amd-amdhsa--<arch>` file records path, size, sha256, ELF header
    (class, OS/ABI, ABI version, e_flags ISA string), compiler string from `.comment`,
  * asks clang-offload-bundler whether the file is an offload BUNDLE (it is not: these are plain
    single-arch ELF code objects) and records the answer,
  * lists the GPU kernel symbols with `llvm-objdump -t` and demangles them with `llvm-cxxfilt`,
  * parses the `amdhsa.kernels` metadata note with `llvm-readelf -n` (kernarg layout, VGPR/SGPR,
    LDS, spill, workgroup limits) -- this is the authoritative kernel ABI,
  * maps every device code object to its source translation unit by the `__hip_cuid_<hex>` tag the
    compiler writes into both the host object (`*.hip.o`) and the device code object,
  * classifies every code object into a kernel family by its unit name.

Only the Python standard library and the llvm tools of a ROCm dist are used.

Usage (inside WSL, from a wrapper script):
  python3 inventory_code_objects.py --rocm ~/qir/bf16/rocm102 \
      --build ~/qir/src/radiance-2.9.0/build \
      --out-json CODE_OBJECT_INVENTORY.json --out-md CODE_OBJECT_INVENTORY.md \
      --evidence-dir ./objdump
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, OrderedDict

CUID_RE = re.compile(rb"__hip_cuid_[0-9a-f]{8,32}")

# family <- unit name (first match wins; order matters)
FAMILY_RULES = [
    ("attention",              r"attn"),
    ("bf16 GEMM (dense)",      r"(vocab_bf16|logits_gemm_bf16|gemm_dt16_nt_m16|gemm_bf16_nt_m(16|64)|gemm_bf16_nt_tiled)"),
    ("bf16 GEMM (MoE grouped)",r"moe_gemm_bf16"),
    ("MoE (router/sort/gather/scatter)", r"(moe|router)"),
    ("quantise / dequantise",  r"(quant|dequant|relayout)"),
    ("GEMM (int8 / fp8 / int4 weights)", r"gemm"),
    ("norm / elementwise / rope / kv-store", r"(model_bf16|qk_norm_rope|kv_store|rmsnorm|prefetch|fuse)"),
    ("hyper-connections",      r"_hc_"),
    ("all-reduce collectives", r"_ar_"),
    ("GDN recurrent",          r"gdn"),
    ("convolution",            r"conv"),
    ("MLA project / attention",r"mla"),
    ("lora",                   r"lora"),
    ("sampler",                r"(sample|ngram|topk)"),
    ("generic / other",        r".*"),
]
TARGET_SYMBOL_SUBSTRINGS = (
    "vocab_bf16_wmma_kernel", "gemm_tiled_kernel", "halo_gemm_bf16_nt_tiled_kernel",
    "halo_attn_ps_kernel", "halo_attn_wide_kernel", "logits_gemm_kernel")


GENERIC_RULES = [
    ("libgeneric: GEMM",                          r"gemm"),
    ("libgeneric: attention",                     r"attn"),
    ("libgeneric: quantise / dequantise",         r"(quant|iqr)"),
    ("libgeneric: GDN recurrent",                 r"gdn"),
    ("libgeneric: sampler",                       r"(sample|ngram|topk|l2_clip|pair_argmax)"),
    ("libgeneric: norm / elementwise / rope / kv", r"(norm|rope|kv|gram_accum)"),
    ("libgeneric: conv / vision",                 r"(conv|encoder|vision|upscaler|image|video|filter|audio|vit)"),
    ("libgeneric: other model-specific",          r".*"),
]


def family_of(unit, library):
    if library == "libgeneric":
        rules = GENERIC_RULES
    else:
        rules = FAMILY_RULES
    for name, pat in rules:
        if re.search(pat, unit):
            return name
    return "generic / other"


def run(cmd, timeout=120, inp=None):
    """Run a tool, return (rc, stdout, stderr) as text."""
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
                           input=(inp.encode() if inp is not None else None))
        return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
    except Exception as e:  # tool missing, timeout, ...
        return 127, "", "%s: %s" % (type(e).__name__, e)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_elf_header(text):
    """Key: value pairs of `llvm-readelf -h`."""
    out = OrderedDict()
    for line in text.splitlines():
        m = re.match(r"\s*([A-Za-z][A-Za-z0-9 _/()]*?):\s+(.*?)\s*$", line)
        if m:
            key = m.group(1).strip()
            key = re.sub(r"\s*\(\w+ bytes into file\)", "", key)
            if key not in out:
                out[key] = m.group(2).strip()
    return out


def parse_symbols(text):
    """`llvm-objdump -t`: kernel symbols + their ABS metadata symbols."""
    kernels = OrderedDict()
    cur = None
    for line in text.splitlines():
        if "SYMBOL TABLE:" in line:
            continue
        # llvm-objdump -t (ELF): <value> <7 flag chars> <section> [<size>] <visibility words> <name>
        m = re.match(r"^([0-9a-f]{16}) (.{7}) (\*ABS\*|\S+)\s+(?:([0-9a-f]{16})\s+)?(.*)$", line)
        if not m:
            continue
        value, flags, section, size, rest = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        words = rest.split()
        if not words:
            continue
        name = words[-1]
        if section == "*ABS*" and cur is not None and name.startswith(cur + "."):
            kernels[cur][name[len(cur) + 1:]] = value
            continue
        if "F" in flags and section == ".text":
            cur = name
            kernels[name] = OrderedDict()
            kernels[name]["_text_addr"] = value
            kernels[name]["_text_size"] = str(int(size, 16)) if size else "0"
            kernels[name]["_visibility"] = " ".join(words[:-1])
            continue
        if name.endswith(".kd"):
            k = name[:-3]
            kernels.setdefault(k, OrderedDict())
            kernels[k]["_kd_addr"] = value
            kernels[k]["_kd_size"] = str(int(size, 16)) if size else "0"
            cur = None
            continue
        cur = None
    return kernels


# ---------------------------------------------------------------- the YAML subset llvm-readelf prints
def _scalar(v):
    v = v.strip()
    if len(v) >= 2 and v[0] in "'\"" and v[-1] == v[0]:
        return v[1:-1]
    if v in ("true", "false"):
        return v == "true"
    if v in ("null", "~", ""):
        return None
    if re.match(r"^[-+]?\d+$", v):
        return int(v)
    if re.match(r"^[-+]?0x[0-9a-fA-F]+$", v):
        return int(v, 16)
    try:
        return float(v)
    except ValueError:
        return v


def _ind(line):
    return len(line) - len(line.lstrip(" "))


def _is_key(s):
    return re.match(r"^\.?[A-Za-z_][A-Za-z0-9_.]*:", s) is not None


def _parse_map(lines, i, n, ind, first=None):
    out = OrderedDict()
    while True:
        if first is not None:
            content, first = first, None
        else:
            if i >= n or not lines[i].strip():
                if i < n:
                    i += 1
                    continue
                break
            line = lines[i]
            cur = _ind(line)
            if cur != ind:
                break
            content = line.strip()
            i += 1
        key, _, rest = content.partition(":")
        key, rest = key.strip(), rest.strip()
        if rest:
            out[key] = _scalar(rest)
        else:
            j = i
            while j < n and not lines[j].strip():
                j += 1
            if j < n and _ind(lines[j]) > ind:
                out[key], i = _parse_node(lines, j, n, _ind(lines[j]))
            else:
                out[key] = None
    return out, i


def _parse_seq(lines, i, n, ind):
    out = []
    while i < n and lines[i].strip():
        line = lines[i]
        if _ind(line) != ind or not line.lstrip().startswith("-"):
            break
        content = line.strip()[1:].strip()
        i += 1
        if not content:
            j = i
            while j < n and not lines[j].strip():
                j += 1
            node, i = _parse_node(lines, j, n, _ind(lines[j]))
            out.append(node)
        elif _is_key(content):
            node, i = _parse_map(lines, i, n, ind + 2, first=content)
            out.append(node)
        else:
            out.append(_scalar(content))
    return out, i


def _parse_node(lines, i, n, ind):
    if lines[i].lstrip().startswith("-"):
        return _parse_seq(lines, i, n, ind)
    return _parse_map(lines, i, n, ind)


def parse_metadata(text):
    """Parse the YAML printed by `llvm-readelf -n` (the msgpack amdhsa metadata as YAML)."""
    lines = text.splitlines()
    start = None
    for k, l in enumerate(lines):
        if l.strip() == "---":
            start = k + 1
            break
    if start is None:
        return {"error": "no YAML document in `llvm-readelf -n` output"}
    node, _ = _parse_node(lines, start, len(lines), 0)
    node.setdefault("amdhsa.kernels", [])
    return node


def collect_host_cuids(build_dir):
    """cuid -> host object path, from every *.hip.o under the build tree (read as raw bytes)."""
    out = {}
    for dp, dn, fn in os.walk(build_dir):
        for f in fn:
            if not f.endswith(".hip.o"):
                continue
            p = os.path.join(dp, f)
            try:
                with open(p, "rb") as fh:
                    data = fh.read()
            except OSError:
                continue
            for m in CUID_RE.finditer(data):
                out.setdefault(m.group(0).decode("ascii"), p)
    return out


def unit_from_cuid(path, host_cuids):
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return None, None, None
    m = CUID_RE.search(data)
    if not m:
        return None, None, None
    cuid = m.group(0).decode("ascii")
    host = host_cuids.get(cuid)
    unit = os.path.basename(host)[:-len(".hip.o")] if host else None
    return cuid, host, unit


def demangle(tool, names):
    if not tool or not names or not os.path.isfile(tool):
        return {}
    rc, out, err = run([tool], inp="\n".join(names) + "\n")
    if rc != 0:
        return {}
    res = {}
    lines = [l for l in out.splitlines() if l.strip()]
    for n, d in zip(names, lines):
        res[n] = d.strip()
    return res


def inspect_file(path, rocm, evidence_dir, host_cuids):
    od = os.path.join(rocm, "llvm", "bin", "llvm-objdump")
    re_ = os.path.join(rocm, "llvm", "bin", "llvm-readelf")
    cob = os.path.join(rocm, "llvm", "bin", "clang-offload-bundler")
    cxf = os.path.join(rocm, "llvm", "bin", "llvm-cxxfilt")
    rec = OrderedDict()
    rec["file"] = os.path.basename(path)
    rec["path"] = path
    rec["size_bytes"] = os.path.getsize(path)
    rec["sha256"] = sha256_file(path)
    with open(path, "rb") as fh:
        magic = fh.read(20)
    rec["is_elf"] = magic[:4] == b"\x7fELF"
    rc, out, err = run([re_, "-h", path])
    hdr = parse_elf_header(out)
    rec["elf_header"] = {k: hdr.get(k) for k in ("Class", "Data", "OS/ABI", "ABI Version", "Type",
                                                "Machine", "Flags")} if rc == 0 else {"error": err.strip()}
    rc, out, err = run([re_, "-p", ".comment", path])
    rec["compiler_comment"] = [l.split("]", 1)[1].strip() for l in out.splitlines()
                               if re.match(r"^\[\s*[0-9a-f]+\]", l)]
    # bundle?
    rc, out, err = run([cob, "--list", "--input=%s" % path, "--type=o"])
    targets = [l.strip() for l in out.splitlines() if l.strip()]
    if rec["is_elf"]:
        verdict = "NOT_A_BUNDLE: plain single-arch ELF code object"
    elif targets:
        verdict = "OFFLOAD_BUNDLE (entries above)"
    else:
        verdict = "UNKNOWN"
    rec["offload_bundler_list_type_o"] = {
        "rc": rc, "targets": targets, "stderr": err.strip()[:200], "verdict": verdict}
    # symbols
    rc, out, err = run([od, "-t", path])
    syms = parse_symbols(out)
    # metadata note
    rc2, out2, err2 = run([re_, "-n", path])
    meta = parse_metadata(out2) if rc2 == 0 else {"error": err2.strip()}
    kd = {k.get(".name"): k for k in meta.get("amdhsa.kernels", [])}
    dem = demangle(cxf, list(syms.keys()))
    kernels = []
    for name, extra in syms.items():
        k = OrderedDict()
        k["symbol"] = name
        if name in dem:
            k["demangled"] = dem[name]
        k.update(extra)
        m = kd.get(name)
        if m:
            for key in (".kernarg_segment_size", ".kernarg_segment_align", ".group_segment_fixed_size",
                        ".private_segment_fixed_size", ".vgpr_count", ".sgpr_count",
                        ".vgpr_spill_count", ".sgpr_spill_count", ".wavefront_size",
                        ".max_flat_workgroup_size", ".workgroup_processor_mode",
                        ".uses_dynamic_stack", ".uniform_work_group_size"):
                if key in m:
                    k[key.lstrip(".")] = m[key]
            args = m.get(".args", []) or []
            k["args"] = ["%s:%s:%s%s" % (a.get(".offset"), a.get(".size"), a.get(".value_kind"),
                                         (":" + str(a[".actual_access"])) if ".actual_access" in a else "")
                         for a in args if isinstance(a, dict)]
            hidden = [a for a in args if isinstance(a, dict)
                      and str(a.get(".value_kind", "")).startswith("hidden")]
            k["hidden_arg_count"] = len(hidden)
            expl = [a for a in args if isinstance(a, dict)
                    and not str(a.get(".value_kind", "")).startswith("hidden")]
            k["explicit_kernarg_bytes"] = (max(a[".offset"] + a[".size"] for a in expl)
                                           if expl else None)
        kernels.append(k)
    rec["metadata_note_top"] = {k: v for k, v in meta.items() if k != "amdhsa.kernels"}
    rec["kernels"] = kernels
    rec["kernel_count"] = len(kernels)
    rec["kernels_with_hidden_args"] = sum(1 for k in kernels if k.get("hidden_arg_count"))
    cuid, host_obj, unit = unit_from_cuid(path, host_cuids)
    rec["hip_cuid"] = cuid
    rec["host_object"] = host_obj
    rec["source_unit"] = unit
    rec["family"] = (family_of(unit, os.path.basename(path).split(".so.")[0]) if unit
                     else "UNKNOWN (cuid not found in host objects)")
    # evidence files
    base = os.path.basename(path)
    try:
        with open(os.path.join(evidence_dir, base + ".syms.txt"), "w") as f:
            f.write(out)
        with open(os.path.join(evidence_dir, base + ".meta.txt"), "w") as f:
            f.write(out2)
        rc3, out3, err3 = run([re_, "-h", "-S", path])
        with open(os.path.join(evidence_dir, base + ".elfheader.txt"), "w") as f:
            f.write(out3)
    except OSError:
        pass
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True, help="ROCm dist root containing llvm/bin/")
    ap.add_argument("--build", required=True, help="Radiance build tree (contains radiance_home/kernels)")
    ap.add_argument("--kernels-dir", default=None)
    ap.add_argument("--arch", default="gfx1100")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--evidence-dir", required=True)
    ap.add_argument("--label", default="", help="free-text label of the build tree (goes into the md)")
    a = ap.parse_args()

    kdir = a.kernels_dir or os.path.join(a.build, "radiance_home", "kernels")
    os.makedirs(a.evidence_dir, exist_ok=True)
    host_cuids = collect_host_cuids(a.build)

    def idx(f):
        m = re.search(r"\.so\.(\d+)\.hipv", f)
        return (f.split(".so.")[0], int(m.group(1)) if m else -1)
    files = sorted((f for f in os.listdir(kdir) if f.endswith("hipv4-amdgcn-amd-amdhsa--" + a.arch)), key=idx)

    tool_ver = OrderedDict()
    for t in ("llvm-objdump", "llvm-readelf", "clang-offload-bundler", "llvm-cxxfilt"):
        rc, out, err = run([os.path.join(a.rocm, "llvm", "bin", t), "--version"])
        tool_ver[t] = (out.strip().splitlines()[0] if out.strip() else (err.strip()[:120] or "MISSING"))
    records = [inspect_file(os.path.join(kdir, f), a.rocm, a.evidence_dir, host_cuids) for f in files]

    fam = OrderedDict()
    for r in records:
        library = r["file"].split(".so.")[0]
        e = fam.setdefault(library, OrderedDict())
        e["code_objects"] = e.get("code_objects", 0) + 1
        e["total_bytes"] = e.get("total_bytes", 0) + r["size_bytes"]
        e["kernels"] = e.get("kernels", 0) + r["kernel_count"]
        e["units_mapped_by_cuid"] = e.get("units_mapped_by_cuid", 0) + (1 if r["source_unit"] else 0)
    by_family = OrderedDict()
    for r in records:
        f = by_family.setdefault(r["family"], OrderedDict())
        f.setdefault("code_objects", 0)
        f.setdefault("kernels", 0)
        f["code_objects"] += 1
        f["kernels"] += r["kernel_count"]
        f.setdefault("units", []).append("%s:%s" % (r["file"].split(".so.")[0], r["source_unit"]))
    all_co = sorted(os.listdir(kdir))
    host_stubs = [f for f in all_co if re.search(r"\.host-x86_64", f)]
    other_files = [f for f in all_co if (not f.endswith("hipv4-amdgcn-amd-amdhsa--" + a.arch)
                                         and f not in host_stubs)]

    result = OrderedDict()
    result["generated_by"] = "tools/inventory_code_objects.py (static inspection; CPU-only; no GPU)"
    result["label"] = a.label
    result["kernels_dir"] = kdir
    result["arch"] = a.arch
    result["tools"] = tool_ver
    result["tool_dir"] = os.path.join(a.rocm, "llvm", "bin")
    result["families"] = fam
    result["kernel_families"] = by_family
    result["count_code_objects"] = len(records)
    result["count_kernel_symbols"] = sum(r["kernel_count"] for r in records)
    result["count_kernels_with_hidden_args"] = sum(r["kernels_with_hidden_args"] for r in records)
    result["host_stub_count"] = len(host_stubs)
    result["host_stubs_all_zero_bytes"] = all(os.path.getsize(os.path.join(kdir, f)) == 0 for f in host_stubs)
    result["other_files_in_kernels_dir"] = other_files
    result["code_objects"] = records
    with open(a.out_json, "w") as f:
        json.dump(result, f, indent=1)

    # ---------------- markdown ----------------
    L = []
    w = L.append
    w("# CODE_OBJECT_INVENTORY.md")
    w("")
    w("Generated by `tools/inventory_code_objects.py` -- STATIC inspection only (llvm tools on files;")
    w("no GPU, no HIP initialisation, nothing executed on a device). Machine-readable twin:")
    w("`CODE_OBJECT_INVENTORY.json` (per kernel: symbol, demangled name, kernarg layout")
    w("`offset:size:kind[:access]`, VGPR/SGPR/LDS/spill, workgroup limits); raw tool output under `objdump/`.")
    if a.label:
        w("")
        w("Build tree inventoried: **%s**" % a.label)
    w("")
    w("## 1. Summary")
    w("")
    w("| library | gfx1100 code objects | total bytes | GPU kernel symbols | units mapped by `__hip_cuid_` |")
    w("|---|---:|---:|---:|---:|")
    for k, v in fam.items():
        w("| %s | %d | %d | %d | %d |" % (k, v["code_objects"], v["total_bytes"], v["kernels"],
                                        v["units_mapped_by_cuid"]))
    w("")
    w("* kernels dir: `%s`" % kdir)
    w("* host stub files (`*.host-x86_64-unknown-linux-gnu-`): %d, all zero bytes: %s"
      % (len(host_stubs), result["host_stubs_all_zero_bytes"]))
    w("* other files in that dir: %s" % (", ".join("`%s`" % f for f in other_files) or "none"))
    w("* kernels with hidden (implicit) kernargs in their metadata: %d of %d"
      % (result["count_kernels_with_hidden_args"], result["count_kernel_symbols"]))
    w("* tools: " + "; ".join("%s = `%s`" % (k, v) for k, v in tool_ver.items()))
    w("")
    w("## 2. Kernel counts by family (family = unit name, i.e. the source translation unit)")
    w("")
    w("| family | code objects | kernel symbols |")
    w("|---|---:|---:|")
    for k, v in sorted(by_family.items(), key=lambda kv: (-kv[1]["kernels"], kv[0])):
        w("| %s | %d | %d |" % (k, v["code_objects"], v["kernels"]))
    w("")
    w("## 3. File format (per file, from the ELF header / bundler)")
    w("")
    w("Every `*.hipv4-amdgcn-amd-amdhsa--%s` file is a **plain ELF code object** (ELF magic `7f 45 4c 46`," % a.arch)
    w("`OS/ABI: AMDGPU - HSA`, `ABI Version: 4`, `Machine: EM_AMDGPU`, flags naming the ISA),")
    w("**not** a clang-offload-bundler container, so no `--unbundle` step is needed: the file can be")
    w("handed to `hipModuleLoad` / `hipModuleLoadData` as it is.")
    w("")
    hdrs = Counter((r["elf_header"].get("Class"), r["elf_header"].get("OS/ABI"), r["elf_header"].get("ABI Version"),
                    r["elf_header"].get("Flags")) for r in records)
    for (cls, osi, abi, fl), c in hdrs.items():
        w("* %d files: Class=`%s`, OS/ABI=`%s`, ABI Version=`%s`, Flags=`%s`" % (c, cls, osi, abi, fl))
    bund = Counter(r["offload_bundler_list_type_o"]["verdict"] for r in records)
    for v, c in bund.items():
        w("* bundler verdict (`clang-offload-bundler --list --type=o`): %s -> %d files" % (v, c))
    comps = Counter(c for r in records for c in r["compiler_comment"] if "clang version" in c)
    for v, c in comps.items():
        w("* compiler (`.comment`): `%s` -> %d files" % (v, c))
    tg = Counter(json.dumps(r["metadata_note_top"].get("amdhsa.target")) for r in records)
    for v, c in tg.items():
        w("* metadata `amdhsa.target` = %s -> %d files" % (v, c))
    ver = Counter(json.dumps(r["metadata_note_top"].get("amdhsa.version")) for r in records)
    for v, c in ver.items():
        w("* metadata `amdhsa.version` (msgpack metadata version) = %s -> %d files" % (v, c))
    w("")
    w("## 4. Target kernels (the F05 / F06 objects of interest)")
    w("")
    w("Descriptors straight from the code-object metadata. `kg` = kernarg segment bytes, `exp` = bytes of")
    w("explicit args, `hid` = hidden implicit args in the metadata, `lds` = group segment bytes, `v/s` =")
    w("VGPR/SGPR, `sp` = VGPR spill count, `wg` = max flat workgroup size.")
    w("")
    w("| code object (unit) | symbol | kg | exp | hid | lds | v | s | sp | wg |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    demangled = []
    for r in records:
        for k in r["kernels"]:
            if any(s in k["symbol"] for s in TARGET_SYMBOL_SUBSTRINGS):
                w("| `%s` (%s) | `%s` | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    r["file"].split(".hipv")[0], r["source_unit"], k["symbol"],
                    k.get("kernarg_segment_size"), k.get("explicit_kernarg_bytes"),
                    k.get("hidden_arg_count"), k.get("group_segment_fixed_size"), k.get("vgpr_count"),
                    k.get("sgpr_count"), k.get("vgpr_spill_count"), k.get("max_flat_workgroup_size")))
                if k.get("demangled") and "vocab_bf16_wmma_kernel" in k["symbol"] or \
                        (k.get("demangled") and "halo_attn_ps_kernelILi128ELi1ELi16ELi64ELb0ELb0E" in k["symbol"]) or \
                        (k.get("demangled") and "tiled_kernelILi4ELi2ELb0E" in k["symbol"]):
                    demangled.append("* `%s` = `%s`" % (k["symbol"], k["demangled"].replace("|", "\\|")))
    w("")
    w("Demangled signatures of the kernels the harness launches:")
    w("")
    L.extend(demangled)
    w("")
    w("## 5. Working extraction / inspection commands (ROCm 10.2 dist at `~/qir/bf16/rocm102`)")
    w("")
    w("```sh")
    w("R=~/qir/bf16/rocm102/llvm/bin          # llvm-objdump, llvm-readelf, clang-offload-bundler, llvm-cxxfilt")
    w("K=~/qir/src/radiance-2.9.0/build/radiance_home/kernels")
    w("F=$K/libr3d.so.8.hipv4-amdgcn-amd-amdhsa--gfx1100        # r3d_vocab_bf16_wmma.hip (GEMM)")
    w("A=$K/libr3d.so.58.hipv4-amdgcn-amd-amdhsa--gfx1100       # ../libhalo/halo_attn_gen.hip (attention)")
    w("sha256sum $F $A")
    w("$R/llvm-readelf -h $F              # ELF header: OS/ABI 'AMDGPU - HSA', ABI Version 4, Flags '0x41, gfx1100'")
    w("$R/llvm-readelf -n $F              # amdhsa.kernels metadata note: kernarg layout, VGPR/SGPR/LDS")
    w("$R/llvm-objdump -t $F              # symbol table: kernel entry, .kd descriptor, num_vgpr ABS symbols")
    w("$R/llvm-objdump -d $F              # disassembly (ISA)")
    w("$R/llvm-objdump -s -j .rodata $F   # the 64-byte kernel descriptor (.kd) bytes")
    w("$R/clang-offload-bundler --list --input=$F --type=o   # prints nothing: NOT a bundle (plain ELF)")
    w("# a file that IS a bundle (e.g. a .hip_fatbin section dump) would be split like this:")
    w("$R/clang-offload-bundler --type=o --unbundle --input=fatbin --targets=hipv4-amdgcn-amd-amdhsa--gfx1100 --output=x.co")
    w("# unit <-> code-object mapping: the compiler writes __hip_cuid_<hex> into both")
    w("grep -a -o '__hip_cuid_[0-9a-f]*' $K/libr3d.so.8.hipv4-amdgcn-amd-amdhsa--gfx1100")
    w("grep -a -o '__hip_cuid_[0-9a-f]*' ~/qir/src/radiance-2.9.0/build/libr3d/CMakeFiles/libr3d.dir/r3d_vocab_bf16_wmma.hip.o")
    w("```")
    w("")
    w("## 6. Per code object")
    w("")
    w("| file | family | size B | sha256 (first 16) | source unit (via `__hip_cuid_`) | kernels |")
    w("|---|---|---:|---|---|---:|")
    for r in records:
        w("| `%s` | %s | %d | `%s` | %s | %d |" % (
            r["file"], r["family"], r["size_bytes"], r["sha256"][:16],
            ("`%s`" % r["source_unit"]) if r["source_unit"] else "UNKNOWN (cuid not found in host objects)",
            r["kernel_count"]))
    w("")
    with open(a.out_md, "w") as f:
        f.write("\n".join(L) + "\n")
    print("inventory: %d code objects, %d kernel symbols (%d with hidden args) -> %s / %s" % (
        len(records), result["count_kernel_symbols"], result["count_kernels_with_hidden_args"],
        a.out_json, a.out_md))
    for k, v in fam.items():
        print("  %s: %s" % (k, dict(v)))


if __name__ == "__main__":
    sys.exit(main())
