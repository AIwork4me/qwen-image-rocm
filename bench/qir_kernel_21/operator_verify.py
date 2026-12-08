"""Operator-level EXACT GEMM verification on the 15 real Qwen-Image 2.1 shapes.

Parent mode runs a stock child and an activated child in separate processes,
then compares hashes.  Optional real-activation captures replace random rows
when a full-token capture exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "delivery" / "qir-kernel-2.1"
WEIGHTS = Path("/opt/work/models/diffusion_models/qwen_image_2.1_bf16.safetensors")
SHAPES = json.loads((PKG / "configs" / "qualified_shapes.json").read_text())["shapes"]
PY = os.environ.get("QIR21_PYTHON", sys.executable)


def _hash(t):
    import torch

    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def _weight(role):
    import torch
    from safetensors import safe_open

    if "gate" in role:
        key = "transformer_blocks.0.img_mlp.gate_up.weight"
    elif "down" in role:
        key = "transformer_blocks.0.img_mlp.out.weight"
    else:
        key = "transformer_blocks.0.attn.to_q.weight"
    with safe_open(str(WEIGHTS), framework="pt", device="cpu") as f:
        return f.get_tensor(key).to("cuda", torch.bfloat16).contiguous()


def run_child(mode: str, capture_dir: str, out_path: Path) -> int:
    sys.path.insert(0, str(PKG))
    import torch
    from src import gemm_dispatch

    if mode == "exact":
        st = gemm_dispatch.enable_exact_gemm(mode="on", selftest=True)
        if not st.enabled:
            print(json.dumps({"mode": mode, "error": st.reason_code, "reason": st.reason}))
            return 3
    rows = []
    for key, spec in SHAPES.items():
        m, n, k = (int(x) for x in key.split("x"))
        w = _weight(spec["role"])
        if tuple(w.shape) != (m, k):
            raise RuntimeError(f"weight shape mismatch {key}: {tuple(w.shape)}")
        cap = None
        used_capture = False
        if capture_dir:
            for name in (f"real_{key}.pt", f"{n}x{m}x{k}.pt", f"{key}.pt"):
                cand = Path(capture_dir) / name
                if cand.exists():
                    blob = torch.load(cand, map_location="cuda", weights_only=False)
                    x = blob["x"].to(torch.bfloat16)
                    if tuple(x.shape) == (n, k):
                        cap = cand
                        used_capture = True
                        break
        if cap is None:
            g = torch.Generator(device="cuda").manual_seed(20261208)
            x = torch.randn((n, k), device="cuda", dtype=torch.float32, generator=g).to(
                torch.bfloat16
            )
        y = torch.mm(x, w.t())
        torch.cuda.synchronize()
        rows.append(
            {
                "key": key,
                "role": spec["role"],
                "input": "real_activation_full" if used_capture else "frozen_random",
                "hash": _hash(y),
                "shape": [n, k],
            }
        )
        del w, x, y
        torch.cuda.empty_cache()
    g = torch.Generator(device="cuda").manual_seed(11)
    fw = torch.randn((100, 37), device="cuda", dtype=torch.float32, generator=g).to(torch.bfloat16)
    fx = torch.randn((12345, 37), device="cuda", dtype=torch.float32, generator=g).to(
        torch.bfloat16
    )
    fp16_ref = torch.mm(fx.to(torch.float16), fw.t().to(torch.float16))
    fp16_h = _hash(fp16_ref)
    unknown = torch.mm(fx, fw.t())
    payload = {
        "mode": mode,
        "rows": rows,
        "unknown_shape_hash": _hash(unknown),
        "fp16_hash": fp16_h,
        "dispatch": gemm_dispatch.status().to_dict() if mode == "exact" else None,
    }
    out_path.write_text(json.dumps(payload, indent=1))
    if mode == "exact":
        gemm_dispatch.rollback("operator_verify_end")
    print("CHILD_OK", mode, out_path)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stock", "exact"])
    ap.add_argument("--capture-dir", default="")
    ap.add_argument("--child-out")
    ap.add_argument("--reference", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    if args.mode:
        return run_child(args.mode, args.capture_dir, Path(args.child_out))
    out.parent.mkdir(parents=True, exist_ok=True)
    ref_path = Path(args.reference) if args.reference else out.parent / "q26_operator_stock.json"
    cand_path = out.parent / "q26_operator_exact.json"
    env = dict(os.environ)
    env["QIR21_EXACT_GEMM"] = "off"
    subprocess.run(
        [
            PY,
            __file__,
            "--mode",
            "stock",
            "--capture-dir",
            args.capture_dir,
            "--child-out",
            str(ref_path),
            "--out",
            str(out),
        ],
        check=True,
        env=env,
    )
    env = dict(os.environ)
    env["QIR21_EXACT_GEMM"] = "on"
    verbose_log = out.parent / "q26_operator_exact_verbose.log"
    if args.verbose:
        env["PYTORCH_TUNABLEOP_VERBOSE"] = "3"
        with open(verbose_log, "w") as logf:
            subprocess.run(
                [
                    PY,
                    __file__,
                    "--mode",
                    "exact",
                    "--capture-dir",
                    args.capture_dir,
                    "--child-out",
                    str(cand_path),
                    "--out",
                    str(out),
                ],
                check=True,
                env=env,
                stdout=logf,
                stderr=subprocess.STDOUT,
            )
    else:
        subprocess.run(
            [
                PY,
                __file__,
                "--mode",
                "exact",
                "--capture-dir",
                args.capture_dir,
                "--child-out",
                str(cand_path),
            ],
            check=True,
            env=env,
        )
    ref = json.loads(ref_path.read_text())
    cand = json.loads(cand_path.read_text())
    by_key = {r["key"]: r for r in ref["rows"]}
    comparisons = []
    for row in cand["rows"]:
        base = by_key[row["key"]]
        comparisons.append(
            {
                "key": row["key"],
                "input": row["input"],
                "bitwise": row["hash"] == base["hash"],
                "stock_hash": base["hash"],
                "exact_hash": row["hash"],
            }
        )
    unknown_ok = cand["unknown_shape_hash"] == ref["unknown_shape_hash"]
    fp16_ok = cand["fp16_hash"] == ref["fp16_hash"]
    hits = {}
    if verbose_log.exists():
        text = verbose_log.read_text(errors="replace")
        for m in re.finditer(
            r"ResultEntry found for GemmTunableOp_BFloat16_TN,(tn_\d+_\d+_\d+_ld_\d+_\d+_\d+)",
            text,
        ):
            hits[m.group(1)] = hits.get(m.group(1), 0) + 1
        defaults = len(re.findall(r"no result, using default", text))
    else:
        defaults = None
    result = {
        "mission": "QIR-KERNEL-2.1",
        "shapes": len(comparisons),
        "all_bitwise": all(c["bitwise"] for c in comparisons),
        "unknown_shape_bitwise": unknown_ok,
        "fp16_unknown_bitwise": fp16_ok,
        "comparisons": comparisons,
        "dispatch_hits": hits,
        "default_dispatch_count": defaults,
        "exact_dispatch_status": cand.get("dispatch"),
    }
    out.write_text(json.dumps(result, indent=1))
    print(
        "OPERATOR_VERIFY",
        result["all_bitwise"],
        "unknown",
        unknown_ok,
        "fp16",
        fp16_ok,
        "hits",
        len(hits),
    )
    return 0 if result["all_bitwise"] and unknown_ok and fp16_ok else 5


if __name__ == "__main__":
    raise SystemExit(main())
