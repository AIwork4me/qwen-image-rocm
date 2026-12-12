#!/usr/bin/env python3
"""A7 v2 Attention Dispatcher（QIR-BF16-1.2-FINAL / F01.2 安全收口）。

三模式（唯一配置源 a7_config.json）：
  RESEARCH          科研/复现（默认）：QIR_A7V2_ENABLED=1 时按注册表命中运行。
  NATIVE_VALIDATION 孟总 Native Linux 验收：同 RESEARCH 门禁，输出标记 validation-grade。
  PRODUCTION        生产：默认回退。仅当全部记录/身份/工件门禁通过且变体在
                    allowed_variants（默认仅 strict）内才运行内核。

Guard 链（逐项记录）：模式/启用/变体/rank-4/dtype/B=1/D=128/KV>0/KV 一致/
设备一致/最内维 stride==1/workspace 上界/显存余量/triton 版本/注册表命中/
[PRODUCTION] 四类记录 + 环境身份 + 内核工件哈希。

裁决三分：RUN_KERNEL / FALLBACK / REJECT（无 fallback 且被拒时抛 RuntimeError）。

用法：
  out, info = dispatch_a7_v2(q, k, v, variant="a7_v2_strict", fallback=my_attention)
  info["used"] ∈ {"a7_v2_strict", "a7_v2_perf", "a7_v1", "fallback", "rejected"}
"""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
import torch

_HERE = Path(__file__).resolve().parent
_CONFIG_PATH = _HERE / "a7_config.json"
_REGISTRY_PATH = _HERE / "tuning_registry.json"
_MANIFEST_PATH = _HERE / "qualification_manifest.json"

_CACHE: dict = {}


def _load_json(p: Path) -> dict:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _config() -> dict:
    if "cfg" not in _CACHE:
        _CACHE["cfg"] = _load_json(_CONFIG_PATH)
    return _CACHE["cfg"]


def _variants() -> dict:
    return _config()["variants"]


def resolve_mode(mode: str | None = None) -> str:
    if mode is not None:
        m = mode.upper()
    else:
        m = os.environ.get(_config()["modes"]["env_var"], _config()["modes"]["default"]).upper()
    if m not in _config()["modes"]["values"]:
        return _config()["modes"]["default"]
    return m


def _kernel_fn():
    """加载内核（延迟导入；CPU-only 测试不触达此路径）。"""
    import importlib.util
    kf = _HERE / "triton_fa_factorial.py"
    spec = importlib.util.spec_from_file_location("a7v2_triton_fa_factorial", kf)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fa_factorial


def _artifact_hash_ok(manifest: dict) -> tuple[bool, str]:
    """内核工件身份：sha256(triton_fa_factorial.py) == manifest.artifact_hashes[...]。"""
    kf = _HERE / _config()["kernel_artifact"]
    want = (manifest.get("artifact_hashes") or {}).get(kf.name)
    if not want:
        return False, "manifest_missing_artifact_hash"
    h = hashlib.sha256(kf.read_bytes()).hexdigest()
    return (h == want), ("match" if h == want else f"hash_mismatch({h[:12]}!={want[:12]})")


def _env_identity_ok(manifest: dict) -> tuple[bool, list[str]]:
    """环境身份：架构/ROCm/Triton/torch 与 manifest 一致（仅字符串精确比较）。

    注：不做任何 HIP 初始化探测（CUDA_VISIBLE_DEVICES 隐藏时 ROCm 构建的
    torch.cuda.is_available() 仍会初始化 HIP 并可能触碰遗留栈；CPU-only 测试安全）。
    """
    problems = []
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "" or os.environ.get("HIP_VISIBLE_DEVICES", "") == "":
        problems.append("cuda_hidden_by_env(identity unverifiable)")
        return False, problems
    try:
        import triton
        if triton.__version__.split("+")[0] != manifest.get("triton"):
            problems.append(f"triton {triton.__version__} != {manifest.get('triton')}")
    except ImportError:
        problems.append("triton_missing")
    if torch.__version__ != manifest.get("pytorch"):
        problems.append(f"torch {torch.__version__} != {manifest.get('pytorch')}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        arch = getattr(props, "gcnArchName", "").split(":")[0]
        if arch != manifest.get("architecture"):
            problems.append(f"arch {arch} != {manifest.get('architecture')}")
    else:
        problems.append("cuda_unavailable")
    return (not problems), problems


def _production_records_ok() -> tuple[bool, dict]:
    """四类准入记录必须以真实文件存在于 qualification_records/ 且自校验通过。

    每个记录文件为 JSON：{"record_type": ..., "status": "PASS", "self_sha256_payload": {...},
    "self_sha256": sha256(canonical-json(payload))}。不接受调用者注入。
    """
    prod = _config()["modes"]["production"]
    rdir = _HERE / prod["records_dir"]
    out = {}
    for rt in prod["required_records"]:
        p = rdir / f"{rt}.json"
        if not p.exists():
            out[rt] = "MISSING"
            continue
        try:
            rec = _load_json(p)
        except (OSError, json.JSONDecodeError) as e:
            out[rt] = f"UNREADABLE:{type(e).__name__}"
            continue
        payload = rec.get("self_sha256_payload")
        want = rec.get("self_sha256")
        got = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() if payload is not None else None
        if rec.get("record_type") != rt or rec.get("status") != "PASS" or not want or got != want:
            out[rt] = f"INVALID(status={rec.get('status')},hash={'ok' if got == want else 'bad'})"
        else:
            out[rt] = "OK"
    return all(v == "OK" for v in out.values()), out


def dispatch_a7_v2(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   variant: str = "a7_v2_perf",
                   fallback=None,
                   mode: str | None = None,
                   min_free_mib: float = 2048.0):
    """带完整 Guard 的调度入口。fallback 签名同 (q,k,v)->out。

    F01.2 变更：移除 registry 注入参数（禁止调用者绕过正式门禁）；
    新增 mode 参数与 PRODUCTION 门禁链。
    """
    cfg = _config()
    m = resolve_mode(mode)
    info = {"used": "rejected", "kernel": None, "reasons": [], "config": None,
            "variant": variant, "mode": m}
    reasons = info["reasons"]

    enabled = os.environ.get(cfg["modes"]["enable_env"], "0") == "1"
    if not enabled:
        reasons.append(f"not_enabled({cfg['modes']['enable_env']}!=1, default-off)")
        return _fb(q, k, v, fallback, info)

    variants = _variants()
    if variant not in variants:
        reasons.append(f"unknown_variant:{variant}")
        return _fb(q, k, v, fallback, info)

    # ---- PRODUCTION 策略门禁（记录/身份/工件；不依赖张量有效性，先行拒绝）----
    if m == "PRODUCTION":
        manifest = _load_json(_MANIFEST_PATH)
        allowed = cfg["modes"]["production"]["allowed_variants"]
        if variant not in allowed:
            reasons.append(f"variant_not_production_allowed({variant} not in {allowed})")
        rec_ok, recs = _production_records_ok()
        if not rec_ok:
            reasons.append(f"qualification_records:{recs}")
        id_ok, idp = _env_identity_ok(manifest)
        if not id_ok:
            reasons.append(f"env_identity:{idp}")
        h_ok, hmsg = _artifact_hash_ok(manifest)
        if not h_ok:
            reasons.append(f"kernel_artifact:{hmsg}")
        nl = (manifest.get("native_linux_qualification"))
        if nl != "PASS":
            reasons.append(f"manifest_native_linux={nl}")
        if reasons:
            return _fb(q, k, v, fallback, info)

    # ---- 张量 Guard（廉价检查在前，CPU-only 测试可达）----
    for name, t in (("q", q), ("k", k), ("v", v)):
        if not isinstance(t, torch.Tensor):
            reasons.append(f"{name}_not_tensor")
        elif t.dim() != 4:
            reasons.append(f"{name}_rank={t.dim()}!=4")
    if reasons:
        return _fb(q, k, v, fallback, info)
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        reasons.append("not_cuda")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        reasons.append("dtype_not_bf16")
    if q.device != k.device or q.device != v.device:
        reasons.append("device_mismatch")
    B, H, Q_len, D = q.shape
    if B != 1:
        reasons.append(f"batch={B}!=1")
    if D != 128:
        reasons.append(f"head_dim={D}!=128 (scale 1/sqrt(128) 固化于内核；不支持自定义 scale)")
    _, HK, KV_len, DK = k.shape
    _, HV, _, DV = v.shape
    if KV_len <= 0:
        reasons.append("kv_len_nonpositive(no fully-masked-row support)")
    if (HK, DK) != (H, D) or (HV, DV) != (H, D):
        reasons.append("head_geometry_mismatch(q/k/v)")
    if k.shape[2] != v.shape[2]:
        reasons.append("kv_len_mismatch")
    # mask 语义：本接口不接收语义/causal mask（拒绝到 fallback 由调用方处理其 mask 路径）
    # layout：E0012/AQ06 —— 内核要求最内维 stride==1（D 维非连续会静默错算）
    if q.stride(3) != 1 or k.stride(3) != 1 or v.stride(3) != 1:
        reasons.append("innermost_dim_not_contiguous(E0012)")
    if reasons:
        return _fb(q, k, v, fallback, info)

    # ---- 环境 Guard ----
    try:
        import triton
        if tuple(int(x) for x in triton.__version__.split("+")[0].split(".")[:2]) < (3, 9):
            reasons.append(f"triton={triton.__version__}<3.9")
    except ImportError:
        reasons.append("triton_missing")
    free_mib = torch.cuda.mem_get_info()[0] / 2**20
    if free_mib < min_free_mib:
        reasons.append(f"free_vram={free_mib:.0f}MiB<{min_free_mib}MiB")

    # ---- 注册表 Guard（包内文件，不可注入）----
    reg = _load_json(_REGISTRY_PATH)
    key = f"q{Q_len}_kv{KV_len}_h{H}_d{D}"
    entry = reg.get("shapes", {}).get(key)
    if entry is None:
        reasons.append(f"shape_not_qualified:{key}")
        return _fb(q, k, v, fallback, info)
    # RESEARCH / NATIVE_VALIDATION：QUALIFIED_WSL2 即可（后者在 info["mode"] 标记 validation-grade；
    # 验收脚本本身直接调用内核产出记录，不经此门）。PRODUCTION 另需四类记录（上方已查）。
    if entry.get("qualification") != "QUALIFIED_WSL2":
        reasons.append(f"qualification={entry.get('qualification')}")
        return _fb(q, k, v, fallback, info)
    ws = (entry.get("resource") or {}).get("workspace_mib", 0)
    if not isinstance(ws, (int, float)) or ws < 0 or ws > 512:
        reasons.append(f"workspace_bound_unknown_or_over({ws})")
        return _fb(q, k, v, fallback, info)

    # ---- 命中：调度 ----
    tile = dict(cfg["tile_defaults"])
    tile.update(entry.get("config", {}))
    var = variants[variant]
    fn = _kernel_fn()
    out = fn(q, k, v,
             use_exp2=var["use_exp2"], mask_elim=var["mask_elim"],
             BLOCK_M=tile["BLOCK_M"], BLOCK_N=tile["BLOCK_N"],
             num_warps=tile["num_warps"], num_stages=var["num_stages"])
    info.update({"used": variant, "kernel": "triton_fa_factorial",
                 "config": {**tile, "cell": var["cell"],
                            "use_exp2": var["use_exp2"], "mask_elim": var["mask_elim"],
                            "num_stages": var["num_stages"]}})
    if os.environ.get("QIR_A7V2_DEBUG"):
        print(f"[a7_v2] {info}")
    return out, info


def _fb(q, k, v, fallback, info):
    if fallback is not None:
        out = fallback(q, k, v)
        info["used"] = "fallback"
        return out, info
    info["used"] = "rejected"
    if os.environ.get("QIR_A7V2_DEBUG"):
        print(f"[a7_v2 reject] {info['reasons']}")
    raise RuntimeError("a7_v2 rejected and no fallback provided: "
                       + "; ".join(info["reasons"]))


if __name__ == "__main__":
    print("dispatcher selfcheck: config variants:", list(_variants()),
          "| registry keys:", list(_load_json(_REGISTRY_PATH).get("shapes", {}).keys()))
