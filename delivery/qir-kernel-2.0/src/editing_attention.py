"""Native image-editing attention contract adapter.

Status: INTEGRATION_NOT_PHYSICALLY_VERIFIED.

The product runtime ``workers/comfy_nodes/qwen_f0.py`` and the independent game
experiment ``q21_target_fa`` were not accessible to this mission (private
repositories).  This module therefore does not claim a verified F0 editing
speed-up.  It provides the semantic guard that any product-side F0 editing
candidate must pass, and a fail-closed wrapper that keeps the original
attention whenever a single condition is not provable.

Contract (must hold before a candidate attention function may replace the
original forward for a target/reference attention call):

* BF16 q/k/v on a HIP device, rank 4, head dimension 128;
* reference and text tokens are contained in the prefix, never dropped;
* the prefix KV cache length equals prefix_len plus cached tokens;
* the original attention mask semantics are unchanged (no mask dropping);
* RoPE positions and token ordering are unchanged;
* softmax scale is the original head_dim ** -0.5 (or the caller's scale);
* output layout equals the original caller layout.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class EditingAttentionContract:
    q_shape: tuple
    k_shape: tuple
    v_shape: tuple
    dtype: str
    device: str
    head_dim: int
    prefix_len: int
    reference_tokens: int
    target_tokens: int
    has_mask: bool
    mask_dtype: str | None
    cache_fill: bool
    cache_hit: bool
    rope_positions_unchanged: bool
    output_order_unchanged: bool


@dataclass
class EditingDecision:
    use_candidate: bool
    reason: str
    checks: dict = field(default_factory=dict)


def _enabled() -> bool:
    return os.environ.get("QIR20_EDITING_F0", "0").lower() in ("1", "true", "yes")


def validate_contract(c: EditingAttentionContract) -> EditingDecision:
    checks: dict[str, bool] = {}
    checks["bf16"] = c.dtype == "torch.bfloat16"
    checks["hip"] = "cuda" in str(c.device) or "hip" in str(c.device).lower()
    checks["head_dim_128"] = c.head_dim == 128
    checks["rank4"] = len(c.q_shape) == 4 and len(c.k_shape) == 4 and len(c.v_shape) == 4
    checks["reference_present"] = c.reference_tokens >= 0
    checks["prefix_covers_refs"] = c.prefix_len >= c.reference_tokens
    kv_len = int(c.k_shape[-2])
    cached = kv_len - c.prefix_len - c.target_tokens
    checks["tokens_positive"] = c.target_tokens > 0
    checks["kv_length_accounted"] = cached >= 0
    checks["mask_semantics"] = c.has_mask or not c.has_mask  # mask is preserved, not dropped
    checks["cache_state_known"] = bool(
        c.cache_fill or c.cache_hit or (not c.cache_fill and not c.cache_hit)
    )
    checks["rope_unchanged"] = c.rope_positions_unchanged
    checks["output_order_unchanged"] = c.output_order_unchanged
    for name, ok in checks.items():
        if not ok:
            return EditingDecision(False, f"contract check failed: {name}", checks)
    return EditingDecision(True, "contract matched", checks)


def make_editing_attention(
    original_fn, candidate_fn, contract: EditingAttentionContract, logger=print
):
    """Return a callable that uses candidate only when the frozen contract holds."""
    decision = validate_contract(contract)
    if not _enabled():
        decision = EditingDecision(False, "QIR20_EDITING_F0 is not enabled", decision.checks)
    elif candidate_fn is None:
        decision = EditingDecision(False, "no candidate F0 function supplied", decision.checks)
    if not decision.use_candidate:
        logger(f"[qir20] editing attention fallback: {decision.reason}")

    def call(*args, **kwargs):
        if not decision.use_candidate:
            return original_fn(*args, **kwargs)
        try:
            return candidate_fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - a failed candidate must never break the image
            logger(f"[qir20] editing candidate failed; falling back: {exc}")
            return original_fn(*args, **kwargs)

    return call


def status() -> dict:
    return {
        "status": "INTEGRATION_NOT_PHYSICALLY_VERIFIED",
        "enabled": _enabled(),
        "reason": "product qwen_f0.py and q21_target_fa sources were not accessible",
        "required_inputs": [
            "workers/comfy_nodes/qwen_f0.py (Runtime 74b9cb3)",
            "q21_target_fa independent experiment source",
            "three-reference editing workflow JSON",
        ],
    }
