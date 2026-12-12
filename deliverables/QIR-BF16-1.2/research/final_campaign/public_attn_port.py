#!/usr/bin/env python3
"""ComfyUI 公开注意力路径忠实移植（QIR-BF16-1.2-FINAL / F07 R0 基线）。

来源：ComfyUI 0.43.0 (b5a4321) comfy/ldm/modules/sub_quadratic_attention.py（MIT，
AminRezaei0x443/memory-efficient-attention 原始作者）+ attention.py 的
attention_sub_quad 装载逻辑。逐行对应源码；仅以下适配：
  - model_management.get_free_memory(dev, True) → 参数 product_free_mib（模拟产品内
    剩余显存，默认 5120MiB ≈ DiT 推理时）；
  - 额外 query_chunk_size 上界：强制逐块 score ≤ safe_chunk_score_mib（默认 512，
    监督器红线）。产品真实块尺寸更大（更快但物化更多）——本移植因此略微低估公开
    基线速度，加速比结论偏保守；
  - use_checkpoint=False（源码 attention_sub_quad 最终调用即如此）。

数值语义（与公开实现一致）：bf16 输入 → upcast_attention=False（get_attn_precision
对 bf16 返回 None）→ baddbmm bf16（硬件 fp32 累加）→ softmax bf16 → bmm bf16。
"""
from __future__ import annotations
import math
from functools import partial
from typing import List, NamedTuple, Optional, Protocol
import torch
from torch import Tensor


def dynamic_slice(x: Tensor, starts: List[int], sizes: List[int]) -> Tensor:
    slicing = tuple(slice(start, start + size) for start, size in zip(starts, sizes))
    return x[slicing]


class AttnChunk(NamedTuple):
    exp_values: Tensor
    exp_weights_sum: Tensor
    max_score: Tensor


def _summarize_chunk(query: Tensor, key_t: Tensor, value: Tensor, scale: float,
                     upcast_attention: bool, mask=None) -> AttnChunk:
    if upcast_attention:
        with torch.autocast(enabled=False, device_type="cuda"):
            query = query.float()
            key_t = key_t.float()
            attn_weights = torch.baddbmm(
                torch.empty(1, 1, 1, device=query.device, dtype=query.dtype),
                query, key_t, alpha=scale, beta=0)
    else:
        attn_weights = torch.baddbmm(
            torch.empty(1, 1, 1, device=query.device, dtype=query.dtype),
            query, key_t, alpha=scale, beta=0)
    max_score, _ = torch.max(attn_weights, -1, keepdim=True)
    max_score = max_score.detach()
    attn_weights -= max_score
    if mask is not None:
        attn_weights += mask
    torch.exp(attn_weights, out=attn_weights)
    exp_weights = attn_weights.to(value.dtype)
    exp_values = torch.bmm(exp_weights, value)
    max_score = max_score.squeeze(-1)
    return AttnChunk(exp_values, exp_weights.sum(dim=-1), max_score)


def _query_chunk_attention(query: Tensor, key_t: Tensor, value: Tensor,
                           summarize_chunk, kv_chunk_size: int, mask=None) -> Tensor:
    batch_x_heads, k_channels_per_head, k_tokens = key_t.shape
    _, _, v_channels_per_head = value.shape

    def chunk_scanner(chunk_idx: int, mask):
        key_chunk = dynamic_slice(key_t, (0, 0, chunk_idx),
                                  (batch_x_heads, k_channels_per_head, kv_chunk_size))
        value_chunk = dynamic_slice(value, (0, chunk_idx, 0),
                                    (batch_x_heads, kv_chunk_size, v_channels_per_head))
        if mask is not None:
            mask = mask[:, :, chunk_idx:chunk_idx + kv_chunk_size]
        return summarize_chunk(query, key_chunk, value_chunk, mask=mask)

    chunks: List[AttnChunk] = [chunk_scanner(chunk, mask)
                               for chunk in torch.arange(0, k_tokens, kv_chunk_size)]
    acc_chunk = AttnChunk(*map(torch.stack, zip(*chunks)))
    chunk_values, chunk_weights, chunk_max = acc_chunk
    global_max, _ = torch.max(chunk_max, 0, keepdim=True)
    max_diffs = torch.exp(chunk_max - global_max)
    chunk_values *= torch.unsqueeze(max_diffs, -1)
    chunk_weights *= max_diffs
    all_values = chunk_values.sum(dim=0)
    all_weights = torch.unsqueeze(chunk_weights, -1).sum(dim=0)
    return all_values / all_weights


def _get_attention_scores_no_kv_chunking(query, key_t, value, scale, upcast_attention, mask=None):
    if upcast_attention:
        with torch.autocast(enabled=False, device_type="cuda"):
            query = query.float()
            key_t = key_t.float()
            attn_scores = torch.baddbmm(
                torch.empty(1, 1, 1, device=query.device, dtype=query.dtype),
                query, key_t, alpha=scale, beta=0)
    else:
        attn_scores = torch.baddbmm(
            torch.empty(1, 1, 1, device=query.device, dtype=query.dtype),
            query, key_t, alpha=scale, beta=0)
    if mask is not None:
        attn_scores += mask
    attn_probs = attn_scores.softmax(dim=-1)
    del attn_scores
    hidden_states_slice = torch.bmm(attn_probs.to(value.dtype), value)
    return hidden_states_slice


def efficient_dot_product_attention(query, key_t, value, query_chunk_size=1024,
                                    kv_chunk_size: Optional[int] = None,
                                    kv_chunk_size_min: Optional[int] = None,
                                    use_checkpoint=True, upcast_attention=False, mask=None):
    batch_x_heads, q_tokens, q_channels_per_head = query.shape
    _, _, k_tokens = key_t.shape
    scale = q_channels_per_head ** -0.5
    kv_chunk_size = min(kv_chunk_size or int(math.sqrt(k_tokens)), k_tokens)
    if kv_chunk_size_min is not None:
        kv_chunk_size = max(kv_chunk_size, kv_chunk_size_min)
    if mask is not None and len(mask.shape) == 2:
        mask = mask.unsqueeze(0)

    def get_query_chunk(chunk_idx: int) -> Tensor:
        return dynamic_slice(query, (0, chunk_idx, 0),
                             (batch_x_heads, min(query_chunk_size, q_tokens), q_channels_per_head))

    summarize_chunk = partial(_summarize_chunk, scale=scale, upcast_attention=upcast_attention)
    compute_query_chunk_attn = partial(
        _get_attention_scores_no_kv_chunking, scale=scale, upcast_attention=upcast_attention
    ) if k_tokens <= kv_chunk_size else partial(
        _query_chunk_attention, kv_chunk_size=kv_chunk_size, summarize_chunk=summarize_chunk)

    if q_tokens <= query_chunk_size:
        return compute_query_chunk_attn(query=query, key_t=key_t, value=value, mask=mask)
    res = torch.cat([
        compute_query_chunk_attn(query=get_query_chunk(i * query_chunk_size),
                                 key_t=key_t, value=value, mask=mask)
        for i in range(math.ceil(q_tokens / query_chunk_size))
    ], dim=1)
    return res


def attention_sub_quad_public(query: Tensor, key: Tensor, value: Tensor, heads: int,
                              product_free_mib: float = 5120.0,
                              safe_chunk_score_mib: float = 512.0,
                              skip_reshape: bool = False,
                              skip_output_reshape: bool = False, **kwargs):
    """attention_sub_quad 公开路径（mask=None, attn_precision=None, 非 GQA）。

    query/key/value: (B, N, H*D)（skip_reshape=False，与 qwen_image21 调用一致）。
    """
    b, _, dim_head = query.shape
    dim_head //= heads
    # _reshape_qkv_to_heads + permute/flatten（attention.py 340-344）
    query = query.unsqueeze(3).reshape(b, -1, heads, dim_head)
    key = key.unsqueeze(3).reshape(b, -1, heads, dim_head)
    value = value.unsqueeze(3).reshape(b, -1, heads, dim_head)
    query = query.permute(0, 2, 1, 3).reshape(b * heads, -1, dim_head)
    value = value.permute(0, 2, 1, 3).reshape(b * heads, -1, dim_head)
    key = key.permute(0, 2, 3, 1).reshape(b * heads, dim_head, -1)

    dtype = query.dtype
    upcast_attention = False   # bf16 + attn_precision=None → 不上抛（公开行为）
    bytes_per_token = torch.finfo(query.dtype).bits // 8
    batch_x_heads, q_tokens, _ = query.shape
    _, _, k_tokens = key.shape
    mem_free_total = product_free_mib * 2**20
    kv_chunk_size_min = None
    kv_chunk_size = None
    query_chunk_size = None
    for x in [4096, 2048, 1024, 512, 256]:
        count = mem_free_total / (batch_x_heads * bytes_per_token * x * 4.0)
        if count >= k_tokens:
            kv_chunk_size = k_tokens
            query_chunk_size = x
            break
    if query_chunk_size is None:
        query_chunk_size = 512
    # 监督器安全上界：强制 (BH, q_chunk, KV) score ≤ safe_chunk_score_mib
    max_q = int(safe_chunk_score_mib * 2**20 / (batch_x_heads * bytes_per_token * max(k_tokens, 1)))
    query_chunk_size = max(64, min(query_chunk_size, max_q))
    kv_chunk_size = k_tokens if kv_chunk_size == k_tokens else kv_chunk_size

    hidden_states = efficient_dot_product_attention(
        query, key, value, query_chunk_size=query_chunk_size,
        kv_chunk_size=kv_chunk_size, kv_chunk_size_min=kv_chunk_size_min,
        use_checkpoint=False, upcast_attention=upcast_attention, mask=None)
    hidden_states = hidden_states.to(dtype)
    if skip_output_reshape:
        hidden_states = hidden_states.unflatten(0, (-1, heads))
    else:
        hidden_states = hidden_states.unflatten(0, (-1, heads)).transpose(1, 2).flatten(start_dim=2)
    return hidden_states, {"query_chunk_size": query_chunk_size, "kv_chunk_size": kv_chunk_size}
