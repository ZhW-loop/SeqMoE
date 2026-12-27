"""vLLM's FlashAttention-2 as `attn_implementation="fa2_static_kv_attention"`.

Call `register_fa2_static_kv_attention()` once before loading a model with this implementation.

The attention reads only the valid range `[cache_leftpad[b], cache_seqlens[b])` of each row of a
preallocated `StaticCache`. The bounds are device tensors, so the attention can be captured into a
CUDA graph. They are passed as attention kwargs:

  * `cache_seqlens`: [B] int32, end of the valid K/V of each row, including the left padding.
  * `cache_leftpad`: [B] int32, first valid slot of each row.

Without them, e.g. in `model.generate`, the attention falls back to SDPA. The name avoids "flash",
which transformers treats specially.

Attention sinks (`s_aux` in GPT-OSS) are one logit per head that takes part in the softmax but has
no value. They are applied through the log-sum-exp returned by FA2. Layers with a sliding window
need a full-length cache instead of the ring buffer of transformers (`StaticSlidingWindowLayer`).
"""

import torch
import torch.nn.functional as F
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

# Importing this module loads the `_vllm_fa2_C` extension, which registers the ops used below.
from vllm.vllm_flash_attn import flash_attn_interface

ATTN_IMPLEMENTATION = "fa2_static_kv_attention"


@torch.library.custom_op("seqmoe::fa2_static_kv", mutates_args=())
def fa2_static_kv(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_leftpad: torch.Tensor | None,
    softmax_scale: float,
    window_left: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run FA2 over a static KV cache that already contains the K/V of the queries.

    With q_len > 1, this is a causal prefill, in which padding queries output zeros. With
    q_len == 1, it is a decode step over all valid slots.

    Args:
        query: Queries of shape [B, H_q, q_len, D].
        key_cache: Key cache of shape [B, H_kv, max_cache_len, D].
        value_cache: Value cache of the same shape.
        cache_seqlens: End of the valid range of each row.
        cache_leftpad: Start of the valid range of each row, or None for 0.
        softmax_scale: Scale of the attention scores.
        window_left: Number of slots before the query that it can attend to, or -1 for all.

    Returns:
        The output of shape [B, q_len, H_q, D], and the fp32 log-sum-exp of the attention scores,
        of shape [B, H_q, q_len].
    """
    # Number of KV splits: at most 16 for decoding, chosen by FA2 (0) for the prefill.
    num_splits = 0 if query.shape[2] > 1 else min(16, -(-key_cache.shape[2] // 128))
    return torch.ops._vllm_fa2_C.fwd_kvcache(
        # FA2 expects (B, seqlen, heads, dim) and accepts strided views.
        query.transpose(1, 2),
        key_cache.transpose(1, 2),
        value_cache.transpose(1, 2),
        None, None,             # K/V to append: already in the cache
        cache_seqlens,          # seqlens_k: end of each row
        None, None,             # rotary cos and sin: RoPE is already applied
        None,                   # cache_batch_idx
        cache_leftpad,          # leftpad_k: start of each row
        None,                   # block table: the cache is not paged
        None,                   # alibi slopes
        None,                   # output buffer
        softmax_scale,
        query.shape[2] > 1,     # causal
        window_left, 0 if window_left >= 0 else -1,     # sliding window, -1 for none
        0.0,                    # softcap: disabled
        True,                   # rotary interleaved: unused
        num_splits,
    )


@fa2_static_kv.register_fake
def _fa2_static_kv_fake(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_leftpad: torch.Tensor | None,
    softmax_scale: float,
    window_left: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, num_heads, q_len, head_dim = query.shape
    return (
        query.new_empty((batch, q_len, num_heads, head_dim)),
        query.new_empty((batch, num_heads, q_len), dtype=torch.float32),
    )


def _sdpa_with_sinks(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    sinks: torch.Tensor,
    dropout: float,
    scaling: float | None,
) -> tuple[torch.Tensor, None]:
    """Run SDPA with attention sinks.

    Each sink becomes an extra K/V slot of zeros, whose mask bias is the sink logit.
    """
    batch, num_heads, q_len, _ = query.shape
    n_rep = num_heads // key.shape[1]
    key = F.pad(key, (0, 0, 0, 1)).repeat_interleave(n_rep, dim=1)
    value = F.pad(value, (0, 0, 0, 1)).repeat_interleave(n_rep, dim=1)

    kv_len = key.shape[2] - 1
    if attention_mask is None:
        # Causal mask as with `is_causal`: query i is at slot i, even in a longer static cache.
        visible = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device)
        attention_mask = visible.tril() if q_len > 1 else visible
    if attention_mask.dtype == torch.bool:
        attention_mask = torch.zeros_like(attention_mask, dtype=query.dtype).masked_fill_(
            ~attention_mask, float("-inf"))
    bias = torch.cat([
        attention_mask.expand(batch, num_heads, q_len, kv_len),
        sinks.to(query.dtype).view(1, -1, 1, 1).expand(batch, -1, q_len, 1),
    ], dim=-1)
    out = F.scaled_dot_product_attention(
        query, key, value, attn_mask=bias, dropout_p=dropout, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def fa2_static_kv_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    cache_seqlens: torch.Tensor | None = None,
    cache_leftpad: torch.Tensor | None = None,
    s_aux: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Attention function for transformers. Falls back to SDPA without `cache_seqlens`."""
    if cache_seqlens is None and s_aux is not None:
        return _sdpa_with_sinks(module, query, key, value, attention_mask, s_aux, dropout, scaling)
    if cache_seqlens is None:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask,
            dropout=dropout, scaling=scaling, sliding_window=sliding_window, **kwargs,
        )
    if dropout != 0.0:
        raise NotImplementedError(f"{ATTN_IMPLEMENTATION} does not support attention dropout")
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    window_left = sliding_window - 1 if sliding_window is not None else -1
    out, lse = fa2_static_kv(query, key, value, cache_seqlens, cache_leftpad, scaling, window_left)
    if s_aux is not None:
        # FA2 returns sum(e^x * v) / e^lse, and the sink adds e^sink to the denominator only. This
        # is not part of the custom op, so that torch.compile can fuse it.
        keep = torch.sigmoid(lse.transpose(1, 2) - s_aux.float())
        out = out * keep.unsqueeze(-1).to(out.dtype)
    return out, None


_REGISTERED = False


def register_fa2_static_kv_attention():
    """Register `fa2_static_kv_attention` with transformers. Idempotent."""
    global _REGISTERED
    if _REGISTERED:
        return
    if not flash_attn_interface.is_fa_version_supported(2):
        raise RuntimeError(
            "vLLM FlashAttention-2 is unavailable: "
            f"{flash_attn_interface.fa_version_unsupported_reason(2)}"
        )
    AttentionInterface.register(ATTN_IMPLEMENTATION, fa2_static_kv_attention_forward)
    # The mask is only used by the SDPA fallback.
    AttentionMaskInterface.register(ATTN_IMPLEMENTATION, sdpa_mask)
    _REGISTERED = True
