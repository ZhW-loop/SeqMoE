"""Fused Q/K/V projection for the attention of GPT-OSS.

The attention of GPT-OSS is in BF16, since MXFP4 covers only the experts. The weights and biases of
the three projections are concatenated along the output dimension into one `qkv_proj`, so each layer
runs one projection instead of three.

When decoding a single sequence, RoPE and the KV cache update also run as one kernel, and the
projections run as matrix-vector products (`bf16_gemv`).
"""

import logging
import types
from typing import Callable

import torch
import triton
import triton.language as tl
from torch import nn
from transformers.models.gpt_oss import modeling_gpt_oss

from .register_bf16_gemv import bf16_gemv

logger = logging.getLogger(__name__)


@triton.jit
def _rope_kv_kernel(
    qkv_ptr, cos_ptr, sin_ptr, seqlen_ptr, q_ptr, key_ptr, value_ptr,
    n_q, n_kv,
    stride_head, stride_slot,
    HEAD_DIM: tl.constexpr,
):
    """Process one head of the fused projection of a token.

    A Q head is rotated and written to the output, a K head is rotated and written to the cache, and
    a V head is copied to the cache.
    """
    head = tl.program_id(0)
    offs = tl.arange(0, HEAD_DIM)
    half = HEAD_DIM // 2
    head_ptr = qkv_ptr + head * HEAD_DIM
    x = tl.load(head_ptr + offs)
    slot = tl.load(seqlen_ptr).to(tl.int64) - 1

    if head < n_q + n_kv:
        own = x.to(tl.float32)
        # The same dimension in the other half of the head.
        other = tl.load(head_ptr + (offs ^ half)).to(tl.float32)
        cos = tl.load(cos_ptr + offs % half).to(tl.float32)
        sin = tl.load(sin_ptr + offs % half).to(tl.float32)
        rotated = tl.where(offs < half, own * cos - other * sin, own * cos + other * sin).to(x.dtype)
        if head < n_q:
            tl.store(q_ptr + head * HEAD_DIM + offs, rotated)
        else:
            tl.store(key_ptr + (head - n_q) * stride_head + slot * stride_slot + offs, rotated)
    else:
        tl.store(value_ptr + (head - n_q - n_kv) * stride_head + slot * stride_slot + offs, x)


@torch.library.custom_op("seqmoe::rope_kv_update", mutates_args=("key_cache", "value_cache"))
def rope_kv_update(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE and update the static KV cache for one token of one sequence.

    Args:
        qkv: Output of the fused projection, of shape [1, 1, (H_q + 2 * H_kv) * D].
        cos: Rotary cosines of shape [1, 1, D / 2].
        sin: Rotary sines of the same shape.
        key_cache: Key cache of shape [1, H_kv, max_cache_len, D], updated in place.
        value_cache: Value cache of the same shape, updated in place.
        cache_seqlens: Length of the cache including this token, whose slot is
            `cache_seqlens - 1`.

    Returns:
        The rotated query of shape [1, H_q, 1, D].
    """
    _, n_kv, _, head_dim = key_cache.shape
    n_q = qkv.shape[-1] // head_dim - 2 * n_kv
    q = qkv.new_empty((1, n_q, 1, head_dim))
    _rope_kv_kernel[(n_q + 2 * n_kv,)](
        qkv, cos, sin, cache_seqlens, q, key_cache, value_cache,
        n_q, n_kv,
        key_cache.stride(1), key_cache.stride(2),
        HEAD_DIM=head_dim, num_warps=2,
    )
    return q


@rope_kv_update.register_fake
def _rope_kv_update_fake(qkv, cos, sin, key_cache, value_cache, cache_seqlens):
    _, n_kv, _, head_dim = key_cache.shape
    return qkv.new_empty((1, qkv.shape[-1] // head_dim - 2 * n_kv, 1, head_dim))


def _fused_qkv(projections: tuple[nn.Linear, ...]) -> nn.Linear:
    """Concatenate linear layers along the output dimension."""
    q_proj = projections[0]
    # Not an assert, which PYTHONOPTIMIZE=1 would disable.
    if any((p.bias is not None) != (q_proj.bias is not None) for p in projections):
        raise ValueError("Q/K/V projections must agree on bias")
    has_bias = q_proj.bias is not None
    with torch.device("meta"):
        fused = nn.Linear(q_proj.in_features, sum(p.out_features for p in projections), bias=has_bias)
    fused.weight = nn.Parameter(
        torch.cat([p.weight.detach() for p in projections], dim=0), requires_grad=False)
    if has_bias:
        fused.bias = nn.Parameter(
            torch.cat([p.bias.detach() for p in projections], dim=0), requires_grad=False)
    return fused


def _fused_qkv_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Forward method of `GptOssAttention` that uses the fused `qkv_proj`."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings
    # Decoding a single sequence with a static cache whose length is stored on the device.
    cache_seqlens = kwargs.get("cache_seqlens")
    is_single_token = cache_seqlens is not None and past_key_values is not None \
        and tuple(input_shape) == (1, 1)

    if is_single_token:
        cache = past_key_values.layers[self.layer_idx]
        key_states, value_states = cache.keys, cache.values
        query_states = rope_kv_update(
            bf16_gemv(hidden_states, self.qkv_proj.weight, self.qkv_proj.bias),
            cos, sin, key_states, value_states, cache_seqlens)
    else:
        query_states, key_states, value_states = (
            states.view(hidden_shape).transpose(1, 2)
            for states in self.qkv_proj(hidden_states).split(self._seqmoe_qkv_split, dim=-1)
        )
        query_states, key_states = modeling_gpt_oss.apply_rotary_pos_emb(query_states, key_states, cos, sin)
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    attention_interface: Callable = modeling_gpt_oss.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_gpt_oss.eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        s_aux=self.sinks,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    if is_single_token:
        attn_output = bf16_gemv(attn_output, self.o_proj.weight, self.o_proj.bias)
    else:
        attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


@torch.no_grad()
def register_fused_bf16_qkv(model: nn.Module) -> int:
    """Fuse the Q/K/V projections of every GPT-OSS attention module in place. Idempotent.

    Returns:
        The number of fused modules, 0 for other models.
    """
    n = 0
    for module in model.modules():
        if not isinstance(module, modeling_gpt_oss.GptOssAttention) or hasattr(module, "qkv_proj"):
            continue
        projections = (module.q_proj, module.k_proj, module.v_proj)
        module._seqmoe_qkv_split = tuple(p.out_features for p in projections)
        module.qkv_proj = _fused_qkv(projections)
        del module.q_proj, module.k_proj, module.v_proj
        module.forward = types.MethodType(_fused_qkv_attention_forward, module)
        n += 1
    if n:
        logger.info("fused BF16 q/k/v projections in %d GPT-OSS attention layers", n)
    return n
