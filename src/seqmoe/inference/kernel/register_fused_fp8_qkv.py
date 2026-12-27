"""Fused Q/K/V projection for the block-FP8 attention of Qwen3-MoE.

The weights and block scales of the three projections are concatenated along the output dimension
into one `qkv_proj`, without requantization, so each layer runs one projection instead of three.
BF16 checkpoints are left unchanged.
"""

import logging
import types
from typing import Callable

import torch
from torch import nn
from transformers.integrations.finegrained_fp8 import FP8Linear
from transformers.models.qwen3_moe import modeling_qwen3_moe

logger = logging.getLogger(__name__)


def _fused_fp8_qkv(q_proj: FP8Linear, k_proj: FP8Linear, v_proj: FP8Linear) -> FP8Linear:
    """Concatenate block-FP8 linear layers along the output dimension."""
    projections = (q_proj, k_proj, v_proj)
    # Not asserts, which PYTHONOPTIMIZE=1 would disable.
    if any(p.in_features != q_proj.in_features for p in projections):
        raise ValueError("Q/K/V projections must have the same input size")
    if q_proj.block_size is None or any(p.block_size != q_proj.block_size for p in projections):
        raise ValueError("Q/K/V fusion needs one block-wise FP8 block size for all three")
    if any(p.activation_scheme != "dynamic" for p in projections):
        raise ValueError("Q/K/V fusion needs dynamic activation quantization")
    block_n = q_proj.block_size[0]
    if any(p.out_features % block_n for p in projections):
        raise ValueError(
            f"each Q/K/V output size must be a multiple of the FP8 block ({block_n}) so the "
            "scales concatenate without requantization"
        )
    if any((p.bias is not None) != (q_proj.bias is not None) for p in projections):
        raise ValueError("Q/K/V projections must agree on bias")

    fused = FP8Linear(
        q_proj.in_features,
        sum(p.out_features for p in projections),
        block_size=q_proj.block_size,
        activation_scheme=q_proj.activation_scheme,
        scale_fmt="ue8m0" if q_proj.weight_scale_inv.element_size() == 1 else "float",
        has_bias=q_proj.bias is not None,
    )
    fused.weight = nn.Parameter(
        torch.cat([p.weight.detach() for p in projections], dim=0), requires_grad=False)
    fused.weight_scale_inv = nn.Parameter(
        torch.cat([p.weight_scale_inv.detach() for p in projections], dim=0), requires_grad=False)
    if q_proj.bias is not None:
        fused.bias = nn.Parameter(
            torch.cat([p.bias.detach() for p in projections], dim=0), requires_grad=False)
    fused._deepgemm_disabled = any(getattr(p, "_deepgemm_disabled", False) for p in projections)
    return fused


def _fused_qkv_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Forward method of `Qwen3MoeAttention` that uses the fused `qkv_proj`."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states, key_states, value_states = self.qkv_proj(hidden_states).split(
        self._seqmoe_qkv_split, dim=-1)
    query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(key_states.view(hidden_shape)).transpose(1, 2)
    value_states = value_states.view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = modeling_qwen3_moe.apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    attention_interface: Callable = modeling_qwen3_moe.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_qwen3_moe.eager_attention_forward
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
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


@torch.no_grad()
def register_fused_fp8_qkv(model: nn.Module) -> int:
    """Fuse the Q/K/V projections of every block-FP8 Qwen3-MoE attention in place. Idempotent.

    Returns:
        The number of fused modules, 0 for a BF16 checkpoint.
    """
    n = 0
    for module in model.modules():
        if not isinstance(module, modeling_qwen3_moe.Qwen3MoeAttention) or hasattr(module, "qkv_proj"):
            continue
        if not all(isinstance(getattr(module, name, None), FP8Linear) for name in ("q_proj", "k_proj", "v_proj")):
            continue
        module._seqmoe_qkv_split = (
            module.q_proj.out_features, module.k_proj.out_features, module.v_proj.out_features)
        module.qkv_proj = _fused_fp8_qkv(module.q_proj, module.k_proj, module.v_proj)
        del module.q_proj, module.k_proj, module.v_proj
        module.forward = types.MethodType(_fused_qkv_attention_forward, module)
        n += 1
    if n:
        logger.info("fused FP8 q/k/v projections in %d Qwen3-MoE attention layers", n)
    return n
