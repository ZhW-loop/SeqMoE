"""Routers of Qwen3-MoE and GPT-OSS with vLLM's fused top-k softmax kernel.

A single kernel replaces the softmax, top-k, renormalization and cast of `Qwen3MoeTopKRouter` and
`GptOssTopKRouter`. The router logits are unchanged. The selected experts may be in a different
order than with `torch.topk`, but each keeps its weight.
"""

import logging
from types import MethodType

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.gpt_oss import modeling_gpt_oss
from transformers.models.qwen3_moe import modeling_qwen3_moe
from vllm.model_executor.layers.fused_moe import fused_topk

logger = logging.getLogger(__name__)


def _fused_router_forward(self, hidden_states: torch.Tensor):
    """Forward method of `Qwen3MoeTopKRouter` that uses the fused kernel."""
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    router_logits = F.linear(hidden_states, self.weight)
    router_scores, router_indices, _ = fused_topk(
        hidden_states,
        router_logits,
        self.top_k,
        self.norm_topk_prob,
        indices_type=torch.long,
        scoring_func="softmax",
    )
    return router_logits, router_scores.to(router_logits.dtype), router_indices


def _fused_gptoss_router_forward(self, hidden_states: torch.Tensor):
    """Forward method of `GptOssTopKRouter` that uses the fused kernel."""
    router_logits = F.linear(hidden_states, self.weight, self.bias)
    # GPT-OSS applies the softmax to the top-k logits only, which equals the renormalized top-k of
    # the full softmax.
    router_scores, router_indices, _ = fused_topk(
        hidden_states,
        router_logits,
        self.top_k,
        True,
        indices_type=torch.long,
        scoring_func="softmax",
    )
    return router_logits, router_scores.to(router_logits.dtype), router_indices


def register_fused_router_topk(model: nn.Module) -> int:
    """Make every supported router of `model` use the fused kernel. Idempotent.

    Returns:
        The number of modified routers.
    """
    n = 0
    for module in model.modules():
        if isinstance(module, modeling_qwen3_moe.Qwen3MoeTopKRouter):
            forward = _fused_router_forward
        elif isinstance(module, modeling_gpt_oss.GptOssTopKRouter):
            forward = _fused_gptoss_router_forward
        else:
            continue
        if getattr(module, "_seqmoe_fused_router_topk", False):
            continue
        module.forward = MethodType(forward, module)
        module._seqmoe_fused_router_topk = True
        n += 1
    if n:
        logger.info("fused softmax/top-k router in %d layers", n)
    return n
