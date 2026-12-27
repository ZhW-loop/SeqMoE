import copy
import torch
from typing import Callable, Optional
from vllm._custom_ops import topk_softmax

from ..hook import GptOssRouterHook
from ..kernel.register_bf16_gemv import bf16_gemv_out
from ..kernel.register_mxfp4_splitk_moe_kernel import mxfp4_splitk_experts_forward
from .offload_cg_qwen3 import Qwen3Buffers, Qwen3OFFLOADCUDAGRAPH


class GptOssBuffers(Qwen3Buffers):
    """Static buffers of the GPT-OSS decode step."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # GPT-OSS rotates both halves of a head by the same angles, so cos and sin are half as wide.
        self.cos = self.cos[..., ::2].clone()
        self.sin = self.sin[..., ::2].clone()
        # The top-k kernel writes fp32 scores and needs a scratch buffer.
        self.router_scores = self.router_scores.float()
        self.topk_scratch = self.router_indices.to(torch.int32)


class GptOssOFFLOADCUDAGRAPH(Qwen3OFFLOADCUDAGRAPH):
    """GPT-OSS inference with expert offloading and a CUDA-graph-captured decode step.

    The decode step is the same as in `Qwen3OFFLOADCUDAGRAPH`, except that the router and experts
    kernels write directly to the static buffers. It requires `fa2_static_kv_attention`, which
    applies the attention sinks and the sliding windows itself and does not use an attention mask.
    """

    buffers_cls = GptOssBuffers
    router_hook_cls = GptOssRouterHook

    def _cache_config(self):
        """Return a config that gives every layer a full-length KV cache.

        For sliding window layers, transformers uses a ring buffer whose write position is a Python
        value, which a graph replay cannot advance.
        """
        config = copy.copy(self.config)
        config.layer_types = ['full_attention'] * len(self.layers)
        return config

    def _router(self, layer_idx: int) -> torch.nn.Module:
        return self.layers[layer_idx].mlp.router

    def _prefill_mask(self, inputs_embeds, attention_mask, position_ids) -> Optional[torch.Tensor]:
        return None

    def _attn_kwargs(self, implementation: str) -> dict:
        kwargs = super()._attn_kwargs(implementation)
        if not kwargs:
            raise ValueError(f"GPT-OSS offloading requires fa2_static_kv_attention, got {implementation}")
        return kwargs

    def _attn_router_fn(self, layer_idx: int):
        """Run the attention part of the layer, up to the input of the router.

        The router itself runs in `_router_fn`.
        """
        layer = self.layers[layer_idx]
        buf = self.buffers

        residual = buf.hidden
        hidden_states = layer.input_layernorm(residual)
        hidden_states, _ = layer.self_attn(
            hidden_states=hidden_states,
            position_embeddings=(buf.cos, buf.sin),
            attention_mask=None,
            past_key_values=self.static_cache,
            **self.decode_attn_kwargs,
        )
        hidden_states = residual + hidden_states

        buf.residual.copy_(hidden_states)
        hidden_states = layer.post_attention_layernorm(hidden_states)
        buf.moe_in.copy_(hidden_states.view(-1, self.config.hidden_size))

    def _router_fn(self, layer_idx: int):
        """Run the router, writing its logits, scores and indices to the static buffers."""
        router = self._router(layer_idx)
        buf = self.buffers
        logits = self._router_logits_buf(layer_idx)

        if self.batch_size == 1:
            bf16_gemv_out(buf.moe_in, router.weight, router.bias, logits)
        else:
            torch.addmm(router.bias, buf.moe_in, router.weight.t(), out=logits)
        # The softmax over the top-k logits equals the renormalized top-k of the full softmax.
        topk_softmax(buf.router_scores, buf.router_indices, buf.topk_scratch, logits, renormalize=True)

    def _experts_fn(self, layer_idx: int):
        """Run the experts of the layer. Their last kernel also adds the residual."""
        buf = self.buffers
        mxfp4_splitk_experts_forward(
            self.layers[layer_idx].mlp.experts, buf.moe_in, buf.router_indices, buf.router_scores,
            residual=buf.residual.view(buf.moe_in.shape), out=buf.hidden.view(buf.moe_in.shape),
        )

    def _offloaded_layer_fn(self, attn_router_fn: Callable, experts_fn: Callable, layer_idx: int):
        """Run one offloaded layer: attention, router, offloading and experts."""
        attn_router_fn(layer_idx)
        self._router_fn(layer_idx)
        self._offload_fn(layer_idx)
        experts_fn(layer_idx)
