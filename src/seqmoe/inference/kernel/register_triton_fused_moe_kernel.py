"""vLLM's fused MoE as `experts_implementation="triton_fused_moe_kernel"`.

Call `register_triton_fused_moe_kernel()` once before loading a model with this implementation. The
experts then run on vLLM's `fused_experts` Triton kernel. The implementation supports unquantized
and block-FP8 checkpoints.

Tuned configs are looked up by the number of experts E first, then by the kernel shape, see
`try_get_optimal_moe_config_e_or_shape`.
"""

import functools
import json
import logging
import os

import torch
from transformers.integrations.finegrained_fp8 import ALL_FP8_EXPERTS_FUNCTIONS
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

import vllm.model_executor.layers.fused_moe.fused_moe as vllm_fused_moe
from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.platforms import current_platform

logger = logging.getLogger(__name__)

# Largest E supported by vLLM's `moe_align_block_size` kernel. With offloading, E is the number of
# slots, which is usually larger.
MAX_ALIGN_EXPERTS = 992


def triton_fused_experts_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Experts function for unquantized experts with a gated SiLU activation.

    `self` is the experts module, whose `gate_up_proj` [E, 2I, H] and `down_proj` [E, H, I] are the
    weights w1 and w2 of vLLM. With offloading, E is the number of slots and the indices are slot
    ids.
    """
    orig_dtype = hidden_states.dtype
    with torch.cuda.device(hidden_states.device):
        out = fused_experts(
            hidden_states,
            self.gate_up_proj,
            self.down_proj,
            top_k_weights.to(hidden_states.dtype),
            top_k_index.to(torch.int32),
            activation=MoEActivation.SILU,
            global_num_experts=self.num_experts,
        )
    return out.to(orig_dtype)


def _fp8_quant_config(experts: torch.nn.Module):
    """Return the vLLM quantization config of an `FP8Experts`, cached for its scale tensors."""
    w1_scale, w2_scale = experts.gate_up_proj_scale_inv, experts.down_proj_scale_inv
    cached = getattr(experts, "_seqmoe_quant_config", None)
    if cached is None or cached[0] is not w1_scale or cached[1] is not w2_scale:
        # Not an assert, which PYTHONOPTIMIZE=1 would disable.
        if experts.activation_scheme != "dynamic" or experts.block_size is None:
            raise NotImplementedError(
                "triton_fused_moe_kernel supports block-wise FP8 with dynamic activation "
                f"quantization, got activation_scheme={experts.activation_scheme!r}, "
                f"block_size={experts.block_size}"
            )
        quant_config = fp8_w8a8_moe_quant_config(
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            block_shape=list(experts.block_size),
        )
        cached = experts._seqmoe_quant_config = (w1_scale, w2_scale, quant_config)
    return cached[2]


def triton_fused_experts_fp8_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Experts function for block-FP8 experts with dynamic activation quantization.

    `self` is an `FP8Experts` module. With offloading, its scales are views of the slot tables of
    `ResidentExpertParams`, which are indexed by slot like the weights.
    """
    quant_config = _fp8_quant_config(self)
    orig_dtype = hidden_states.dtype
    with torch.cuda.device(hidden_states.device):
        out = fused_experts(
            hidden_states,
            self.gate_up_proj,
            self.down_proj,
            top_k_weights.to(hidden_states.dtype),
            top_k_index.to(torch.int32),
            activation=MoEActivation.SILU,
            global_num_experts=self.num_experts,
            quant_config=quant_config,
        )
    return out.to(orig_dtype)


def shape_config_file_name(
    N: int, K: int, topk: int, dtype: str | None, block_shape: list[int] | None = None
) -> str:
    """Return the file name of a tuned config keyed on the kernel shape (N, K, topk).

    Unlike a file keyed on E, a single such file serves every number of slots.
    """
    device_name = current_platform.get_device_name().replace(" ", "_")
    dtype_selector = "" if not dtype else f",dtype={dtype}"
    block_selector = (
        "" if not block_shape or not all(block_shape) else f",block_shape={block_shape}"
    ).replace(" ", "")
    return f"N={N},K={K},topk={topk},device_name={device_name}{dtype_selector}{block_selector}.json"


@functools.lru_cache
def _load_tuned_json(path: str) -> dict | None:
    """Load a tuned config file as a dict from the number of tokens to the config, if it exists."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        tuned = json.load(f)
    tuned.pop("triton_version", None)
    logger.info("Using tuned MoE config from %s", path)
    return {int(m): cfg for m, cfg in tuned.items()}


@functools.lru_cache
def _has_e_keyed_config(E: int, N: int, dtype: str | None, block_n: int, block_k: int,
                        folder: str | None) -> bool:
    """Return whether vLLM's `get_moe_configs` would find a config file keyed on E."""
    block_shape = [block_n, block_k] if block_n and block_k else None
    name = vllm_fused_moe.get_config_file_name(E, N, dtype, block_shape)
    bundled = os.path.join(os.path.dirname(os.path.realpath(vllm_fused_moe.__file__)), "configs")
    return any(os.path.exists(os.path.join(d, name)) for d in (folder, bundled) if d)


@functools.lru_cache
def _warn_default_config(name: str):
    """Warn, once per config, that no tuned config is available."""
    logger.warning(
        "no tuned MoE config keyed on E or on shape (%s); using vLLM's default, "
        "which may be slower. Tune with benchmarks/kernels/tune_fused_moe.py.", name
    )


def try_get_optimal_moe_config_e_or_shape(
    w1_shape: tuple[int, ...],
    w2_shape: tuple[int, ...],
    top_k: int,
    dtype: str | None,
    M: int,
    block_shape: list[int] | None = None,
) -> dict[str, int]:
    """Drop-in replacement for vLLM's `try_get_optimal_moe_config`.

    It tries a tuned config keyed on E, then one keyed on the kernel shape (see
    `shape_config_file_name`), and falls back to vLLM's default config.
    """
    from vllm.model_executor.layers.fused_moe import get_config

    override = get_config()
    if override:
        return override

    E, _, N = w2_shape
    if dtype == "int4_w4a16":
        N = N * 2
    K = w1_shape[2]
    block_n = block_shape[0] if block_shape else 0
    block_k = block_shape[1] if block_shape else 0
    folder = os.environ.get("VLLM_TUNED_CONFIG_FOLDER")

    configs = None
    if _has_e_keyed_config(E, N, dtype, block_n, block_k, folder):
        configs = vllm_fused_moe.get_moe_configs(E, N, dtype, block_n, block_k)
    if not configs and folder:
        shape_block = [block_n, block_k] if block_n and block_k else None
        configs = _load_tuned_json(
            os.path.join(folder, shape_config_file_name(N, K, top_k, dtype, shape_block))
        )
    if configs:
        return configs[min(configs, key=lambda m: abs(m - M))]
    _warn_default_config(shape_config_file_name(N, K, top_k, dtype, block_shape))
    return vllm_fused_moe.get_default_config(M, E, N, K, top_k, dtype, block_shape)


_orig_moe_align_block_size = vllm_fused_moe.moe_align_block_size


def moe_align_block_size_compact(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
    ignore_invalid_experts: bool = False,
):
    """Drop-in replacement for vLLM's `moe_align_block_size` that supports larger slot pools.

    For more than `MAX_ALIGN_EXPERTS` slots, the alignment runs over the slots used by this call
    only, and the resulting expert ids are mapped back to slot ids.
    """
    if num_experts <= MAX_ALIGN_EXPERTS or expert_map is not None:
        return _orig_moe_align_block_size(
            topk_ids, block_size, num_experts, expert_map,
            pad_sorted_ids, ignore_invalid_experts,
        )

    slot_ids, local_ids = torch.unique(topk_ids, return_inverse=True)
    num_local = slot_ids.numel()

    sorted_token_ids, local_expert_ids, num_tokens_post_padded = _orig_moe_align_block_size(
        local_ids.view_as(topk_ids).to(torch.int32), block_size, num_local, None,
        pad_sorted_ids, ignore_invalid_experts,
    )

    # Entries beyond `num_tokens_post_padded` are uninitialized, so clamp them to stay in bounds.
    expert_ids = slot_ids.to(local_expert_ids.dtype)[
        local_expert_ids.clamp_(0, num_local - 1)
    ]
    return sorted_token_ids, expert_ids, num_tokens_post_padded


_REGISTERED = False


def register_triton_fused_moe_kernel():
    """Register `triton_fused_moe_kernel` with transformers. Idempotent."""
    global _REGISTERED
    if _REGISTERED:
        return
    ALL_EXPERTS_FUNCTIONS.register("triton_fused_moe_kernel", triton_fused_experts_forward)
    ALL_FP8_EXPERTS_FUNCTIONS.register("triton_fused_moe_kernel", triton_fused_experts_fp8_forward)
    # vLLM looks up these module globals at call time, so rebinding them is sufficient.
    vllm_fused_moe.moe_align_block_size = moe_align_block_size_compact
    vllm_fused_moe.try_get_optimal_moe_config = try_get_optimal_moe_config_e_or_shape
    _REGISTERED = True
