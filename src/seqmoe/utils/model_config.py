import torch
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeMLP, Qwen3MoeTopKRouter, Qwen3MoeExperts
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP, GptOssTopKRouter
from transformers.integrations.finegrained_fp8 import FP8Experts
from transformers.integrations.mxfp4 import Mxfp4GptOssExperts
import re
from typing import Tuple, Optional


_QWEN3_PATTERN = re.compile(
    r"\.layers\.(?P<layer_id>\d+)"
    r"(?:\.mlp\.experts\.(?P<expert_id>\d+))?"
    r"(?=\.|$)"
)
def Qwen3_idx_parser(name: str) -> Tuple[int, Optional[int]]:
    """Parse the layer index and the expert index (None if absent) from a module name."""
    match = _QWEN3_PATTERN.search(name)
    assert match is not None, f"Invalid name format: {name}"
    layer_id = int(match.group("layer_id"))
    expert_id = int(match.group("expert_id")) if match.group("expert_id") else None
    return layer_id, expert_id

# GPT-OSS uses the same module names.
GptOss_idx_parser = Qwen3_idx_parser


# Per-model settings of the runtime, keyed by the name of the checkpoint directory.
MODEL_CONFIG = {
    "Qwen3-30B-A3B-Thinking-2507":{
        "layer_num": 48,
        "num_experts": 128,
        "num_select_experts": 8,
        "attn_implementation": "fa2_static_kv_attention",
        "experts_implementation": "triton_fused_moe_kernel",
        "dtype": torch.bfloat16,
        "generation_config": {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
        },
        "expert_module": Qwen3MoeMLP,
        "_3d_experts_module": Qwen3MoeExperts,
        # Parameters of the experts module that stay on the device instead of being offloaded.
        "skip_offload_params": (),
        # Whether those parameters are copied into the slots of the active experts (True) or read
        # by the experts kernel through the global expert id (False).
        "resident_params_slot_copy": True,
        "router_module": Qwen3MoeTopKRouter,
        "idx_parser": Qwen3_idx_parser,
        # Marks the end of the reasoning in a reply. It must not be a special token.
        "think_end_token": "</think>",
        # Names of the vLLM reasoning and tool-call parsers used by the API mode.
        "reasoning_parser": "deepseek_r1",
        "tool_parser": "hermes",
    },

    "GPT-OSS-20B":{
        "layer_num": 24,
        "num_experts": 32,
        "num_select_experts": 4,
        "attn_implementation": "eager",
        "dtype": torch.bfloat16,
        "generation_config": {
            'top_p': 1.0,
            'temperature': 1.0,
            'top_k': 0,
        },
    },

    # MXFP4 checkpoint: only the 4-bit blocks are offloaded. The e8m0 scales and the biases stay on
    # the device.
    "GPT-OSS-120B":{
        "layer_num": 36,
        "num_experts": 128,
        "num_select_experts": 4,
        "attn_implementation": "fa2_static_kv_attention",
        "experts_implementation": "mxfp4_splitk_moe_kernel",
        "dtype": torch.bfloat16,
        "generation_config": {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
        },
        "expert_module": GptOssMLP,
        "_3d_experts_module": Mxfp4GptOssExperts,
        "skip_offload_params": (
            "gate_up_proj_scales", "gate_up_proj_bias", "down_proj_scales", "down_proj_bias",
        ),
        "resident_params_slot_copy": False,
        "router_module": GptOssTopKRouter,
        "idx_parser": GptOss_idx_parser,
        # Prompts and replies use the Harmony format (see inference/harmony.py) instead of the chat
        # template and `think_end_token`.
        "chat_format": "harmony",
    },

    "DeepSeek-V4-Flash":{
        "layer_num": 43,
        "num_experts": 256,
        "num_select_experts": 6,
        "attn_implementation": "eager",
        "dtype": 'auto',
        "generation_config": {
            "temperature": 1.0,
            "top_p": 1.0,
        },
    },
}

# Block-FP8 checkpoint: same settings as BF16, except that the experts are `FP8Experts`, whose
# block scales stay on the device.
MODEL_CONFIG["Qwen3-30B-A3B-Thinking-2507-FP8"] = {
    **MODEL_CONFIG["Qwen3-30B-A3B-Thinking-2507"],
    "_3d_experts_module": FP8Experts,
    "skip_offload_params": ("gate_up_proj_scale_inv", "down_proj_scale_inv"),
}