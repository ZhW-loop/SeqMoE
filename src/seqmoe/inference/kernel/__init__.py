"""Custom kernels for SeqMoE inference.

Importing this package points vLLM to the tuned kernel configs in `configs/`. The kernels take
effect only after a call of the corresponding `register_*` function.
"""

import os
from pathlib import Path

from .register_triton_fused_moe_kernel import register_triton_fused_moe_kernel
from .register_fa2_static_kv_attention import register_fa2_static_kv_attention
from .register_fp8_linear_kernel import register_fp8_linear_kernel
from .register_fused_fp8_qkv import register_fused_fp8_qkv
from .register_fused_bf16_qkv import register_fused_bf16_qkv
from .register_fused_router_topk import register_fused_router_topk
from .register_fused_topk_softmax import sparse_k_softmax, softmax_topk
from .register_mxfp4_experts import register_mxfp4_experts
from .register_mxfp4_splitk_moe_kernel import register_mxfp4_splitk_moe_kernel

# Tuned configs shipped with the package. An externally set value takes precedence.
KERNEL_CONFIG_DIR = Path(__file__).resolve().parent / "configs"
os.environ.setdefault("VLLM_TUNED_CONFIG_FOLDER", str(KERNEL_CONFIG_DIR))

# Keep the FP8 activation scales in fp32 instead of rounding them to powers of two (UE8M0), which
# only DeepGEMM requires. This must be set before the first forward pass. An externally set value
# takes precedence.
os.environ.setdefault("VLLM_USE_DEEP_GEMM_E8M0", "0")

__all__ = [
    "register_triton_fused_moe_kernel",
    "register_fa2_static_kv_attention",
    "register_fp8_linear_kernel",
    "register_fused_fp8_qkv",
    "register_fused_bf16_qkv",
    "register_fused_router_topk",
    "sparse_k_softmax",
    "softmax_topk",
    "register_mxfp4_experts",
    "register_mxfp4_splitk_moe_kernel",
]
