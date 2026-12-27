"""Kernels for block-FP8 linear layers.

These are the `FP8Linear` modules of transformers, used by the attention projections of FP8
checkpoints. `register_fp8_linear_kernel(model, device)` replaces their forward method with two
kernels that need neither DeepGEMM nor a kernel from the Hugging Face Hub. For M input rows and an
[N, K] weight, these are:

  * Small M (decode): a split-K W8A16 GEMV, which keeps the activation in BF16. It is used as long
    as M * N * K does not exceed `_GEMV_BUDGET`.
  * Large M (prefill): vLLM's block-FP8 W8A8 GEMM, which quantizes the activation in groups of 128
    values per token. It uses CUTLASS on SM90 or newer and vLLM's Triton kernel on SM89. Older GPUs
    are not supported.
"""

import functools
import json
import logging
import os

import torch
import triton
import triton.language as tl
from torch import nn

logger = logging.getLogger(__name__)

_QUANT_BLOCK = 128
# Number of output columns per GEMV program, which uses a single warp.
_BLOCK_N = 16
# Target number of thread blocks, which determines the number of K splits.
_CTA_TARGET = 1536
# Largest M * N * K handled by the GEMV, by GEMM backend.
_GEMV_BUDGET = {"cutlass": 1 << 25, "triton": 1 << 27}


# ── Decode: split-K W8A16 GEMV ───────────────────────────────────────────────────

@triton.jit
def _splitk_gemv_kernel(
    a_ptr, w_ptr, sb_ptr, part_ptr,
    N, K, n_kb, kb_per,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_sbn, stride_sbk,
    stride_pm, stride_pk, stride_pn,
    BLOCK_N: tl.constexpr,
):
    """Compute the partial dot products of one row over `kb_per` K blocks of width 128.

    Each program handles BLOCK_N output columns. K must be a multiple of 128.
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    # Scale row of each output column.
    sn = offs_n // 128

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for i in range(kb_per):
        kb = pid_k * kb_per + i
        if kb < n_kb:
            offs_k = kb * 128 + tl.arange(0, 128)
            k_mask = offs_k < K
            a = tl.load(a_ptr + pid_m * stride_am + offs_k * stride_ak,
                        mask=k_mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                        mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            sc = tl.load(sb_ptr + sn * stride_sbn + kb * stride_sbk,
                         mask=n_mask, other=0.0).to(tl.float32)
            # Apply the scale once per K block.
            acc += tl.sum(w * a[None, :], axis=1) * sc

    tl.store(part_ptr + pid_m * stride_pm + pid_k * stride_pk + offs_n * stride_pn,
             acc, mask=n_mask)


@triton.jit
def _splitk_reduce_kernel(
    part_ptr, out_ptr, N,
    stride_pm, stride_pk, stride_pn,
    stride_om, stride_on,
    SPLIT_K: tl.constexpr, BLOCK: tl.constexpr,
):
    """Sum the `SPLIT_K` partial results in a fixed order."""
    pid_m = tl.program_id(1)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(part_ptr + pid_m * stride_pm + k * stride_pk + offs * stride_pn,
                       mask=mask, other=0.0)
    tl.store(out_ptr + pid_m * stride_om + offs * stride_on,
             acc.to(out_ptr.dtype.element_ty), mask=mask)


def _split_k_for(n_tiles: int, n_kb: int) -> int:
    """Choose the number of K splits for `n_tiles` column tiles and `n_kb` K blocks.

    The result is large enough to fill the GPU, at most `n_kb`, and rounded down to a power of two.
    It depends only on the shape, which keeps the results deterministic.
    """
    split_k = max(1, min(_CTA_TARGET // max(n_tiles, 1), n_kb))
    return 1 << (split_k.bit_length() - 1)


@torch.library.custom_op("seqmoe::block_fp8_gemv", mutates_args=())
def block_fp8_gemv(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """Compute `x @ dequant(weight).T` for a 128x128 block-FP8 weight without quantizing `x`.

    Args:
        x: BF16 or FP16 activation of shape [M, K].
        weight: e4m3 weight of shape [N, K].
        weight_scale: Block scales of shape [N/128, K/128].

    Returns:
        The product of shape [M, N], in the dtype of `x`.
    """
    M, K = x.shape
    N = weight.shape[0]
    n_kb = K // _QUANT_BLOCK
    n_tiles = triton.cdiv(N, _BLOCK_N)
    split_k = _split_k_for(n_tiles, n_kb)
    kb_per = triton.cdiv(n_kb, split_k)

    with torch.cuda.device(x.device):
        part = torch.empty((M, split_k, N), dtype=torch.float32, device=x.device)
        _splitk_gemv_kernel[(n_tiles, split_k, M)](
            x, weight, weight_scale, part,
            N, K, n_kb, kb_per,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            weight_scale.stride(0), weight_scale.stride(1),
            part.stride(0), part.stride(1), part.stride(2),
            BLOCK_N=_BLOCK_N,
            num_warps=1,
        )
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        _splitk_reduce_kernel[(triton.cdiv(N, 256), M)](
            part, out, N,
            part.stride(0), part.stride(1), part.stride(2),
            out.stride(0), out.stride(1),
            SPLIT_K=split_k, BLOCK=256,
            num_warps=2,
        )
    return out


@block_fp8_gemv.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


# ── Prefill: vLLM block-FP8 W8A8 GEMM ────────────────────────────────────────────

@functools.lru_cache
def gemm_backend(device_index: int) -> str:
    """Return "cutlass" if vLLM has a CUTLASS block-FP8 GEMM for the device, else "triton"."""
    from vllm import _custom_ops as ops

    major, minor = torch.cuda.get_device_capability(device_index)
    capability = major * 10 + minor
    if capability < 89:
        raise RuntimeError(
            f"block-FP8 linears need FP8 tensor cores (SM89 or newer); "
            f"{torch.cuda.get_device_name(device_index)} is SM{capability}"
        )
    return "cutlass" if ops.cutlass_scaled_mm_supports_block_fp8(capability) else "triton"


@torch.library.custom_op("seqmoe::block_fp8_linear", mutates_args=())
def block_fp8_linear(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """Compute `x @ dequant(weight).T` for a 128x128 block-FP8 weight, quantizing `x` to FP8.

    The activation is quantized in groups of 128 values per token.

    Args:
        x: BF16 or FP16 activation of shape [M, K].
        weight: e4m3 weight of shape [N, K].
        weight_scale: fp32 block scales of shape [N/128, K/128].

    Returns:
        The product of shape [M, N], in the dtype of `x`.
    """
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8, w8a8_triton_block_scaled_mm,
    )

    with torch.cuda.device(x.device):
        if gemm_backend(x.device.index) == "cutlass":
            q, q_scale = per_token_group_quant_fp8(
                x, _QUANT_BLOCK, column_major_scales=True, use_ue8m0=False)
            return ops.cutlass_scaled_mm(
                q, weight.t(), scale_a=q_scale, scale_b=weight_scale.t(), out_dtype=x.dtype)
        q, q_scale = per_token_group_quant_fp8(x, _QUANT_BLOCK, use_ue8m0=False)
        return w8a8_triton_block_scaled_mm(
            q, weight, q_scale, weight_scale, [_QUANT_BLOCK, _QUANT_BLOCK], output_dtype=x.dtype)


@block_fp8_linear.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


@functools.lru_cache
def _tuned_triton_configs(N: int, K: int, block_n: int, block_k: int, folder: str):
    """Load a tuned config of vLLM's Triton block-FP8 GEMM from `folder`, or None if missing."""
    from vllm.platforms import current_platform

    device_name = current_platform.get_device_name().replace(" ", "_")
    name = f"N={N},K={K},device_name={device_name},dtype=fp8_w8a8,block_shape=[{block_n},{block_k}].json"
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        logger.info("Using tuned W8A8 block-FP8 config from %s", path)
        return {int(m): cfg for m, cfg in json.load(f).items()}


# ── Registration ────────────────────────────────────────────────────────────────

_REGISTERED = False


def _block_fp8_forward(self, input: torch.Tensor) -> torch.Tensor:
    """Run the kernels above for registered linears, and the original forward for others."""
    if not getattr(self, "_seqmoe_block_fp8", False) or input.dtype not in (torch.bfloat16, torch.float16):
        return self._seqmoe_orig_forward(input)
    x2d = input.reshape(-1, input.shape[-1])
    if x2d.shape[0] <= self._seqmoe_gemv_max_rows:
        out = torch.ops.seqmoe.block_fp8_gemv(x2d, self.weight, self.weight_scale_inv)
    else:
        out = torch.ops.seqmoe.block_fp8_linear(x2d, self.weight, self.weight_scale_inv)
    if self.bias is not None:
        out = out + self.bias
    return out.reshape(*input.shape[:-1], out.shape[-1])


def _patch_fp8_linear():
    """Replace `FP8Linear.forward` and extend vLLM's lookup of tuned configs. Idempotent."""
    global _REGISTERED
    if _REGISTERED:
        return
    from transformers.integrations.finegrained_fp8 import FP8Linear
    import vllm.model_executor.layers.quantization.utils.fp8_utils as fp8_utils

    FP8Linear._seqmoe_orig_forward = FP8Linear.forward
    FP8Linear.forward = _block_fp8_forward

    # `w8a8_triton_block_scaled_mm` looks up this module global at call time. The replacement checks
    # VLLM_TUNED_CONFIG_FOLDER first.
    orig_get_configs = fp8_utils.get_w8a8_block_fp8_configs

    def get_w8a8_block_fp8_configs(N: int, K: int, block_n: int, block_k: int):
        folder = os.environ.get("VLLM_TUNED_CONFIG_FOLDER")
        tuned = _tuned_triton_configs(N, K, block_n, block_k, folder) if folder else None
        return tuned if tuned is not None else orig_get_configs(N, K, block_n, block_k)

    fp8_utils.get_w8a8_block_fp8_configs = get_w8a8_block_fp8_configs
    _REGISTERED = True


def _ineligible(module) -> str | None:
    """Return why an `FP8Linear` cannot use the kernels above, or None if it can."""
    weight, scale = module.weight, module.weight_scale_inv
    if weight.dtype != torch.float8_e4m3fn or weight.dim() != 2:
        return f"weight is {weight.dtype} {tuple(weight.shape)}, not 2-D e4m3"
    if module.block_size is None or tuple(module.block_size) != (_QUANT_BLOCK, _QUANT_BLOCK):
        return f"block_size {module.block_size}, not 128x128"
    if module.activation_scheme != "dynamic":
        return f"activation_scheme {module.activation_scheme!r}, not dynamic"
    N, K = weight.shape
    # Both dimensions must consist of whole blocks.
    if N % _QUANT_BLOCK or K % _QUANT_BLOCK:
        return f"weight {N}x{K} is not a multiple of 128 on both axes"
    if tuple(scale.shape) != (N // _QUANT_BLOCK, K // _QUANT_BLOCK):
        return f"weight_scale_inv is {tuple(scale.shape)}, expected {(N // 128, K // 128)}"
    if not scale.dtype.is_floating_point or scale.element_size() < 2:
        return f"weight_scale_inv is {scale.dtype}, not a float scale"
    return None


@torch.no_grad()
def register_fp8_linear_kernel(model: nn.Module, device) -> int:
    """Route every eligible `FP8Linear` of `model` to the kernels above. Idempotent.

    This must be called after the QKV fusion and before the first forward pass. It converts the
    block scales to contiguous fp32 tensors.

    Args:
        model: The model to modify in place.
        device: The device the model will run on, which determines the GEMM backend.

    Returns:
        The number of registered linears, 0 for a BF16 checkpoint.
    """
    _patch_fp8_linear()
    from transformers.integrations.finegrained_fp8 import FP8Linear

    linears = [(name, m) for name, m in model.named_modules() if isinstance(m, FP8Linear)]
    if not linears:
        return 0
    device = torch.device(device)
    backend = gemm_backend(device.index if device.index is not None else torch.cuda.current_device())

    n, shapes = 0, {}
    for name, module in linears:
        reason = _ineligible(module)
        if reason is not None:
            logger.warning("FP8 linear %s keeps transformers' kernel (may fetch it from the "
                           "HF Hub): %s", name, reason)
            continue
        scale = module.weight_scale_inv
        if scale.dtype != torch.float32 or not scale.is_contiguous():
            module.weight_scale_inv = nn.Parameter(
                scale.to(torch.float32).contiguous(), requires_grad=False)
        N, K = module.weight.shape
        module._seqmoe_gemv_max_rows = _GEMV_BUDGET[backend] // (N * K)
        module._seqmoe_block_fp8 = True
        n += 1
        shapes[(N, K)] = shapes.get((N, K), 0) + 1

    logger.info(
        "block-FP8 linears: %d on split-K GEMV (decode) + %s GEMM (prefill): %s", n, backend,
        ", ".join(f"{N}x{K} x{c}" for (N, K), c in sorted(shapes.items())),
    )
    return n
