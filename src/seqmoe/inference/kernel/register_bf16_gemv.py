"""BF16 matrix-vector product for linear layers applied to a single token.

The result equals that of `F.linear` up to rounding: products are accumulated in fp32 and rounded
once to BF16. The kernel is in `bf16_gemv.cu`.
"""

import os
import threading
from pathlib import Path

import torch

_NATIVE_LOCK = threading.Lock()
_NATIVE_MODULE = None


def _load_native():
    """JIT-compile bf16_gemv.cu, cached in TORCH_EXTENSIONS_DIR.

    Set SEQMOE_EXT_VERBOSE=1 to print the build log.
    """
    global _NATIVE_MODULE
    with _NATIVE_LOCK:
        if _NATIVE_MODULE is None:
            from torch.utils.cpp_extension import load
            _NATIVE_MODULE = load(
                name='seqmoe_bf16_gemv',
                sources=[str(Path(__file__).with_name('bf16_gemv.cu'))],
                extra_cflags=['-O3', '-std=c++17'],
                extra_cuda_cflags=['-O3', '-std=c++17'],
                with_cuda=True,
                verbose=bool(os.environ.get('SEQMOE_EXT_VERBOSE')),
            )
    return _NATIVE_MODULE


def bf16_gemv_out(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor):
    """Compute `bf16_gemv` into `out`. `x` and `out` hold one vector each, in any shape."""
    _load_native().bf16_gemv(x, weight, bias, out)


@torch.library.custom_op("seqmoe::bf16_gemv", mutates_args=())
def bf16_gemv(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """Compute `F.linear(x, weight, bias)` for an `x` of shape [..., K] that holds a single vector.

    K must be a multiple of 8.
    """
    out = x.new_empty((*x.shape[:-1], weight.shape[0]))
    bf16_gemv_out(x, weight, bias, out)
    return out


@bf16_gemv.register_fake
def _bf16_gemv_fake(x, weight, bias):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))
