"""Top-k and softmax of the predictors, using vLLM's fused `topk_softmax` kernel.

  * `sparse_k_softmax`: softmax over the top-k values of each row.
  * `softmax_topk`: top-k values and indices of the full softmax.

Both match their torch equivalents up to rounding and the order of ties.
"""

import torch
from vllm.model_executor.layers.fused_moe import fused_topk


def sparse_k_softmax(x: torch.Tensor, k: int) -> torch.Tensor:
    """Apply softmax to the top-k values of the last dimension and set the rest to zero.

    This is equivalent to setting all other values to -inf before the softmax. The result has the
    shape and dtype of `x`.
    """
    x2d = x.reshape(-1, x.shape[-1])
    weights, indices, _ = fused_topk(x2d, x2d, k, True, indices_type=torch.int64)
    return torch.zeros_like(x2d).scatter_(-1, indices, weights.to(x2d.dtype)).view(x.shape)


def softmax_topk(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `torch.softmax(x, -1).topk(k, -1)` for a 2-D `x`.

    Returns:
        The fp32 values and int64 indices, in descending order of the values.
    """
    weights, indices, _ = fused_topk(x, x, k, False, indices_type=torch.int64)
    return weights, indices
