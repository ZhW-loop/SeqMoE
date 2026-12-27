"""Fused top-k softmax of the predictors and the routers."""

import pytest
import torch
from transformers import GptOssConfig, Qwen3MoeConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssTopKRouter
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter

from seqmoe.inference.kernel import register_fused_router_topk, softmax_topk, sparse_k_softmax

from .conftest import randn

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("seed")]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sparse_k_softmax(dtype):
    x = randn(2, 3, 4, 128, dtype=torch.float32)
    masked = x.masked_fill(x < x.topk(12, dim=-1).values[..., -1:], float("-inf"))
    result = sparse_k_softmax(x.to(dtype), 12)

    assert result.dtype == dtype
    if dtype == torch.float32:      # BF16 rounding creates ties, which may be broken differently
        torch.testing.assert_close(result, masked.softmax(-1))
    assert ((result > 0).sum(-1) == 12).all()
    torch.testing.assert_close(result.float().sum(-1), torch.ones(2, 3, 4, device="cuda"), atol=1e-2, rtol=0)


def test_softmax_topk():
    x = randn(24, 128, dtype=torch.float32)
    values, indices = softmax_topk(x, 16)
    expected = x.softmax(-1).topk(16, dim=-1)

    torch.testing.assert_close(values, expected.values)
    assert torch.equal(indices, expected.indices)


def qwen3_router():
    config = Qwen3MoeConfig(hidden_size=64, num_experts=32, num_experts_per_tok=4, norm_topk_prob=True)
    return Qwen3MoeTopKRouter(config)


def gpt_oss_router():
    return GptOssTopKRouter(GptOssConfig(hidden_size=64, num_local_experts=32, num_experts_per_tok=4))


@pytest.mark.parametrize("make_router", [qwen3_router, gpt_oss_router])
@pytest.mark.parametrize("tokens", [1, 50])
def test_fused_router(make_router, tokens):
    router = make_router().cuda()
    with torch.no_grad():
        for param in router.parameters():
            param.normal_()
        x = randn(tokens, 64, dtype=torch.float32)
        logits, scores, indices = router(x)

        model = torch.nn.Sequential(router)
        assert register_fused_router_topk(model) == 1
        assert register_fused_router_topk(model) == 0     # idempotent
        fused_logits, fused_scores, fused_indices = router(x)

    # The order of the experts may differ, so compare the weight of every expert.
    def dense(scores, indices):
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(-1, indices, scores.float())

    assert torch.equal(fused_logits, logits)
    assert fused_indices.dtype == torch.int64
    torch.testing.assert_close(dense(fused_scores, fused_indices), dense(scores, indices))


def test_other_modules_are_left_unchanged():
    assert register_fused_router_topk(torch.nn.Linear(2, 2)) == 0
