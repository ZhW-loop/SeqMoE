"""Kernels of the linear layers: the BF16 GEMV and the block-FP8 GEMV and GEMM."""
import pytest
import torch
import torch.nn.functional as F
from transformers.integrations.finegrained_fp8 import FP8Linear

from seqmoe.inference.kernel import register_fp8_linear_kernel
from seqmoe.inference.kernel.register_bf16_gemv import bf16_gemv
from seqmoe.inference.kernel.register_fp8_linear_kernel import _split_k_for, block_fp8_gemv, block_fp8_linear
from seqmoe.inference.kernel.register_fused_fp8_qkv import _fused_fp8_qkv

from ...helpers.checkpoints import dequantize_block_fp8, quantize_block_fp8
from .conftest import assert_close, randn

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("seed")]


@pytest.mark.parametrize("N, K", [(512, 256), (100, 2880), (1, 8)])
@pytest.mark.parametrize("has_bias", [False, True])
def test_bf16_gemv(N, K, has_bias):
    x, weight, bias = randn(1, 1, K), randn(N, K), randn(N) if has_bias else None
    result = bf16_gemv(x, weight, bias)

    assert result.dtype == torch.bfloat16
    expected = F.linear(x.float(), weight.float(), bias.float() if has_bias else None)
    assert_close(result, expected, 2e-2)


def fp8_weight(N, K):
    weight, scale = quantize_block_fp8(randn(N, K, dtype=torch.float32))
    return weight, scale.float(), dequantize_block_fp8(weight, scale)


@pytest.mark.parametrize("N, K", [(128, 128), (512, 2048), (640, 384)])
@pytest.mark.parametrize("rows", [1, 5])
def test_block_fp8_gemv(N, K, rows):
    weight, scale, reference = fp8_weight(N, K)
    x = randn(rows, K)
    assert_close(block_fp8_gemv(x, weight, scale), x.float() @ reference.T, 2e-2)


def test_block_fp8_gemm():
    weight, scale, reference = fp8_weight(512, 1024)
    x = randn(300, 1024)
    # The activation is quantized to FP8 too, which costs accuracy.
    assert_close(block_fp8_linear(x, weight, scale), x.float() @ reference.T, 0.2)


@pytest.mark.parametrize("tiles, blocks, expected", [(32, 16, 16), (256, 16, 4), (10000, 16, 1), (1, 1, 1), (1, 6, 4)])
def test_split_k(tiles, blocks, expected):
    assert _split_k_for(tiles, blocks) == expected


def fp8_linear(N, K, block_size=(128, 128)) -> tuple[FP8Linear, torch.Tensor]:
    weight, scale, reference = fp8_weight(N, K)
    linear = FP8Linear(K, N, block_size=block_size, activation_scheme="dynamic").cuda()
    linear.weight = torch.nn.Parameter(weight, requires_grad=False)
    linear.weight_scale_inv = torch.nn.Parameter(scale.to(torch.bfloat16), requires_grad=False)
    return linear, reference


@pytest.mark.parametrize("shape, tol", [((1, 1), 2e-2), ((1, 700), 0.2)])
def test_registered_fp8_linear(shape, tol):
    linear, reference = fp8_linear(256, 512)
    assert register_fp8_linear_kernel(torch.nn.Sequential(linear), "cuda") == 1
    linear._seqmoe_gemv_max_rows = 16       # the budget of this small weight would admit any number of rows

    x = randn(*shape, 512)
    assert_close(linear(x), x.float() @ reference.T, tol)


def test_unsupported_fp8_linears_are_skipped(caplog):
    linear, _ = fp8_linear(256, 512)
    linear.weight = torch.nn.Parameter(linear.weight[:200], requires_grad=False)

    assert register_fp8_linear_kernel(torch.nn.Sequential(linear), "cuda") == 0
    assert "not a multiple of 128" in caplog.text
    assert register_fp8_linear_kernel(torch.nn.Linear(2, 2), "cuda") == 0


def test_fused_fp8_qkv():
    projections = [fp8_linear(N, 512)[0] for N in (512, 256, 256)]
    fused = _fused_fp8_qkv(*projections)
    x = randn(1, 512)
    expected = [block_fp8_gemv(x, p.weight, p.weight_scale_inv.float()) for p in projections]

    assert_close(block_fp8_gemv(x, fused.weight, fused.weight_scale_inv.float()), torch.cat(expected, -1), 1e-2)


def test_fp8_qkv_with_partial_blocks_is_rejected():
    q, k, v = (fp8_linear(256, 512)[0] for _ in range(3))
    k.out_features = 200
    with pytest.raises(ValueError, match="multiple of the FP8 block"):
        _fused_fp8_qkv(q, k, v)
