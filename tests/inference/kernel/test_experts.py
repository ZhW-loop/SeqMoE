"""Kernels of the experts: BF16, block-FP8 and MXFP4."""
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import vllm.model_executor.layers.fused_moe.fused_moe as vllm_fused_moe
from transformers import GptOssConfig

from seqmoe.inference.kernel import register_triton_fused_moe_kernel
from seqmoe.inference.kernel.register_mxfp4_experts import Mxfp4SplitKExperts
from seqmoe.inference.kernel.register_mxfp4_splitk_moe_kernel import mxfp4_splitk_experts_forward
from seqmoe.inference.kernel.register_triton_fused_moe_kernel import (
    MAX_ALIGN_EXPERTS, shape_config_file_name, triton_fused_experts_forward, triton_fused_experts_fp8_forward)

from ...helpers.checkpoints import dequantize_block_fp8, dequantize_mxfp4, quantize_block_fp8, random_mxfp4
from .conftest import assert_close, random_routes, randn

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("seed")]


@pytest.fixture(autouse=True, scope="module")
def registered():
    if torch.cuda.is_available():
        register_triton_fused_moe_kernel()


def reference_moe(x, gate_up, down, indices, weights, activation) -> torch.Tensor:
    """Run the experts one (token, expert) pair at a time in fp32."""
    out = torch.zeros(x.shape[0], down.shape[1], device=x.device)
    for token in range(x.shape[0]):
        for expert, weight in zip(indices[token].tolist(), weights[token].float()):
            hidden = activation(gate_up[expert].float() @ x[token].float())
            out[token] += weight * (down[expert].float() @ hidden)
    return out


def silu_gate(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


@pytest.mark.parametrize("experts", [16, MAX_ALIGN_EXPERTS + 100])
@pytest.mark.parametrize("tokens", [1, 40])
def test_fused_moe(experts, tokens):
    H, I = 128, 64
    module = SimpleNamespace(gate_up_proj=randn(experts, 2 * I, H), down_proj=randn(experts, H, I), num_experts=experts)
    x = randn(tokens, H)
    indices, weights = random_routes(tokens, experts, 4)
    expected = reference_moe(x, module.gate_up_proj, module.down_proj, indices, weights, silu_gate)

    assert_close(triton_fused_experts_forward(module, x, indices, weights), expected, 5e-2)


def fp8_experts(experts, H, I):
    """Return a block-FP8 experts module and its dequantized weights."""
    def quantize(N, K):
        parts = [quantize_block_fp8(randn(N, K, dtype=torch.float32)) for _ in range(experts)]
        weight, scale = (torch.stack(t) for t in zip(*parts))
        return weight, scale.float(), torch.stack([dequantize_block_fp8(w, s) for w, s in parts])

    gate_up, gate_up_scale, gate_up_reference = quantize(2 * I, H)
    down, down_scale, down_reference = quantize(H, I)
    module = SimpleNamespace(
        gate_up_proj=gate_up, gate_up_proj_scale_inv=gate_up_scale, down_proj=down, down_proj_scale_inv=down_scale,
        num_experts=experts, activation_scheme="dynamic", block_size=(128, 128))
    return module, gate_up_reference, down_reference


@pytest.mark.parametrize("tokens", [1, 40])
def test_fused_moe_fp8(tokens):
    module, gate_up, down = fp8_experts(8, 512, 256)
    x = randn(tokens, 512)
    indices, weights = random_routes(tokens, 8, 2)
    expected = reference_moe(x, gate_up, down, indices, weights, silu_gate)

    # Both activations are quantized to FP8 too, which costs accuracy.
    assert_close(triton_fused_experts_fp8_forward(module, x, indices, weights), expected, 0.4)


def test_fp8_experts_need_block_scales():
    module, *_ = fp8_experts(2, 128, 128)
    module.block_size = None
    with pytest.raises(NotImplementedError, match="block-wise FP8"):
        triton_fused_experts_fp8_forward(module, randn(1, 128), *random_routes(1, 2, 1))


def test_tuned_config_lookup(tmp_path, monkeypatch):
    """A config keyed on the number of experts takes precedence over one keyed on the kernel shape."""
    N, K, top_k = 72, 136, 3        # a shape without a config in vLLM
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tmp_path))

    def lookup(E, M):
        return vllm_fused_moe.try_get_optimal_moe_config((E, 2 * N, K), (E, K, N), top_k, None, M)

    (tmp_path / shape_config_file_name(N, K, top_k, None)).write_text(
        json.dumps({"triton_version": "x", "1": {"name": "shape-1"}, "100": {"name": "shape-100"}}))
    (tmp_path / vllm_fused_moe.get_config_file_name(777, N, None)).write_text(json.dumps({"1": {"name": "experts"}}))

    assert lookup(500, 1) == {"name": "shape-1"}
    assert lookup(500, 90) == {"name": "shape-100"}      # the nearest number of tokens
    assert lookup(777, 1) == {"name": "experts"}


# ── MXFP4 ────────────────────────────────────────────────────────────────────

EXPERTS, H, I = 6, 128, 192


def swiglu(x: torch.Tensor, alpha: float = 1.702, limit: float = 7.0) -> torch.Tensor:
    """The clamped SwiGLU activation of GPT-OSS on interleaved (gate, up) values."""
    gate, up = x[..., ::2].clamp(max=limit), x[..., 1::2].clamp(-limit, limit)
    return gate * torch.sigmoid(alpha * gate) * (up + 1)


@pytest.fixture
def mxfp4():
    """A module with random MXFP4 weights, and an fp32 reference of its output."""
    config = GptOssConfig(hidden_size=H, intermediate_size=I, num_local_experts=EXPERTS)
    module = Mxfp4SplitKExperts(config)
    weights, biases = {}, {}
    for proj, N, K in (("gate_up_proj", 2 * I, H), ("down_proj", H, I)):
        blocks, scales = random_mxfp4(EXPERTS, N, K)
        getattr(module, f"{proj}_blocks").data.copy_(blocks)
        getattr(module, f"{proj}_scales").data.copy_(scales)
        bias = getattr(module, f"{proj}_bias").data.normal_(std=0.1)
        weights[proj], biases[proj] = dequantize_mxfp4(blocks, scales).cuda(), bias.float().cuda()
    module.to_splitk_layout("cuda")

    def reference(x, indices, route_weights):
        out = torch.zeros_like(x, dtype=torch.float32)
        for token in range(x.shape[0]):
            for e, weight in zip(indices[token].tolist(), route_weights[token].float()):
                hidden = swiglu(weights["gate_up_proj"][e] @ x[token].float() + biases["gate_up_proj"][e])
                out[token] += weight * (weights["down_proj"][e] @ hidden + biases["down_proj"][e])
        return out

    return module, reference


@pytest.mark.parametrize("tokens", [1, 16, 17, 100])      # the kernel changes above 16 tokens
def test_mxfp4_experts(mxfp4, tokens):
    module, reference = mxfp4
    x = randn(tokens, H)
    indices, weights = random_routes(tokens, EXPERTS, 2)

    result = mxfp4_splitk_experts_forward(module, x, indices, weights)
    assert_close(result, reference(x, indices, weights), 5e-2)


@pytest.mark.parametrize("tokens", [1, 40])
def test_mxfp4_experts_in_slots(mxfp4, tokens):
    """With offloading, the blocks are indexed by slot, but the scales and biases by expert."""
    module, reference = mxfp4
    x = randn(tokens, H)
    indices, weights = random_routes(tokens, EXPERTS, 2)
    expected = reference(x, indices, weights)

    slot_to_expert = torch.tensor([-1, 4, 0, 5, -1, 2, 1, 3], dtype=torch.int32, device="cuda")
    for proj in ("gate_up_proj", "down_proj"):
        blocks = getattr(module, f"{proj}_blocks")
        slots = blocks[slot_to_expert.clamp(min=0).long()]
        setattr(module, f"{proj}_blocks", torch.nn.Parameter(slots, requires_grad=False))
    module.slot_to_expert = slot_to_expert
    expert_to_slot = torch.tensor([2, 6, 5, 7, 1, 3], device="cuda")

    assert_close(mxfp4_splitk_experts_forward(module, x, expert_to_slot[indices], weights), expected, 5e-2)


@pytest.mark.parametrize("tokens", [1, 40])
def test_mxfp4_residual_and_output_buffer(mxfp4, tokens):
    module, _ = mxfp4
    x, residual, out = randn(tokens, H), randn(tokens, H), torch.empty(tokens, H, dtype=torch.bfloat16, device="cuda")
    indices, weights = random_routes(tokens, EXPERTS, 2)
    expected = residual.float() + mxfp4_splitk_experts_forward(module, x, indices, weights).float()

    mxfp4_splitk_experts_forward(module, x, indices, weights, residual=residual, out=out)
    assert_close(out, expected, 2e-2)


def test_mxfp4_layout_is_required():
    module = Mxfp4SplitKExperts(GptOssConfig(hidden_size=64, intermediate_size=64, num_local_experts=2))
    with pytest.raises(RuntimeError, match="to_splitk_layout"):
        module(torch.zeros(1, 64))
    with pytest.raises(ValueError, match="multiples of 64"):
        Mxfp4SplitKExperts(GptOssConfig(hidden_size=96, intermediate_size=64, num_local_experts=2))
