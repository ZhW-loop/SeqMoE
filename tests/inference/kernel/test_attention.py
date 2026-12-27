"""FlashAttention-2 over a static KV cache, and the fused Q/K/V projection of GPT-OSS."""
import pytest
import torch
from transformers import DynamicCache, GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssAttention, GptOssRotaryEmbedding, apply_rotary_pos_emb

from seqmoe.inference.kernel import register_fa2_static_kv_attention, register_fused_bf16_qkv
from seqmoe.inference.kernel.register_fa2_static_kv_attention import fa2_static_kv_attention_forward
from seqmoe.inference.kernel.register_fused_bf16_qkv import rope_kv_update

from .conftest import assert_close, randn

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("seed")]

BATCH, HEADS, KV_HEADS, HEAD_DIM, CACHE_LEN = 2, 4, 2, 128, 64
PROMPT_LEN = 20


def reference_attention(query, key, value, start, end, window=None, sinks=None) -> torch.Tensor:
    """Compute the attention of one head in fp32. The queries occupy the last slots before `end`."""
    q_len = query.shape[0]
    out = torch.zeros_like(query, dtype=torch.float32)
    for i in range(q_len):
        slot = end - q_len + i
        first = start if window is None else max(start, slot - window + 1)
        if slot < start:
            continue                # a padding query outputs zeros
        scores = key[first:slot + 1].float() @ query[i].float() * HEAD_DIM ** -0.5
        if sinks is not None:
            scores = torch.cat([scores, sinks.float().view(1)])
        out[i] = scores.softmax(-1)[:slot + 1 - first] @ value[first:slot + 1].float()
    return out


@pytest.mark.parametrize("q_len", [1, PROMPT_LEN])
@pytest.mark.parametrize("window, has_sinks", [(None, False), (8, False), (None, True), (8, True)])
def test_static_kv_attention(q_len, window, has_sinks):
    query = randn(BATCH, HEADS, q_len, HEAD_DIM)
    # The slots beyond the prompt hold garbage that must not be read.
    key, value = randn(BATCH, KV_HEADS, CACHE_LEN, HEAD_DIM), randn(BATCH, KV_HEADS, CACHE_LEN, HEAD_DIM)
    key[:, :, PROMPT_LEN:], value[:, :, PROMPT_LEN:] = 100, 100
    seqlens = torch.full((BATCH,), PROMPT_LEN, dtype=torch.int32, device="cuda")
    leftpad = torch.tensor([0, 5], dtype=torch.int32, device="cuda")
    sinks = randn(HEADS) if has_sinks else None

    out, _ = fa2_static_kv_attention_forward(
        None, query, key, value, None, sliding_window=window, cache_seqlens=seqlens, cache_leftpad=leftpad, s_aux=sinks)

    expected = torch.stack([torch.stack([
        reference_attention(query[b, h], key[b, h // (HEADS // KV_HEADS)], value[b, h // (HEADS // KV_HEADS)],
                            leftpad[b].item(), PROMPT_LEN, window, sinks[h] if has_sinks else None)
        for h in range(HEADS)], dim=1) for b in range(BATCH)])
    assert_close(out, expected, 5e-2)


def test_dropout_is_rejected():
    x = randn(1, 1, 1, HEAD_DIM)
    with pytest.raises(NotImplementedError, match="dropout"):
        fa2_static_kv_attention_forward(None, x, x, x, None, dropout=0.1, cache_seqlens=torch.ones(1))


# ── GPT-OSS ──────────────────────────────────────────────────────────────────

@pytest.fixture
def attention():
    register_fa2_static_kv_attention()
    config = GptOssConfig(
        hidden_size=512, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM,
        num_hidden_layers=1, layer_types=["full_attention"], attention_bias=True)
    config._attn_implementation = "fa2_static_kv_attention"
    module = GptOssAttention(config, layer_idx=0).to("cuda", torch.bfloat16).eval()
    with torch.no_grad():
        for param in module.parameters():
            param.normal_(std=0.05)
    return module, GptOssRotaryEmbedding(config).cuda()


@torch.no_grad()
def test_fused_qkv(attention):
    module, rotary = attention
    x = randn(1, 10, 512)
    position_embeddings = rotary(x, torch.arange(10, device="cuda")[None])
    expected, _ = module(x, position_embeddings, None, past_key_values=DynamicCache())

    model = torch.nn.Sequential(module)
    assert register_fused_bf16_qkv(model) == 1
    assert register_fused_bf16_qkv(model) == 0      # idempotent
    assert not hasattr(module, "q_proj")
    result, _ = module(x, position_embeddings, None, past_key_values=DynamicCache())
    assert_close(result, expected, 5e-2)


@torch.no_grad()
def test_rope_kv_update(attention):
    _, rotary = attention
    slot = 7
    qkv = randn(1, 1, (HEADS + 2 * KV_HEADS) * HEAD_DIM)
    cos, sin = rotary(qkv, torch.tensor([[slot]], device="cuda"))
    key_cache, value_cache = (torch.zeros(1, KV_HEADS, CACHE_LEN, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
                              for _ in range(2))
    query = rope_kv_update(
        qkv, cos, sin, key_cache, value_cache, torch.tensor([slot + 1], dtype=torch.int32, device="cuda"))

    q, k, v = qkv.view(1, 1, -1, HEAD_DIM).transpose(1, 2).split([HEADS, KV_HEADS, KV_HEADS], dim=1)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    assert_close(query, q, 2e-2)
    assert_close(key_cache[:, :, slot:slot + 1], k, 2e-2)
    assert torch.equal(value_cache[:, :, slot:slot + 1], v)
    # The other slots are left unchanged.
    key_cache[:, :, slot] = value_cache[:, :, slot] = 0
    assert not key_cache.any() and not value_cache.any()
