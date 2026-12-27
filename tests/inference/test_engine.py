"""Tests of the engine logic that needs neither a model nor a GPU."""
from types import SimpleNamespace

import pytest
import torch

from seqmoe.inference.engine import PromptTooLongError, SeqMoEInfer, StreamCollector
from seqmoe.inference.offload_cuda_graph import Qwen3OFFLOADCUDAGRAPH

EOS = "<|im_end|>"


class ScriptedInfer(SeqMoEInfer):
    """An engine that replays scripted replies instead of running a model."""

    def __init__(self, tokenizer, replies=(), max_new_tokens=64, max_static_cache_len=512):
        self.tokenizer = tokenizer
        self.harmony = None
        self.model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=tokenizer.eos_token_id))
        self.model_config = {"think_end_token": "</think>"}
        self.max_new_tokens = max_new_tokens
        self.max_static_cache_len = max_static_cache_len
        self.history_messages = []
        self.replies = list(replies)
        self.prompts, self.calls = [], []

    def single_decode(self, message, **kwargs):
        self.prompts.append(message)
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        ids = torch.tensor(self.tokenizer(reply)["input_ids"], dtype=torch.long)
        return "", reply, None, ids


def user(text):
    return {"role": "user", "content": text}


# ── Multi-turn chat ──────────────────────────────────────────────────────────

def test_chat_keeps_the_answer_without_the_reasoning(tokenizer):
    engine = ScriptedInfer(tokenizer, [f"plan</think>\n\nfirst{EOS}", f"plan</think>second{EOS}"])
    *_, truncated = engine.chat([user("a")])
    engine.chat([user("b")])

    assert not truncated
    assert engine.prompts[1] == [user("a"), {"role": "assistant", "content": "first"}, user("b")]


def test_truncated_turn_is_discarded(tokenizer):
    engine = ScriptedInfer(tokenizer, ["plan</think>unfinished"])
    *_, truncated = engine.chat([user("a")])

    assert truncated
    assert engine.history_messages == []


def test_new_chat_clears_the_history(tokenizer):
    engine = ScriptedInfer(tokenizer, [f"</think>x{EOS}"])
    engine.chat([user("a")])
    engine.new_chat()
    assert engine.history_messages == []


# ── Chat completions ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("max_tokens, free, expected", [(None, 100, 64), (10, 100, 10), (1000, 100, 64), (None, 5, 5)])
def test_token_budget(tokenizer, max_tokens, free, expected):
    engine = ScriptedInfer(tokenizer, [f"x{EOS}"])
    engine.max_static_cache_len = len(engine.render_prompt([user("a")])) + free
    engine.chat_completion([user("a")], max_tokens=max_tokens)

    assert engine.calls[0]["max_new_tokens"] == expected


@pytest.mark.parametrize("reply, finish_reason", [(f"x{EOS}", "stop"), ("x", "length")])
def test_finish_reason(tokenizer, reply, finish_reason):
    assert ScriptedInfer(tokenizer, [reply]).chat_completion([user("a")])[-1] == finish_reason


def test_prompt_without_room_for_a_reply(tokenizer):
    engine = ScriptedInfer(tokenizer)
    engine.max_static_cache_len = prompt_len = len(engine.render_prompt([user("a")]))
    with pytest.raises(PromptTooLongError) as error:
        engine.chat_completion([user("a")])
    assert (error.value.prompt_len, error.value.max_len) == (prompt_len, prompt_len)


# ── Streaming ────────────────────────────────────────────────────────────────

class RecordingStreamer:
    def __init__(self):
        self.values, self.ended = [], 0

    def put(self, value):
        self.values.append(value.tolist())

    def end(self):
        self.ended += 1


def test_stream_collector_forwards_the_last_token():
    collector, streamer = StreamCollector(), RecordingStreamer()
    collector.start(streamer, torch.tensor([[1, 2]]))
    for sequence in ([[1, 2, 3]], [[1, 2, 3, 4]]):
        assert collector(torch.tensor(sequence), None) is False     # never stops the generation
    collector.finish()
    collector.finish()

    assert streamer.values == [[[1, 2]], [3], [4]]
    assert streamer.ended == 1


def test_stream_collector_is_idle_until_started():
    collector = StreamCollector()
    assert collector(torch.tensor([[1]]), None) is False
    collector.finish()


# ── Sampling ─────────────────────────────────────────────────────────────────

PROBS = torch.tensor([0.5, 0.3, 0.15, 0.05])


def sample(n=4000, do_sample=True, temperature=1.0, top_k=None, top_p=None) -> torch.Tensor:
    """Return the empirical distribution of `n` samples from `PROBS`."""
    logits = PROBS.log().expand(n, -1)
    tokens = Qwen3OFFLOADCUDAGRAPH._sample(None, logits, do_sample, temperature, top_k, top_p)
    assert tokens.shape == (n, 1)
    return torch.bincount(tokens.view(-1), minlength=4) / n


@pytest.mark.parametrize("options, expected", [
    ({}, PROBS),
    ({"do_sample": False}, [1, 0, 0, 0]),
    ({"top_k": 0}, PROBS),
    ({"top_k": 1}, [1, 0, 0, 0]),
    ({"top_k": 2}, [0.625, 0.375, 0, 0]),
    ({"top_k": 100}, PROBS),
    ({"top_p": 0.6}, [0.625, 0.375, 0, 0]),             # the token that crosses top_p is kept
    ({"top_p": 0.01}, [1, 0, 0, 0]),
    ({"temperature": 0.5}, PROBS ** 2 / (PROBS ** 2).sum()),
])
def test_sampling_distribution(seed, options, expected):
    torch.testing.assert_close(sample(**options), torch.as_tensor(expected).float(), atol=0.04, rtol=0)


@pytest.mark.parametrize("top_k, top_p", [(None, None), (20, 0.8), (5, None), (None, 0.3)])
def test_sampling_filters_match_transformers(seed, top_k, top_p):
    from transformers import TopKLogitsWarper, TopPLogitsWarper

    logits = torch.randn(1, 100) * 3
    expected = logits / 0.7
    if top_k:
        expected = TopKLogitsWarper(top_k)(None, expected)
    if top_p:
        expected = TopPLogitsWarper(top_p)(None, expected)
    allowed = set(expected[0].isfinite().nonzero().view(-1).tolist())
    tokens = Qwen3OFFLOADCUDAGRAPH._sample(None, logits.expand(5000, -1), True, 0.7, top_k, top_p)

    assert set(tokens.view(-1).tolist()) <= allowed
