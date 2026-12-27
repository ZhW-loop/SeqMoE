"""Tests of the Harmony format. They use the tokenizer files of GPT-OSS-120B, but not its weights."""
import json

import pytest

from seqmoe.cli.catalog import MODELS_DIR
from seqmoe.inference.harmony import HarmonyChat

REPLY = ("<|channel|>analysis<|message|>Think first.<|end|>"
         "<|start|>assistant<|channel|>final<|message|>Hello, 世界!<|return|>")
TOOL_REPLY = ("<|channel|>analysis<|message|>Look it up.<|end|>"
              "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json"
              '<|message|>{"city": "Paris"}<|call|>')
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the weather.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]


@pytest.fixture(scope="module")
def harmony() -> HarmonyChat:
    path = MODELS_DIR / "GPT-OSS-120B"
    if not (path / "tokenizer.json").is_file():
        pytest.skip(f"needs the tokenizer of GPT-OSS-120B in {path}")
    from transformers import AutoTokenizer

    return HarmonyChat(AutoTokenizer.from_pretrained(path))


def encode(harmony, text: str) -> list[int]:
    return harmony.tokenizer(text, add_special_tokens=False)["input_ids"]


def test_render(harmony):
    ids = harmony.render([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
                         reasoning_effort="high")
    text = harmony.tokenizer.decode(ids)

    assert "Reasoning: high" in text
    assert "Be brief." in text
    assert text.endswith("<|start|>user<|message|>Hi<|end|><|start|>assistant")


def test_render_defaults_to_medium_effort_and_lists_the_tools(harmony):
    text = harmony.tokenizer.decode(harmony.render([{"role": "user", "content": "Hi"}], tools=TOOLS))

    assert "Reasoning: medium" in text
    assert "get_weather" in text


def test_reasoning_of_earlier_turns_is_dropped(harmony):
    messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "reasoning": "secret plan"},
                {"role": "user", "content": "c"}]
    assert "secret plan" not in harmony.tokenizer.decode(harmony.render(messages))


def test_parse(harmony):
    assert harmony.parse(encode(harmony, REPLY)) == ("Think first.", "Hello, 世界!", [])


def test_parse_tool_call(harmony):
    reasoning, _, (call,) = harmony.parse(encode(harmony, TOOL_REPLY))

    assert reasoning == "Look it up."
    assert call.name == "get_weather"
    assert json.loads(call.arguments) == {"city": "Paris"}


def test_stream_matches_parse(harmony):
    stream = harmony.stream()
    deltas = [stream.feed([token]) for token in encode(harmony, REPLY)] + [stream.feed([], final=True)]

    assert ("".join(r for r, _ in deltas), "".join(c for _, c in deltas)) == ("Think first.", "Hello, 世界!")
