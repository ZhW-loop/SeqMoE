"""Harmony, the chat format of GPT-OSS.

Converts messages to prompt tokens, and reply tokens to reasoning, content and tool calls, using
vLLM's Harmony helpers and `openai_harmony`.

By default, `openai_harmony` downloads its vocabulary on first use. This module rebuilds the
vocabulary from the model's tokenizer instead, so no network access is needed. The library verifies
the result against a known hash.
"""
import base64
import os
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from transformers.convert_slow_tokenizer import bytes_to_unicode

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionToolsParam
from vllm.entrypoints.openai.engine.protocol import FunctionCall
from vllm.entrypoints.openai.parser import harmony_utils
from vllm.parser.harmony import HarmonyParser
from vllm.reasoning.gptoss_reasoning_parser import GptOssReasoningParser
from vllm.tool_parsers.gptoss_tool_parser import GptOssToolParser

REASONING_EFFORTS = ("low", "medium", "high")

# Environment variable with the vocabulary directory of `openai_harmony`, and the file it reads.
_VOCAB_DIR_ENV = "TIKTOKEN_ENCODINGS_BASE"
_VOCAB_FILE = "o200k_base.tiktoken"

_LOCK = threading.Lock()
_LOADED = False


def _write_vocab(tokenizer, path: Path):
    """Write the tokenizer's vocabulary to `path` in tiktoken format, without special tokens."""
    byte_of = {char: byte for byte, char in bytes_to_unicode().items()}
    vocab = tokenizer.backend_tokenizer.get_vocab(with_added_tokens=False)
    with open(path, "w") as f:
        for token, rank in sorted(vocab.items(), key=lambda item: item[1]):
            token_bytes = bytes(byte_of[char] for char in token)
            f.write(f"{base64.b64encode(token_bytes).decode()} {rank}\n")


def _load_encoding(tokenizer):
    """Load the Harmony encoding, which vLLM caches for the lifetime of the process.

    A vocabulary directory set through the environment takes precedence.
    """
    global _LOADED
    with _LOCK:
        if _LOADED:
            return
        if os.environ.get(_VOCAB_DIR_ENV):
            harmony_utils.get_encoding()
        else:
            with tempfile.TemporaryDirectory(prefix="seqmoe_harmony_") as vocab_dir:
                _write_vocab(tokenizer, Path(vocab_dir) / _VOCAB_FILE)
                os.environ[_VOCAB_DIR_ENV] = vocab_dir
                try:
                    harmony_utils.get_encoding()
                finally:
                    del os.environ[_VOCAB_DIR_ENV]
        _LOADED = True


class _ReplyParser(HarmonyParser):
    """vLLM's Harmony parser with the reasoning and tool parsers of GPT-OSS."""

    reasoning_parser_cls = GptOssReasoningParser
    tool_parser_cls = GptOssToolParser


class HarmonyChat:
    """Renders prompts and parses replies in the Harmony format."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        _load_encoding(tokenizer)

    def render(self, messages: Sequence[Dict], tools: Optional[Sequence[Dict]] = None,
               reasoning_effort: Optional[str] = None) -> List[int]:
        """Convert OpenAI-style messages and tools to prompt tokens, up to the start of the reply.

        The reasoning of an assistant message is read from `reasoning` or `reasoning_content`. As
        the format requires, the reasoning of turns before the last answer is dropped.
        """
        chat = []
        for message in messages:
            message = {key: value for key, value in message.items() if value is not None}
            if "reasoning" not in message and "reasoning_content" in message:
                message["reasoning"] = message["reasoning_content"]
            if "tool_calls" in message:
                message["tool_calls"] = list(message["tool_calls"])
            chat.append(message)

        instructions, chat = harmony_utils.extract_instructions_from_messages(chat)
        preamble = harmony_utils.build_harmony_preamble(
            instructions=instructions,
            tools=[ChatCompletionToolsParam.model_validate(tool) for tool in tools] if tools else None,
            reasoning_effort=reasoning_effort or "medium",
            with_custom_tools=bool(tools),
        )
        return harmony_utils.render_for_completion(
            preamble + harmony_utils.parse_chat_inputs_to_harmony_messages(chat))

    def parse(self, token_ids: Sequence[int]) -> Tuple[str, str, List[FunctionCall]]:
        """Split a complete reply into (reasoning, content, tool calls)."""
        reasoning, content, tool_calls = _ReplyParser(self.tokenizer).parse(
            "", None, model_output_token_ids=list(token_ids))
        return reasoning or "", content or "", tool_calls or []

    def stream(self) -> "HarmonyStream":
        """Create an incremental parser for one reply."""
        return HarmonyStream(self.tokenizer)


class HarmonyStream:
    """Incremental version of `HarmonyChat.parse` for one reply, without the tool calls."""

    def __init__(self, tokenizer):
        self._parser = _ReplyParser(tokenizer)

    def feed(self, token_ids: Sequence[int], final: bool = False) -> Tuple[str, str]:
        """Return the (reasoning, content) that `token_ids` add to the reply."""
        delta = self._parser.parse_delta("", list(token_ids), None, finished=final)
        if delta is None:
            return "", ""
        return delta.reasoning or "", delta.content or ""
