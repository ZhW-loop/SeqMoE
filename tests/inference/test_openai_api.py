"""Tests of the OpenAI-compatible server over HTTP, with a scripted engine behind it."""
import json
import socket
import threading
from types import SimpleNamespace

import httpx
import openai
import pytest
import torch

from seqmoe.inference.openai_api import ApiHooks, ApiServer, BadRequest, _normalize_messages, _StreamSplitter

from .test_engine import EOS, ScriptedInfer

MODEL = "Qwen3-Test"
USER = [{"role": "user", "content": "hi"}]
WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the weather.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
TOOL_CALL = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'


class StreamingInfer(ScriptedInfer):
    """A scripted engine that streams its replies and reports metrics like the real one."""

    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self.model_config = {"think_end_token": "</think>", "reasoning_parser": "deepseek_r1", "tool_parser": "hermes"}
        self.error = None

    def single_decode(self, message, streamer=None, tools=None, **kwargs):
        if self.error is not None:
            raise self.error
        prompt = self.render_prompt(message, tools)
        result = super().single_decode(message, tools=tools, **kwargs)
        streamer.put(torch.tensor([prompt]))
        for token in result[3]:
            streamer.put(token.view(1))
        streamer.end()
        return (*result, {"num_input": len(prompt), "num_response": len(result[3])})


class RecordingHooks(ApiHooks):
    def __init__(self):
        self.events, self.results = [], []

    def on_begin(self, job): self.events.append("begin")
    def on_prefill(self, job, prompt_ids): self.events.append("prefill")
    def on_first_token(self, job): self.events.append("first_token")
    def on_error(self, job, status, message): self.events.append(f"error {status}")
    def on_skipped(self, job): self.events.append("skipped")

    def on_done(self, job, result):
        self.events.append("done")
        self.results.append(result)


@pytest.fixture
def server(tokenizer):
    """A running server, whose jobs are processed on a background thread."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    infer, hooks = StreamingInfer(tokenizer), RecordingHooks()
    api = ApiServer(infer, MODEL, sock)
    api.start()
    stop = threading.Event()

    def work():
        while not stop.is_set():
            job = api.next_job(timeout=0.02)
            if job is not None:
                try:
                    api.run_job(job, hooks)
                except RuntimeError:
                    pass    # reported to the client; the console would end the session here

    worker = threading.Thread(target=work)
    worker.start()
    yield SimpleNamespace(api=api, infer=infer, hooks=hooks, url=api.base_url)
    stop.set()
    worker.join()
    api.shutdown()


@pytest.fixture
def client(server):
    with openai.OpenAI(base_url=server.url, api_key="EMPTY", max_retries=0) as client:
        yield client


def create(client, **kwargs):
    return client.chat.completions.create(**{"model": MODEL, "messages": USER, **kwargs})


def collect(stream) -> SimpleNamespace:
    """Join the deltas of a streamed reply."""
    out = SimpleNamespace(reasoning="", content="", tool_calls=[], finish_reason=None, stop_reason=None, usage=None)
    for chunk in stream:
        out.usage = chunk.usage or out.usage
        for choice in chunk.choices:
            out.reasoning += getattr(choice.delta, "reasoning", None) or ""
            out.content += choice.delta.content or ""
            out.tool_calls += choice.delta.tool_calls or []
            out.finish_reason = choice.finish_reason or out.finish_reason
            out.stop_reason = getattr(choice, "stop_reason", None) or out.stop_reason
    return out


# ── Endpoints ────────────────────────────────────────────────────────────────

def test_health_and_models(server, client):
    assert httpx.get(server.url.replace("/v1", "/health")).status_code == 200
    model, = client.models.list().data
    assert model.id == MODEL
    assert model.max_model_len == server.infer.max_static_cache_len


def test_completion(server, client):
    server.infer.replies = [f"\nplan\n</think>\n\nHello!{EOS}"]
    response = create(client)
    choice = response.choices[0]

    assert response.model == MODEL
    assert choice.message.content == "Hello!"
    assert choice.message.reasoning == "plan"
    assert choice.finish_reason == "stop"
    assert response.usage.total_tokens == response.usage.prompt_tokens + response.usage.completion_tokens
    assert server.hooks.events == ["begin", "prefill", "first_token", "done"]


def test_streamed_completion(server, client):
    server.infer.replies = [f"\nplan\n</think>\n\nHello, 世界!{EOS}"]
    reply = collect(create(client, stream=True, stream_options={"include_usage": True}))

    assert reply.reasoning.strip() == "plan"
    assert reply.content == "Hello, 世界!"
    assert reply.finish_reason == "stop"
    assert reply.usage.completion_tokens > 0


def test_truncated_completion(server, client):
    server.infer.replies = ["plan</think>unfinish"]
    assert create(client).choices[0].finish_reason == "length"


def test_reasoning_can_be_left_out(server, client):
    server.infer.replies = [f"plan</think>a{EOS}"] * 2
    body = {"include_reasoning": False}

    assert not getattr(create(client, extra_body=body).choices[0].message, "reasoning", None)
    assert collect(create(client, stream=True, extra_body=body)).reasoning == ""


# ── Tools and stop strings ───────────────────────────────────────────────────

@pytest.mark.parametrize("stream", [False, True])
def test_tool_call(server, client, stream):
    server.infer.replies = [f"plan</think>Checking.\n{TOOL_CALL}{EOS}"]
    reply = create(client, tools=[WEATHER_TOOL], stream=stream)
    if stream:
        reply = message = collect(reply)
    else:
        reply = reply.choices[0]
        message = reply.message
    call, = message.tool_calls

    assert reply.finish_reason == "tool_calls"
    assert call.function.name == "get_weather"
    assert json.loads(call.function.arguments) == {"city": "Paris"}
    assert message.content.strip() == "Checking."
    assert server.infer.calls[0]["tools"][0]["function"]["name"] == "get_weather"


def test_invalid_tool_call_is_sent_as_text(server, client):
    server.infer.replies = [f"</think><tool_call>not json</tool_call>{EOS}"]
    reply = collect(create(client, tools=[WEATHER_TOOL], stream=True))

    assert reply.tool_calls == []
    assert reply.content == "<tool_call>not json</tool_call>"


def test_tool_choice_none_hides_the_tools(server, client):
    server.infer.replies = [f"</think>{TOOL_CALL}{EOS}"]
    reply = create(client, tools=[WEATHER_TOOL], tool_choice="none")

    assert server.infer.calls[0]["tools"] is None
    assert reply.choices[0].message.content == TOOL_CALL


@pytest.mark.parametrize("stream", [False, True])
def test_stop_string_applies_to_the_answer_only(server, client, stream):
    server.infer.replies = [f"a STOP in the plan</think>one STOP two{EOS}"]
    reply = create(client, stop=["STOP"], stream=stream)
    if stream:
        reply = collect(reply)
        content, reasoning = reply.content, reply.reasoning
    else:
        reply = reply.choices[0]
        content, reasoning = reply.message.content, reply.message.reasoning

    assert content.strip() == "one"
    assert reasoning == "a STOP in the plan"
    assert reply.finish_reason == "stop"
    assert reply.stop_reason == "STOP"


# ── Parameters ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("params, sampling", [
    ({}, {}),
    ({"temperature": 0}, {"do_sample": False}),
    ({"temperature": 0.5, "top_p": 0.9}, {"do_sample": True, "temperature": 0.5, "top_p": 0.9}),
    ({"extra_body": {"top_k": 5}}, {"top_k": 5}),
    ({"extra_body": {"top_k": -1}}, {"top_k": 0}),
])
def test_sampling_parameters(server, client, params, sampling):
    server.infer.replies = [f"</think>x{EOS}"]
    create(client, **params)
    assert server.infer.calls[0]["sampling"] == sampling


@pytest.mark.parametrize("name", ["max_tokens", "max_completion_tokens"])
def test_max_tokens(server, client, name):
    server.infer.replies = [f"</think>x{EOS}"]
    create(client, **{name: 7})
    assert server.infer.calls[0]["max_new_tokens"] == 7


# ── Errors ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("params, message", [
    ({"n": 2}, "only n=1"),
    ({"messages": []}, "must not be empty"),
    ({"max_completion_tokens": 0}, "at least 1"),
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "text only"),
    ({"messages": [{"role": "user", "content": "x" * 1000}]}, "does not fit"),
    ({"messages": [{"role": "user", "content": "template error"}]}, "chat template failed"),
])
def test_bad_requests_do_not_stop_the_server(server, client, params, message):
    with pytest.raises(openai.BadRequestError, match=message):
        create(client, **params)

    server.infer.replies = [f"</think>still up{EOS}"]
    assert create(client).choices[0].message.content == "still up"


def test_invalid_json(server):
    response = httpx.post(f"{server.url}/chat/completions", content="{")
    assert response.status_code == 400
    assert "not valid JSON" in response.json()["error"]["message"]


def test_engine_failure_is_reported(server, client):
    server.infer.error = RuntimeError("out of memory")
    with pytest.raises(openai.InternalServerError, match="out of memory"):
        create(client)
    assert server.hooks.events == ["begin", "error 500"]


def test_shutdown_rejects_queued_requests(tokenizer):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    api = ApiServer(StreamingInfer(tokenizer), MODEL, sock)
    api.start()
    responses = []
    body = {"model": MODEL, "messages": USER}
    request = threading.Thread(
        target=lambda: responses.append(httpx.post(f"{api.base_url}/chat/completions", json=body, timeout=30)))
    request.start()
    job = api.next_job(timeout=10)      # wait until the request has arrived
    api.jobs.put(job)
    api.shutdown()
    request.join()

    assert responses[0].status_code == 503


# ── Helpers ──────────────────────────────────────────────────────────────────

def feed(text: str, size: int, **markers) -> tuple[str, str, _StreamSplitter]:
    """Stream `text` in chunks of `size` characters and return the joined deltas."""
    splitter = _StreamSplitter(**{"think_end": "</think>", "tool_start": "<tool_call>", "stops": [], **markers})
    chunks = [text[i:i + size] for i in range(0, len(text), size)]
    deltas = [splitter.feed(chunk) for chunk in chunks] + [splitter.feed("", final=True)]
    return "".join(r for r, _ in deltas), "".join(c for _, c in deltas), splitter


@pytest.mark.parametrize("size", [1, 2, 3, 7, 100])
def test_splitter_is_independent_of_the_chunk_size(size):
    text = "\nif a </b> then\n</think>\n\nx <tool y <tool_call>{}</tool_call>"
    reasoning, content, splitter = feed(text, size)

    assert reasoning == "if a </b> then\n"
    assert content == "x <tool y "
    assert (splitter.halt, splitter.held) == ("tool", "<tool_call>{}</tool_call>")


@pytest.mark.parametrize("size", [1, 4, 100])
def test_splitter_stops_at_the_first_stop_string(size):
    _, content, splitter = feed("</think>a END b STOP", size, stops=["STOP", "END"])
    assert content == "a "
    assert splitter.halt == "END"


def test_splitter_flushes_a_partial_marker_at_the_end():
    assert feed("</think>a <tool_", 1)[1] == "a <tool_"
    assert feed("plan </thi", 1)[0] == "plan </thi"


def test_splitter_without_reasoning():
    assert feed("answer", 2, think_end=None)[:2] == ("", "answer")


def test_normalize_messages():
    messages = _normalize_messages([
        {"role": "developer", "content": [{"type": "text", "text": "a"}, {"type": "input_text", "text": "b"}]},
        {"role": "assistant", "content": None, "reasoning": "plan"},
    ])
    assert messages == [
        {"role": "system", "content": "a\nb"},
        {"role": "assistant", "content": "", "reasoning": "plan", "reasoning_content": "plan"},
    ]
    with pytest.raises(BadRequest, match="image_url"):
        _normalize_messages([{"role": "user", "content": [{"type": "image_url"}]}])
