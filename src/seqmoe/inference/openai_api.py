"""OpenAI-compatible chat completions server on top of `SeqMoEInfer`.

Endpoints:
    POST /v1/chat/completions    supports streaming, tools and stop strings
    GET  /v1/models
    GET  /health

The HTTP server (FastAPI on uvicorn) runs on its own thread. Requests are queued and processed one
at a time on the thread that calls `run_job`. The protocol models and the reply parsers come from
vLLM.

Limitations:
  * Stop strings are applied after generation, so they do not shorten it.
  * If a client disconnects, its request is skipped while queued, but runs to completion once
    started.
"""
import asyncio
import itertools
import logging
import queue
import socket
import threading
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from jinja2 import TemplateError
from pydantic import ValidationError
from transformers import TextStreamer

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest, ChatCompletionResponse, ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice, ChatCompletionStreamResponse, ChatMessage,
)
from vllm.entrypoints.openai.engine.protocol import (
    DeltaFunctionCall, DeltaMessage, DeltaToolCall, ErrorInfo, ErrorResponse, ModelCard,
    ModelList, ToolCall, UsageInfo,
)
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager
from vllm.utils import random_uuid

from seqmoe.inference.engine import SeqMoEInfer, PromptTooLongError
from seqmoe.inference.harmony import HarmonyChat, REASONING_EFFORTS

log = logging.getLogger(__name__)

# Parameters that are accepted but have no effect: the runtime does not implement log
# probabilities, penalties or guided decoding.
_IGNORED_PARAMS = (
    "response_format", "logprobs", "top_logprobs", "seed", "logit_bias", "frequency_penalty",
    "presence_penalty", "repetition_penalty", "min_p", "min_tokens", "stop_token_ids",
    "bad_words", "ignore_eos", "use_beam_search",
)
_TEXT_PART_TYPES = ("text", "input_text", "output_text")
_ERROR_TYPES = {400: "BadRequestError", 500: "InternalServerError", 503: "ServiceUnavailableError"}


class BadRequest(ValueError):
    """Raised for a request that cannot be served. Reported to the client with status 400."""
    pass


@dataclass
class Job:
    """A request handed over from the HTTP thread to the generation thread."""
    num: int                        # 1-based, in arrival order
    id: str
    created: int
    request: ChatCompletionRequest
    messages: List[Dict]
    tools: Optional[List[Dict]]     # tools shown to the model, None without tools
    parse_tools: bool
    sampling: Dict
    reasoning_effort: Optional[str] # Harmony models only
    max_tokens: Optional[int]
    stop: List[str]
    stream: bool
    include_usage: bool
    ignored: List[str]              # parameters of the request that have no effect
    loop: asyncio.AbstractEventLoop
    events: asyncio.Queue
    enqueued: float = field(default_factory=time.perf_counter)
    # Set by the HTTP thread when the client has disconnected.
    disconnected: threading.Event = field(default_factory=threading.Event)


@dataclass
class JobResult:
    """The outcome of a completed request."""

    profiling: Dict
    finish_reason: str
    tool_calls: List[str]           # names of the called functions
    stop: Optional[str]             # stop string at which the reply was cut
    disconnected: bool              # whether the client left before the reply was ready


class ApiHooks:
    """Callbacks for the progress of each request. The default implementations do nothing.

    `on_first_token` and `on_text` run on the streamer thread, the others on the thread that calls
    `run_job`.
    """

    def on_begin(self, job: Job): ...
    def on_prefill(self, job: Job, prompt_ids): ...     # the prompt fits and generation starts
    def on_first_token(self, job: Job): ...
    def on_text(self, job: Job, text: str): ...         # decoded text, including special tokens
    def on_done(self, job: Job, result: JobResult): ...
    def on_error(self, job: Job, status: int, message: str): ...
    def on_skipped(self, job: Job): ...                  # the client left while the job was queued


def _first_marker(text: str, markers: List[str]) -> Optional[Tuple[int, str]]:
    """Return the earliest occurrence of any marker in `text` as (index, marker), or None."""
    best = None
    for m in markers:
        i = text.find(m)
        if i >= 0 and (best is None or i < best[0]):
            best = (i, m)
    return best


def _partial_suffix(text: str, markers: List[str]) -> int:
    """Return the length of the longest suffix of `text` that is a proper prefix of a marker."""
    best = 0
    for m in markers:
        for k in range(min(len(m) - 1, len(text)), best, -1):
            if text.endswith(m[:k]):
                best = k
                break
    return best


class _StreamSplitter:
    """Splits a streamed reply into reasoning and content deltas.

    The text before `think_end` is reasoning, the rest is content. The content ends at the first
    tool call or stop string, as in the parse of the complete reply. Text that may be the start of a
    marker is held back until it can be decided.
    """

    def __init__(self, think_end: Optional[str], tool_start: Optional[str], stops: List[str]):
        self.think_end = think_end
        self.in_reasoning = bool(think_end)
        self.tool_start = tool_start
        self.markers = ([tool_start] if tool_start else []) + list(stops)
        self.buf = ""
        self.reasoning_started = self.content_started = False
        self.halt: Optional[str] = None    # "tool" or the stop string that ended the content
        self.held = ""                      # text from the start of the first tool call on

    def feed(self, text: str, final: bool = False) -> Tuple[str, str]:
        """Return the (reasoning, content) to send for `text`, the next piece of the reply."""
        self.buf += text
        reasoning = content = ""
        if self.in_reasoning:
            i = self.buf.find(self.think_end)
            if i >= 0:
                reasoning, self.buf = self.buf[:i], self.buf[i + len(self.think_end):]
                self.in_reasoning = False
            else:
                keep = 0 if final else _partial_suffix(self.buf, [self.think_end])
                reasoning, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
            if not self.reasoning_started:
                reasoning = reasoning.lstrip()
                self.reasoning_started = bool(reasoning)
            if self.in_reasoning:
                return reasoning, ""

        if self.halt is not None:
            if self.halt == "tool":
                self.held += self.buf
            self.buf = ""
            return reasoning, ""
        hit = _first_marker(self.buf, self.markers)
        if hit is not None:
            i, m = hit
            content = self.buf[:i]
            self.halt = "tool" if m == self.tool_start else m
            if self.halt == "tool":
                self.held = self.buf[i:]
            self.buf = ""
        else:
            keep = 0 if final else _partial_suffix(self.buf, self.markers)
            content, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
        if not self.content_started:
            content = content.lstrip()
            self.content_started = bool(content)
        return reasoning, content


class _Streamer(TextStreamer):
    """Decodes the reply incrementally and passes each piece of text to `on_text`.

    `on_prompt` receives the prompt tokens, and `on_first` is called on the first generated token.
    """

    def __init__(self, tokenizer, on_text, on_prompt=None, on_first=None, **decode_kwargs):
        super().__init__(tokenizer, skip_prompt=True, **decode_kwargs)
        self._on_text, self._on_prompt, self._on_first = on_text, on_prompt, on_first

    def put(self, value):
        if self.next_tokens_are_prompt:
            if self._on_prompt is not None:
                self._on_prompt(value)
        elif self._on_first is not None:
            cb, self._on_first = self._on_first, None
            cb()
        super().put(value)

    def on_finalized_text(self, text: str, stream_end: bool = False):
        if text:
            self._on_text(text)


class _HarmonyStreamer:
    """Parses a Harmony reply incrementally and passes each (reasoning, content) to `on_delta`."""

    def __init__(self, harmony: HarmonyChat, on_delta):
        self._stream = harmony.stream()
        self._on_delta = on_delta
        self._is_prompt = True

    def put(self, value):
        if self._is_prompt:
            self._is_prompt = False
            return
        self._emit(self._stream.feed(value.flatten().tolist()))

    def end(self):
        self._emit(self._stream.feed([], final=True))

    def _emit(self, delta: Tuple[str, str]):
        if any(delta):
            self._on_delta(*delta)


class _Tee:
    """Forwards the tokens to several streamers."""

    def __init__(self, *streamers):
        self.streamers = streamers

    def put(self, value):
        for s in self.streamers:
            s.put(value)

    def end(self):
        for s in self.streamers:
            s.end()


class ApiServer:
    """Serves a `SeqMoEInfer` through an OpenAI-compatible HTTP API.

    Args:
        infer: The engine that generates the replies.
        model_name: Model name reported to the clients.
        sock: A bound socket to serve on.
    """

    def __init__(self, infer: SeqMoEInfer, model_name: str, sock: socket.socket):
        self.infer = infer
        self.tokenizer = infer.tokenizer
        self.model_name = model_name
        self.sock = sock
        host, port = sock.getsockname()[:2]
        self.base_url = f"http://{host}:{port}/v1"

        cfg = infer.model_config
        # Parses the replies of Harmony models, instead of the reasoning and tool parsers below.
        self.harmony = infer.harmony
        self.reasoning_parser = None
        if cfg.get("reasoning_parser"):
            self.reasoning_parser = ReasoningParserManager.get_reasoning_parser(cfg["reasoning_parser"])(self.tokenizer)
        self.think_end = getattr(self.reasoning_parser, "end_token", None)
        self.tool_parser_cls = ToolParserManager.get_tool_parser(cfg["tool_parser"]) if cfg.get("tool_parser") else None
        self.tool_start = getattr(self.tool_parser_cls, "tool_call_start_token", None)

        self.jobs: "queue.Queue[Job]" = queue.Queue()
        self.closing = False
        self._count = itertools.count(1)
        self.app = self._make_app()
        self.server = uvicorn.Server(uvicorn.Config(
            self.app, log_config=None, access_log=False, lifespan="off", timeout_graceful_shutdown=3,
        ))
        self.thread: Optional[threading.Thread] = None

    # ── Lifecycle (generation thread) ─────────────────────────────────────────

    def start(self, timeout: float = 30.0):
        """Start serving on the socket and return once requests are accepted."""
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [self.sock]},
                                       name="openai-api", daemon=True)
        self.thread.start()
        t0 = time.time()
        while not self.server.started:
            if not self.thread.is_alive():
                raise RuntimeError(f"the API server failed to start on {self.base_url}")
            if time.time() - t0 > timeout:
                raise RuntimeError(f"the API server did not start within {timeout:.0f}s")
            time.sleep(0.05)

    def shutdown(self):
        """Reject the queued requests with status 503 and stop serving."""
        self.closing = True
        while True:
            try:
                job = self.jobs.get_nowait()
            except queue.Empty:
                break
            self._push(job, ("error", 503, "the server is shutting down"))
        if self.thread is not None:
            self.server.should_exit = True
            self.thread.join(timeout=10)
            self.thread = None

    def next_job(self, timeout: float) -> Optional[Job]:
        """Return the next queued request, or None after `timeout` seconds."""
        try:
            return self.jobs.get(timeout=timeout)
        except queue.Empty:
            return None

    # ── Request processing (generation thread) ────────────────────────────────

    def run_job(self, job: Job, hooks: ApiHooks):
        """Generate the reply to one request and send it to the client.

        Invalid requests are answered with an error. Any other failure is reported to the client and
        then raised.
        """
        if job.disconnected.is_set():
            hooks.on_skipped(job)
            return
        hooks.on_begin(job)

        splitter = _StreamSplitter(self.think_end, self.tool_start if job.parse_tools else None,
                                   job.stop) if job.stream else None

        def on_prompt(prompt_ids):
            hooks.on_prefill(job, prompt_ids)
            if job.stream:
                self._push(job, ("start", self._chunk(job, DeltaMessage(role="assistant", content=""))))

        streamer = _Streamer(self.tokenizer, lambda text: hooks.on_text(job, text), on_prompt=on_prompt,
                             on_first=lambda: hooks.on_first_token(job), skip_special_tokens=False)
        if splitter is not None:
            if self.harmony is not None:
                client = _HarmonyStreamer(
                    self.harmony, lambda reasoning, content: self._send_deltas(job, splitter, content, reasoning))
            else:
                # The client gets a separate decode without special tokens such as <|im_end|>.
                client = _Streamer(self.tokenizer, lambda text: self._send_deltas(job, splitter, text),
                                   skip_special_tokens=True)
            streamer = _Tee(streamer, client)

        try:
            *_, response_ids, prof, finish_reason = self.infer.chat_completion(
                job.messages, tools=job.tools, max_tokens=job.max_tokens, sampling=job.sampling,
                return_profiling=True, streamer=streamer, reasoning_effort=job.reasoning_effort,
            )
        except (PromptTooLongError, TemplateError) as e:
            # The request is invalid and nothing has been generated, so the server keeps running.
            message = str(e) if isinstance(e, PromptTooLongError) else f"the chat template failed: {e}"
            self._push(job, ("error", 400, message))
            hooks.on_error(job, 400, message)
            return
        except BaseException as e:
            status = 503 if isinstance(e, KeyboardInterrupt) else 500
            message = "the server was stopped" if status == 503 else f"generation failed: {type(e).__name__}: {e}"
            self._push(job, ("error", status, message))
            hooks.on_error(job, status, message)
            raise

        if self.harmony is not None:
            reasoning, content, tool_calls, stop = self._parse_harmony(
                job, response_ids.tolist(), truncated=finish_reason == "length")
        else:
            text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
            reasoning, content, tool_calls, stop = self._parse(job, text)
        if tool_calls:
            finish_reason = "tool_calls"
        elif stop is not None:
            finish_reason = "stop"
        num_out = prof["num_response"]
        usage = UsageInfo(prompt_tokens=prof["num_input"], completion_tokens=num_out,
                          total_tokens=prof["num_input"] + num_out)

        if job.stream:
            self._send_deltas(job, splitter, "", final=True)
            if splitter.halt == "tool" and not tool_calls and splitter.held:
                # The held text is not a valid tool call, so send it as content.
                self._push(job, ("chunk", self._chunk(job, DeltaMessage(content=splitter.held))))
            if tool_calls:
                self._push(job, ("chunk", self._chunk(job, DeltaMessage(tool_calls=[
                    DeltaToolCall(index=i, id=tc.id, type="function",
                                  function=DeltaFunctionCall(name=tc.function.name, arguments=tc.function.arguments))
                    for i, tc in enumerate(tool_calls)
                ]))))
            self._push(job, ("chunk", self._chunk(job, DeltaMessage(), finish_reason=finish_reason, stop_reason=stop)))
            if job.include_usage:
                chunk = ChatCompletionStreamResponse(id=job.id, object="chat.completion.chunk", created=job.created,
                                                     model=self.model_name, choices=[], usage=usage)
                self._push(job, ("chunk", chunk.model_dump_json(exclude_unset=True, exclude_none=True)))
            self._push(job, ("end",))
        else:
            message = ChatMessage(role="assistant", content=content if content or not tool_calls else None,
                                  reasoning=reasoning, tool_calls=tool_calls)
            response = ChatCompletionResponse(
                id=job.id, created=job.created, model=self.model_name, usage=usage,
                choices=[ChatCompletionResponseChoice(index=0, message=message, finish_reason=finish_reason,
                                                      stop_reason=stop)],
            )
            self._push(job, ("done", response.model_dump_json()))

        hooks.on_done(job, JobResult(prof, finish_reason, [tc.function.name for tc in tool_calls], stop,
                                     job.disconnected.is_set()))

    def _parse(self, job: Job, text: str) -> Tuple[Optional[str], str, List[ToolCall], Optional[str]]:
        """Split a complete reply into (reasoning, content, tool calls, matched stop string).

        Stop strings are matched only in the content before the first tool call, because the
        reasoning may legitimately contain them.
        """
        if self.reasoning_parser is not None:
            reasoning, content = self.reasoning_parser.extract_reasoning(text, job.request)
        else:
            reasoning, content = None, text
        content = content or ""
        tool_calls: List[ToolCall] = []
        stop = None
        tool_start = self.tool_start if job.parse_tools else None
        hit = _first_marker(content, ([tool_start] if tool_start else []) + job.stop)
        if hit is not None and hit[1] != tool_start:
            content, stop = content[:hit[0]], hit[1]
        elif hit is not None:
            info = self.tool_parser_cls(self.tokenizer, job.request.tools).extract_tool_calls(content, job.request)
            if info.tools_called:
                tool_calls, content = info.tool_calls, info.content or ""
        reasoning = reasoning.strip() if reasoning and job.request.include_reasoning else None
        return reasoning, content.strip(), tool_calls, stop

    def _parse_harmony(self, job: Job, response_ids: List[int], truncated: bool):
        """Split the reply of a Harmony model as `_parse` does.

        The tool calls of a truncated reply are dropped, because they may be incomplete.
        """
        reasoning, content, calls = self.harmony.parse(response_ids)
        stop = None
        hit = _first_marker(content, job.stop)
        if hit is not None:
            content, stop = content[:hit[0]], hit[1]
        keep_calls = job.parse_tools and not truncated and stop is None
        tool_calls = [ToolCall(function=call) for call in calls] if keep_calls else []
        reasoning = (reasoning.strip() or None) if job.request.include_reasoning else None
        return reasoning, content.strip(), tool_calls, stop

    def _send_deltas(self, job: Job, splitter: _StreamSplitter, text: str, reasoning: str = "",
                     final: bool = False):
        """Send the deltas for the next piece of the reply.

        Args:
            job: The request being answered.
            splitter: Splits `text` into reasoning and content.
            text: The next piece of text.
            reasoning: Reasoning that has already been separated from `text`.
            final: Whether this is the last piece.
        """
        split_reasoning, content = splitter.feed(text, final=final)
        reasoning += split_reasoning
        if not job.request.include_reasoning:
            reasoning = ""
        if reasoning or content:
            delta = DeltaMessage(**({"reasoning": reasoning} if reasoning else {}),
                                 **({"content": content} if content else {}))
            self._push(job, ("chunk", self._chunk(job, delta)))

    def _chunk(self, job: Job, delta: DeltaMessage, finish_reason: Optional[str] = None,
               stop_reason: Optional[str] = None) -> str:
        """Serialize one streaming chunk."""
        choice = ChatCompletionResponseStreamChoice(index=0, delta=delta, logprobs=None, finish_reason=finish_reason)
        if stop_reason is not None:
            choice.stop_reason = stop_reason
        chunk = ChatCompletionStreamResponse(id=job.id, object="chat.completion.chunk", created=job.created,
                                             model=self.model_name, choices=[choice])
        return chunk.model_dump_json(exclude_unset=True)

    @staticmethod
    def _push(job: Job, item: tuple):
        """Pass an event to the HTTP thread, which sends it to the client."""
        try:
            job.loop.call_soon_threadsafe(job.events.put_nowait, item)
        except RuntimeError:
            pass    # the event loop is closed, i.e. the server has stopped

    # ── HTTP handlers (server thread) ─────────────────────────────────────────

    def _make_app(self) -> FastAPI:
        app = FastAPI(title="SeqMoE OpenAI-compatible API", docs_url=None, redoc_url=None, openapi_url=None)

        @app.get("/health")
        async def health():
            return Response(status_code=200)

        @app.get("/v1/models")
        async def models():
            card = ModelCard(id=self.model_name, owned_by="seqmoe", root=self.model_name,
                             max_model_len=self.infer.max_static_cache_len)
            return JSONResponse(ModelList(data=[card]).model_dump())

        @app.post("/v1/chat/completions")
        async def chat_completions(raw: Request):
            return await self._chat_completions(raw)

        return app

    async def _chat_completions(self, raw: Request):
        if self.closing:
            return _error(503, "the server is shutting down")
        try:
            body = await raw.json()
        except Exception:
            return _error(400, "the request body is not valid JSON")
        try:
            request = ChatCompletionRequest.model_validate(body)
            job = self._make_job(request)
        except (ValidationError, ValueError) as e:
            return _error(400, str(e))
        self.jobs.put(job)

        first = await self._first_event(job, raw)
        if first is None:
            return Response(status_code=499)    # the client has disconnected
        kind = first[0]
        if kind == "error":
            return _error(first[1], first[2])
        if kind == "done":
            return Response(first[1], media_type="application/json")
        return StreamingResponse(self._sse(job, first[1]), media_type="text/event-stream")

    async def _first_event(self, job: Job, raw: Request) -> Optional[tuple]:
        """Wait for the first event of the job. Returns None if the client disconnects."""
        while True:
            try:
                return await asyncio.wait_for(job.events.get(), timeout=0.5)
            except asyncio.TimeoutError:
                if await raw.is_disconnected():
                    job.disconnected.set()
                    return None

    async def _sse(self, job: Job, first_chunk: str):
        """Yield the chunks of the reply as server-sent events."""
        complete = False
        try:
            yield f"data: {first_chunk}\n\n"
            while True:
                item = await job.events.get()
                if item[0] == "chunk":
                    yield f"data: {item[1]}\n\n"
                elif item[0] == "error":
                    yield f"data: {_error_body(item[1], item[2])}\n\n"
                    break
                else:   # "end"
                    break
            yield "data: [DONE]\n\n"
            complete = True
        finally:
            if not complete:
                job.disconnected.set()

    def _make_job(self, request: ChatCompletionRequest) -> Job:
        """Validate and normalize a request. Raises `BadRequest` if it cannot be served."""
        if request.n not in (None, 1):
            raise BadRequest("only n=1 is supported")
        messages = _normalize_messages(request.messages)
        if not messages:
            raise BadRequest("messages must not be empty")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            max_tokens = request.max_completion_tokens if request.max_completion_tokens is not None \
                else request.max_tokens
        if max_tokens is not None and max_tokens < 1:
            raise BadRequest("max_completion_tokens must be at least 1")

        sampling = {}
        if request.temperature is not None:
            if request.temperature <= 0:
                sampling["do_sample"] = False
            else:
                sampling.update(do_sample=True, temperature=request.temperature)
        if request.top_p is not None:
            sampling["top_p"] = request.top_p
        if request.top_k is not None:
            sampling["top_k"] = max(request.top_k, 0)    # 0 or -1 disables top-k

        stop = request.stop or []
        stop = [s for s in ([stop] if isinstance(stop, str) else stop) if s]

        # tool_choice="none" leaves the tools out of the prompt. "required" and a named function
        # cannot be enforced without guided decoding and are served as "auto". For a named function,
        # only that tool is included in the prompt.
        tools, parse_tools = None, False
        if request.tools and request.tool_choice != "none":
            tools = [t.model_dump(exclude_none=True) for t in request.tools]
            choice = request.tool_choice
            if not isinstance(choice, str) and choice is not None:
                tools = [t for t in tools if t["function"]["name"] == choice.function.name]
                if not tools:
                    raise BadRequest(f"tool_choice names the function '{choice.function.name}', "
                                     f"which is not among the tools")
            parse_tools = self.tool_parser_cls is not None or self.harmony is not None

        reasoning_effort = request.reasoning_effort if self.harmony is not None else None
        if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
            raise BadRequest(f"reasoning_effort must be one of {', '.join(REASONING_EFFORTS)}, "
                             f"got '{reasoning_effort}'")

        ignored = [name for name in _IGNORED_PARAMS if name in request.model_fields_set
                   and getattr(request, name) not in (None, False, 0, 0.0, 1.0, [], {})]
        if not isinstance(request.tool_choice, str) and request.tool_choice is not None:
            ignored.append("tool_choice (served as auto)")
        elif request.tool_choice == "required":
            ignored.append("tool_choice=required (served as auto)")
        if ignored:
            log.warning("request ignores: %s", ", ".join(ignored))

        stream_options = request.stream_options
        return Job(
            num=next(self._count), id=f"chatcmpl-{random_uuid()}", created=int(time.time()),
            request=request, messages=messages, tools=tools, parse_tools=parse_tools,
            sampling=sampling, reasoning_effort=reasoning_effort, max_tokens=max_tokens, stop=stop,
            stream=bool(request.stream),
            include_usage=bool(request.stream and stream_options and stream_options.include_usage),
            ignored=ignored, loop=asyncio.get_running_loop(), events=asyncio.Queue(),
        )


def _normalize_messages(messages: List[Dict]) -> List[Dict]:
    """Convert messages to the form expected by the chat template.

    Content parts are joined into a string, the "developer" role becomes "system", and the
    `reasoning` of an assistant message is copied to `reasoning_content`.
    """
    out = []
    for m in messages:
        m = dict(m)
        content = m.get("content")
        if content is None:
            m["content"] = ""
        elif not isinstance(content, str):
            texts = []
            for part in content:
                kind = part.get("type")
                if kind in _TEXT_PART_TYPES:
                    texts.append(part.get("text") or "")
                elif kind == "refusal":
                    texts.append(part.get("refusal") or "")
                else:
                    raise BadRequest(f"content parts of type '{kind}' are not supported: the model takes text only")
            m["content"] = "\n".join(texts)
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("role") == "assistant" and m.get("reasoning") and not m.get("reasoning_content"):
            m["reasoning_content"] = m["reasoning"]
        out.append(m)
    return out


def _error_body(status: int, message: str) -> str:
    return ErrorResponse(error=ErrorInfo(message=message, type=_ERROR_TYPES.get(status, "Error"),
                                         code=status)).model_dump_json()


def _error(status: int, message: str) -> Response:
    return Response(_error_body(status, message), status_code=status, media_type="application/json")
