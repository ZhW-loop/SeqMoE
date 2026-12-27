"""Session runner: loads SeqMoE and runs the chat, dataset or API loop.

The run log, `log/inference/inference_{time}.log`, contains the configuration, the environment,
the metrics of each request and a summary.

Library output (progress bars, warnings, compiler logs) is redirected to a temporary file, which
is removed on a clean exit and kept after an error.

The session runs in a child process (see `run_session`), so that native crashes can be reported
together with the end of the library output.
"""
import faulthandler
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import termios
import threading
import traceback
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from typing import Dict, List, Optional

from rich import box
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from . import catalog
from .catalog import ROOT, rel
from .render import (StreamRenderer, WorkingLine, render_input, render_metrics, render_summary, notice,
                     fmt_hit, fmt_recall_line, mean_recall, mem_rows)
from .runinfo import config_rows, environment_rows
from .theme import (console, ACCENT, CYAN, MUTED, SUBTLE, SUCCESS, ERROR,
                    SPARK, ELBOW, CHECK, BULLET)
from .widgets import ChatInput
from .wizard import Config, MODE_NAMES

SYSTEM_PROMPT = (
    "You are SeqMoE Assistant, a helpful, honest and harmless AI assistant. "
    "Answer the user's questions clearly and accurately, and say so when you are not sure."
)

LOG_DIR = ROOT / "log" / "inference"


def _tps(x) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f} tokens/s"


class RunLog:
    """Plain-text run log.

    Entries are written as soon as they are available, so an interrupted run keeps its data.
    """

    def __init__(self, path: str, weights: Optional[int]):
        self.path = path
        self.weights = weights
        self.f = open(path, "a", encoding="utf-8", errors="replace", buffering=1)

    def _rows(self, title: str, rows: List[tuple]):
        width = max(len(k) for k, _ in rows)
        self.f.write(title + "\n")
        for k, v in rows:
            self.f.write(f"  {k:<{width}}  {v}\n")
        self.f.write("\n")

    def header(self, cfg: Config):
        self._rows("Configuration", config_rows(cfg))
        self._rows("Environment", environment_rows(cfg))

    def request(self, data_id: str, rec: Dict):
        self._rows(data_id, [
            ("Prefill length", f"{rec['num_input']:,} tokens"),
            ("Decoding length", f"{rec['num_response']:,} tokens"),
            ("Decoding throughput", _tps(rec["decode_tps"])),
            ("Expert hit rate", fmt_hit(rec["decode_hit_rate"]).plain),
            ("Predictor recall", fmt_recall_line(rec["decode_recall"])),
            *[(k, v.plain) for k, v in mem_rows(rec, self.weights)],
        ])

    def summary(self, records: List[Dict]):
        def mean(xs):
            xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
            return sum(xs) / len(xs) if xs else None
        n = len(records)
        self._rows(f"Summary · {n} request{'s' if n != 1 else ''}", [
            *[(k, v.plain) for k, v in mem_rows(records[-1] if records else {}, self.weights)],
            ("Avg decoding throughput", _tps(mean(r["decode_tps"] for r in records))),
            ("Avg expert hit rate", fmt_hit(mean(r["decode_hit_rate"] for r in records)).plain),
            ("Avg predictor recall", fmt_recall_line(mean_recall(records))),
        ])

    def close(self):
        self.f.close()


class LoadView:
    """Checklist of the loading stages.

    The current stage is detected from the progress bars that the stages print to the log.
    """

    _ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
    _PROGRESS = re.compile(r"(\d+)/(\d+)")

    def __init__(self, log_path: str, stages: List[tuple]):
        self.stages = stages
        self.cur = 0
        self.working = WorkingLine("Loading SeqMoE", "ctrl+c to cancel")
        self.f = open(log_path, "rb")
        self.seen = ""      # recent log text, to match keywords split across reads
        self.last_line = ""

    def poll(self):
        """Read the new log output and advance the current stage."""
        data = self.f.read()
        if not data:
            return
        text = self._ANSI.sub("", data.decode("utf-8", "replace"))
        window = self.seen + text
        for i, (_, kw) in enumerate(self.stages):
            if kw and i > self.cur and kw in window:
                self.cur = i
        self.seen = window[-256:]
        parts = [p.strip() for p in re.split(r"[\r\n]", window) if p.strip()]
        if parts:
            self.last_line = parts[-1]

    def progress(self) -> str:
        """Return the progress of the current stage as "done/total", or "" if unknown."""
        kw = self.stages[self.cur][1]
        if kw is None or kw in self.last_line:
            m = self._PROGRESS.search(self.last_line)
            if m:
                return f"{m.group(1)}/{m.group(2)}"
        return ""

    def __rich__(self):
        self.poll()
        lines = [self.working]
        for i, (label, _) in enumerate(self.stages):
            prefix = Text(f"  {ELBOW} " if i == 0 else "    ", style=SUBTLE)
            if i < self.cur:
                line = Text.assemble((f"{CHECK} ", SUCCESS), (label, MUTED))
            elif i == self.cur:
                line = Text.assemble(("▸ ", CYAN), (label, "bold"), (f"  {self.progress()}", MUTED))
            else:
                line = Text.assemble(("◯ ", SUBTLE), (label, SUBTLE))
            lines.append(prefix + line)
        return Group(*lines)

    def close(self):
        self.f.close()


class PrefillStatus:
    """Transient status line shown until the first generated token arrives."""

    def __init__(self, prompt_len: int):
        self.live = Live(WorkingLine(f"Prefilling {prompt_len:,} tokens", "ctrl+c to interrupt"),
                         console=console, transient=True, refresh_per_second=15,
                         redirect_stdout=False, redirect_stderr=False)
        self.lock = threading.Lock()
        self.running = False

    def start(self):
        with self.lock:
            self.live.start()
            self.running = True

    def stop(self):
        with self.lock:
            if self.running:
                self.running = False
                self.live.stop()


def log_tail(path: str, n: int) -> str:
    """Return the last `n` non-empty lines of a log, without ANSI codes and stale progress."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(f.tell() - 256 * 1024, 0))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    text = LoadView._ANSI.sub("", text)
    lines = [l.rstrip() for l in re.split(r"\r?\n", text)]
    lines = [l.split("\r")[-1] for l in lines if l.strip()]
    return "\n".join(lines[-n:])


def error_panel(title: str, head: List[Text], tail: str, tail_label: str, log_path: str):
    """Print an error with the end of the library output and the path of the full log."""
    body = list(head)
    if tail:
        body += [Text(""), Text(tail_label, style=MUTED), Text(tail)]
    body += [Text(""), Text.assemble(("Full log: ", MUTED), (rel(log_path), "bold"))]
    console.print(Panel(Group(*body), title=Text(f" {title} ", style=f"bold {ERROR}"), title_align="left",
                        box=box.ROUNDED, border_style=ERROR, padding=(1, 2)))


class Session:
    """Loads the model for one configuration and serves requests in the selected mode."""

    def __init__(self, cfg: Config, log_path: Optional[str] = None):
        self.cfg = cfg
        self.records: List[Dict] = []
        self.infer = None
        self.torch = None
        self.streamer_cls = None
        # Total size of the model weights, shown next to the GPU memory in use.
        self.weights_bytes = catalog.load_model_info(catalog.MODELS_DIR / cfg.model).total_bytes or None
        # In API mode, bound before the model is loaded to report a busy port early.
        self.api_sock: Optional[socket.socket] = None
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.run_log = RunLog(str(LOG_DIR / f"inference_{datetime.now():%Y%m%d_%H%M%S}.log"),
                              self.weights_bytes)
        self.run_log.header(cfg)
        # Library output, kept only after an error.
        if log_path is None:
            fd, log_path = tempfile.mkstemp(prefix="infer_eval_lib_", suffix=".log")
            os.close(fd)
        self.log_path = log_path
        self.log = open(log_path, "ab", buffering=0)
        self.keep_lib_log = False
        sys.stderr.flush()
        self.saved_err = os.dup(2)
        os.dup2(self.log.fileno(), 2)

    # ── Output capture and errors ─────────────────────────────────────────────

    @contextmanager
    def capture(self):
        """Redirect stdout to the log within the context."""
        sys.stdout.flush()
        saved = os.dup(1)
        os.dup2(self.log.fileno(), 1)
        try:
            yield
        finally:
            try:
                sys.stdout.flush()
            except Exception:
                pass
            os.dup2(saved, 1)
            os.close(saved)

    def restore_stderr(self):
        """Undo the redirection of stderr made by the constructor."""
        if self.saved_err is not None:
            sys.stderr.flush()
            os.dup2(self.saved_err, 2)
            os.close(self.saved_err)
            self.saved_err = None

    def show_error(self, title: str, exc: BaseException):
        """Print the traceback, followed by the library output that preceded the error."""
        self.keep_lib_log = True
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip()
        # Read the tail before the traceback is appended to the same log.
        tail = log_tail(self.log_path, 30)
        self.log.write(("\n" + tb + "\n").encode("utf-8", "replace"))
        error_panel(title, [Text(f"{type(exc).__name__}: {exc}", style=f"bold {ERROR}"), Text(""), Text(tb)],
                    tail, "Library output before the error (last 30 lines):", self.log_path)

    def mem_stats(self) -> Dict[str, Optional[int]]:
        """Return the memory fields of a request record, in bytes.

        They give the GPU memory held by the PyTorch allocator, and the part of it used by the
        model weights and the KV cache (see `SeqMoEInfer.device_memory`).
        """
        device = self.infer.device
        held = self.infer.device_memory()
        return {
            "allocated": self.torch.cuda.memory_allocated(device),
            "reserved": self.torch.cuda.memory_reserved(device),
            "weight_mem": held["weights"],
            "kv_mem": held["kv_cache"],
        }

    # ── Loading ───────────────────────────────────────────────────────────────

    def stages(self) -> List[tuple]:
        """List the loading stages as (label, log keyword that marks the start of the stage)."""
        c = self.cfg
        stages = [("Loading model weights", None)]
        if c.offload:
            stages += [("Offloading experts to host memory", "Offloading to Host"),
                       ("Loading expert predictors", "loading predictors")]
            if c.e2e_cuda_graph:
                if c.offloadcg_compile:
                    stages.append(("Compiling decode segments (torch.compile)", "Compiling Decode Segments"))
                stages.append(("Capturing decode CUDA graphs", "Capturing Decode CUDA Graphs"))
        return stages

    def load(self):
        """Load the model on the selected GPU while showing the progress."""
        c = self.cfg
        # NVML numbers the GPUs in PCI bus order; make CUDA do the same.
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(c.gpu_index)

        view = LoadView(self.log_path, self.stages())
        try:
            with Live(view, console=console, refresh_per_second=8, transient=True,
                      redirect_stdout=False, redirect_stderr=False):
                with self.capture():
                    import torch
                    from transformers import TextStreamer
                    from seqmoe.inference.engine import SeqMoEInfer
                    self.torch = torch
                    self.streamer_cls = _make_streamer_cls(TextStreamer)
                    self.infer = SeqMoEInfer(
                        model_path=c.model_path,
                        num_slots=c.num_slots or 0,
                        predictor_file_list=c.predictor_paths if c.offload else [],
                        # Unused without prefetching, but must be positive.
                        preds_topk=c.preds_topk or 1,
                        preds_times=c.preds_times or 0,
                        device="cuda:0",
                        is_offloading=bool(c.offload),
                        is_prefetch=bool(c.prefetch),
                        predictor_dtype=getattr(torch, c.predictor_dtype),
                        is_interval_rollout=bool(c.interval_rollout),
                        max_new_tokens=c.max_new_tokens,
                        is_do_sample=bool(c.do_sample),
                        is_e2e_use_cuda_graph=bool(c.e2e_cuda_graph),
                        is_offloadcg_use_torch_compile=bool(c.offloadcg_compile),
                        max_static_cache_len=c.max_static_cache_len,
                    )
        finally:
            view.close()

    # ── Single request ────────────────────────────────────────────────────────

    def request(self, data_id: str, messages: List[Dict], system_lines: int = 4, chat: bool = False):
        """Run one request, streaming the reply and reporting its metrics.

        Args:
            data_id: Title of the request in the run log.
            messages: The whole prompt or, with `chat`, the new messages of this turn.
            system_lines: Number of lines of the system prompt to display.
            chat: Whether to continue the current conversation.
        """
        c = self.cfg
        tok = self.infer.tokenizer
        prompt = self.infer.history_messages + messages if chat else messages
        prompt_ids = self.infer.render_prompt(prompt)
        prompt_len = len(prompt_ids)

        render_input(messages, system_lines=system_lines)

        # Checked here because the runtime uses an assert, which PYTHONOPTIMIZE disables.
        budget = min(c.max_new_tokens, c.max_static_cache_len - prompt_len)
        if budget < 1:
            notice(f"Skipped: the prompt ({prompt_len:,} tokens) does not fit in MAX_STATIC_CACHE_LEN "
                   f"({c.max_static_cache_len:,})." + (" Type /new to start a new session." if chat else ""),
                   style=ERROR)
            console.print()
            return
        self.infer.max_new_tokens = budget

        renderer = StreamRenderer(think_open=tok.decode(prompt_ids[-4:]).rstrip().endswith("<think>"),
                                  harmony=self.infer.harmony is not None)
        renderer.begin()
        status = PrefillStatus(prompt_len)
        streamer = self.streamer_cls(tok, renderer, on_first=status.stop)
        status.start()
        truncated = False
        try:
            with self.capture():
                if chat:
                    *_, prof, truncated = self.infer.chat(messages, return_profiling=True, streamer=streamer)
                else:
                    *_, prof = self.infer.single_decode(messages, return_profiling=True, streamer=streamer)
        finally:
            status.stop()
            renderer.end()

        rec = {
            "num_input": prof["num_input"],
            "num_response": prof["num_response"],
            "decode_tps": prof["decode_tps"],
            "decode_hit_rate": prof["decode_hit_rate"],
            "decode_recall": prof["decode_recall"],
            **self.mem_stats(),
        }
        self.records.append(rec)
        self.run_log.request(data_id, rec)
        render_metrics(rec, self.weights_bytes)
        if truncated:
            # A budget below MAX_NEW_TOKENS was limited by the free space in the KV cache.
            if budget < c.max_new_tokens:
                reason = f"ran past MAX_STATIC_CACHE_LEN ({c.max_static_cache_len:,} tokens, conversation included)"
                advice = "Type /new to start a new session."
            else:
                reason = f"ran past MAX_NEW_TOKENS ({c.max_new_tokens:,} tokens)"
                advice = "To allow longer replies, start SeqMoE with a larger MAX_NEW_TOKENS."
            notice(f"This reply {reason}, so the turn was discarded: neither your message nor the reply "
                   f"is kept in the conversation. {advice}")
            console.print()

    # ── Modes ─────────────────────────────────────────────────────────────────

    def chat_help(self):
        rows = [
            ("Enter", "send the message"),
            ("Ctrl+J / Alt+Enter", "insert a newline"),
            ("↑ / ↓", "browse earlier prompts"),
            ("/new", "start a new session, after this session's summary"),
            ("/stats", "averages over this session so far"),
            ("/exit", "quit (also Ctrl+C or Ctrl+D), with this session's summary"),
        ]
        for k, v in rows:
            console.print(Text.assemble((f"    {k:<20}", "bold"), (v, MUTED)))
        console.print()

    def new_session(self):
        """Print the summary of the current conversation and start a new one.

        The records are cleared, so each summary covers a single conversation.
        """
        if self.records:
            self.run_log.summary(self.records)
            render_summary(self.records, self.weights_bytes)
        self.records = []
        self.infer.new_chat()
        console.print()
        console.print(Rule(Text(" New session ", style="bold"), align="left", style=SUBTLE))
        console.print()

    def chat_loop(self):
        console.print(Text.assemble((f"{BULLET} ", ACCENT), ("Chat with ", "bold"), (self.cfg.model, f"bold {ACCENT}")))
        console.print(Text(f"  {ELBOW} Messages continue one conversation; /new starts a new session. "
                           f"Type /help for commands.", style=MUTED))
        console.print()
        chat = ChatInput()
        n_session, n_turn = 1, 0
        while True:
            text = chat.read()
            if text is None:
                return
            msg = text.strip()
            if not msg:
                continue
            if msg.startswith("/"):
                cmd = msg.split()[0].lower()
                if cmd in ("/exit", "/quit"):
                    return
                if cmd == "/new":
                    self.new_session()
                    n_session, n_turn = n_session + 1, 0
                    continue
                if cmd == "/stats":
                    if self.records:
                        render_summary(self.records, self.weights_bytes)
                        console.print()
                    else:
                        notice("No requests yet.", style=MUTED, sign="·")
                        console.print()
                    continue
                if cmd == "/help":
                    self.chat_help()
                    continue
                notice(f"Unknown command {cmd}. Type /help for the list.")
                console.print()
                continue
            messages = [{"role": "user", "content": msg}]
            # The history is empty at the start and stays empty if the first turn is discarded.
            if not self.infer.history_messages:
                messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
            n_turn += 1
            self.request(f"[session {n_session} · turn {n_turn}]", messages, system_lines=1, chat=True)

    def dataset_loop(self):
        c = self.cfg
        rows = catalog.load_dataset_rows(c.dataset_path, c.max_test_num)
        n = len(rows)
        console.print(Text.assemble((f"{BULLET} ", ACCENT), ("Dataset ", "bold"), (c.dataset, f"bold {ACCENT}"),
                                    (f"   {n} request{'s' if n != 1 else ''} · Ctrl+C stops and reports", MUTED)))
        console.print()
        for i, row in enumerate(rows, 1):
            name = row.get("dataset_name", "")
            console.print(Rule(Text(f" [{i}/{n}] {name} ", style="bold"), align="left", style=SUBTLE))
            self.request(f"[{i}/{n}] {name}", row["messages"])

    def api_loop(self):
        c = self.cfg
        with self.capture():
            from seqmoe.inference.openai_api import ApiServer
            server = ApiServer(self.infer, c.model, self.api_sock)
            self.api_sock = None    # now owned by the server
            server.start()
        where = "  (all network interfaces)" if c.api_host == "0.0.0.0" else ""
        console.print(Text.assemble((f"{BULLET} ", ACCENT), ("Serving ", "bold"), (c.model, f"bold {ACCENT}"),
                                    ("  at ", MUTED), (c.api_url, "bold"), (where, MUTED)))
        console.print(Text(f"  {ELBOW} OpenAI-compatible: base_url={c.api_url}, model={c.model}. Requests run one "
                           f"at a time, in order of arrival; Ctrl+C stops and reports.", style=MUTED))
        console.print(Text(f"    curl {c.api_url}/chat/completions -H 'Content-Type: application/json' "
                           f"-d '{{\"model\": \"{c.model}\", \"messages\": [{{\"role\": \"user\", "
                           f"\"content\": \"Hello\"}}]}}'", style=SUBTLE))
        console.print()
        hooks = ApiConsole(self)
        try:
            while True:
                job = None
                try:
                    with Live(WorkingLine(f"Waiting for requests on {c.api_url}", "ctrl+c to stop"), console=console,
                              transient=True, refresh_per_second=8, redirect_stdout=False, redirect_stderr=False):
                        while job is None:
                            job = server.next_job(timeout=0.25)
                except KeyboardInterrupt:
                    notice("Server stopped.", style=MUTED, sign="·")
                    return
                with self.capture():
                    server.run_job(job, hooks)
        finally:
            with self.capture():
                server.shutdown()

    def bind_api_socket(self):
        c = self.cfg
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((c.api_host, c.api_port))
        except OSError:
            sock.close()
            raise
        self.api_sock = sock

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def close(self):
        """Release the model and its GPU memory."""
        if self.infer is None:
            return
        try:
            with Live(WorkingLine("Releasing GPU memory"), console=console, transient=True,
                      refresh_per_second=15, redirect_stdout=False, redirect_stderr=False):
                with self.capture():
                    self.infer.close()
        except KeyboardInterrupt:
            pass
        except Exception:
            traceback.print_exc()
        self.infer = None

    def banner(self):
        """Clear the screen and print a card with the main settings of the session."""
        c = self.cfg
        console.clear()
        grid = Table.grid(padding=(0, 2))
        grid.add_column(no_wrap=True, style=MUTED)
        grid.add_column(overflow="fold")
        mode = {"dataset": f"Dataset · {c.dataset}", "api": f"API · {c.api_url}"}.get(c.mode, MODE_NAMES.get(c.mode))
        rows = [
            ("mode", mode),
            ("model", c.model),
            ("runtime", "offload" if c.offload else "full load"),
            ("gpu", f"GPU {c.gpu_index} · {c.gpu_name}"),
            ("logs", rel(self.run_log.path)),
        ]
        for k, v in rows:
            grid.add_row(f"{k}:", Text(v, style="bold" if k in ("mode", "model") else ""))
        card = Group(
            Text.assemble((f"{SPARK} ", f"bold {ACCENT}"), ("SeqMoE", f"bold {ACCENT}")),
            Text(""),
            grid,
        )
        console.print(Panel(card, box=box.ROUNDED, border_style=SUBTLE, padding=(0, 1), expand=False))
        console.print()

    def run(self) -> int:
        """Run the session and return the exit code of the process."""
        self.banner()
        try:
            if self.cfg.mode == "api":
                try:
                    self.bind_api_socket()
                except OSError as e:
                    notice(f"Cannot listen on {self.cfg.api_host}:{self.cfg.api_port}: {e.strerror or e}. "
                           f"Start again and pick another API_PORT.", style=ERROR)
                    return 1
            try:
                self.load()
            except KeyboardInterrupt:
                notice("Loading cancelled.")
                return 130
            except Exception as e:
                self.show_error("SeqMoE failed to load", e)
                return 1

            code = 0
            try:
                if self.cfg.mode == "chat":
                    self.chat_loop()
                elif self.cfg.mode == "api":
                    self.api_loop()
                else:
                    self.dataset_loop()
            except KeyboardInterrupt:
                console.print()
                notice("Interrupted.")
                code = 130
            except Exception as e:
                console.print()
                self.show_error("Request failed", e)
                code = 1
            finally:
                if self.records:
                    self.run_log.summary(self.records)
                    render_summary(self.records, self.weights_bytes)
            return code
        finally:
            if self.api_sock is not None:
                self.api_sock.close()
                self.api_sock = None
            self.close()
            self.restore_stderr()
            self.run_log.close()
            self.log.close()
            if not self.keep_lib_log:
                try:
                    os.remove(self.log_path)
                except OSError:
                    pass
            console.print(Text("  Bye.", style=MUTED))


def _clip_messages(messages: List[Dict], max_lines: int = 8, max_chars: int = 800) -> List[Dict]:
    """Return copies of `messages` shortened for display."""
    out = []
    for m in messages:
        content = str(m.get("content") or "")
        lines = content.splitlines()
        cut = "\n".join(lines[:max_lines])[:max_chars]
        if len(cut) < len(content.rstrip()):
            rest = len(lines) - len(cut.splitlines())
            cut += f"\n… (+{rest} more line{'s' if rest != 1 else ''})" if rest > 0 else " …"
        out.append({"role": m.get("role", "?"), "content": cut})
    return out


class ApiConsole:
    """`ApiHooks` implementation that displays and logs the API requests.

    Each request is shown like a chat turn: the messages added since the last reply, the streamed
    output and the metrics.
    """

    def __init__(self, session: Session):
        self.s = session
        self.renderer: Optional[StreamRenderer] = None
        self.status: Optional[PrefillStatus] = None

    def on_begin(self, job):
        msgs = job.messages
        last = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), default=-1)
        tail = msgs[last + 1:] or msgs[-1:]
        head = f" [#{job.num}] {datetime.now():%H:%M:%S} · {len(msgs)} message{'s' if len(msgs) != 1 else ''}"
        if job.stream:
            head += " · stream"
        console.print(Rule(Text(head + " ", style="bold"), align="left", style=SUBTLE))
        if job.ignored:
            notice("Ignored: " + ", ".join(job.ignored), style=MUTED, sign="·")
        render_input(_clip_messages(tail), system_lines=1)

    def on_prefill(self, job, prompt_ids):
        tail = self.s.infer.tokenizer.decode(prompt_ids[0, -4:])
        self.renderer = StreamRenderer(think_open=tail.rstrip().endswith("<think>"),
                                       harmony=self.s.infer.harmony is not None)
        self.renderer.begin()
        self.status = PrefillStatus(prompt_ids.shape[-1])
        self.status.start()

    def on_first_token(self, job):
        self.status.stop()

    def on_text(self, job, text: str):
        self.renderer.write(text)

    def _end_output(self):
        if self.status is not None:
            self.status.stop()
        if self.renderer is not None:
            self.renderer.end()
        self.status = self.renderer = None

    def on_done(self, job, result):
        self._end_output()
        prof = result.profiling
        rec = {
            "num_input": prof["num_input"],
            "num_response": prof["num_response"],
            "decode_tps": prof["decode_tps"],
            "decode_hit_rate": prof["decode_hit_rate"],
            "decode_recall": prof["decode_recall"],
            **self.s.mem_stats(),
        }
        self.s.records.append(rec)
        self.s.run_log.request(f"[api #{job.num}] {job.id}", rec)
        render_metrics(rec, self.s.weights_bytes)
        line = f"finish_reason: {result.finish_reason}"
        if result.tool_calls:
            line += " · tool calls: " + ", ".join(result.tool_calls)
        notice(line, style=MUTED, sign="·")
        if result.stop is not None:
            notice(f"Cut at the stop string {result.stop!r}; the runtime cannot stop early, so generation ran on "
                   f"past it.", style=MUTED, sign="·")
        if result.disconnected:
            notice("The client disconnected before the reply was ready; it was dropped.")
        console.print()

    def on_error(self, job, status: int, message: str):
        self._end_output()
        # Errors 500 and 503 end the session, which reports them itself.
        if status == 400:
            notice(f"Rejected (400): {message}", style=ERROR)
            console.print()

    def on_skipped(self, job):
        notice(f"[#{job.num}] skipped: its client disconnected while it was queued.", style=MUTED, sign="·")
        console.print()


def run_session(cfg: Config) -> int:
    """Run the session in a child process and return its exit code.

    The child is started as `python -m seqmoe --session <config> <library log>`. If a signal kills
    it, the end of the library output is shown.
    """
    fd, log_path = tempfile.mkstemp(prefix="infer_eval_lib_", suffix=".log")
    os.close(fd)
    fd, cfg_path = tempfile.mkstemp(prefix="infer_eval_cfg_", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(asdict(cfg), f)
    try:
        tty = termios.tcgetattr(sys.stdin.fileno())
    except (termios.error, OSError, ValueError):
        tty = None

    try:
        proc = subprocess.Popen([sys.executable, "-m", "seqmoe", "--session", cfg_path, log_path])
        while True:
            # The child is in the same process group, so it receives Ctrl+C and handles it.
            try:
                code = proc.wait()
                break
            except KeyboardInterrupt:
                continue
    finally:
        try:
            os.remove(cfg_path)
        except OSError:
            pass

    if code >= 0:
        return code
    # A crashed child may leave the terminal in raw mode with a hidden cursor.
    if tty is not None:
        try:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSANOW, tty)
        except (termios.error, OSError):
            pass
    console.show_cursor(True)
    console.print()
    sig = -code
    try:
        name = f"{signal.Signals(sig).name} ({signal.strsignal(sig)})"
    except ValueError:
        name = f"signal {sig}"
    error_panel("SeqMoE crashed",
                [Text(f"The process was killed by {name}.", style=f"bold {ERROR}")],
                log_tail(log_path, 60), "End of the library output (last 60 lines):", log_path)
    return 128 + sig


def session_main(cfg_path: str, log_path: str) -> int:
    """Run the session in the child process started by `run_session`."""
    with open(cfg_path) as f:
        cfg = Config(**json.load(f))
    # On a fatal signal, dump the Python stack of every thread to stderr, i.e. the library log.
    faulthandler.enable(all_threads=True)
    return Session(cfg, log_path).run()


def _make_streamer_cls(TextStreamer):
    """Create the display streamer, a subclass of the lazily imported `TextStreamer`.

    It keeps special tokens, writes to a `StreamRenderer` instead of stdout and calls `on_first`
    when the first generated token arrives.
    """

    class DisplayStreamer(TextStreamer):
        """Streamer that displays the reply in the console."""

        def __init__(self, tokenizer, renderer: StreamRenderer, on_first=None):
            super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=False)
            self.renderer = renderer
            self.on_first = on_first

        def put(self, value):
            if not self.next_tokens_are_prompt and self.on_first is not None:
                cb, self.on_first = self.on_first, None
                cb()
            super().put(value)

        def on_finalized_text(self, text: str, stream_end: bool = False):
            if text:
                self.renderer.write(text)

    return DisplayStreamer
