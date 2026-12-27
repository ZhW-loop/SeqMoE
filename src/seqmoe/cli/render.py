"""Rendering of a request: the input, the streamed output and the metrics."""
import math
import re
import threading
import time
from typing import Dict, List, Optional

from rich import box
from rich.cells import get_character_cell_size
from rich.panel import Panel
from rich.segment import Segment, Segments
from rich.style import Style
from rich.table import Table
from rich.text import Text

from .theme import (
    console, ACCENT, ACCENT_DARK, CYAN, MUTED, SUBTLE, THINK, WARNING,
    BULLET, ELBOW, USER_BAR, WARN_SIGN, shimmer,
)

GiB = 1024 ** 3

# Special tokens, printed verbatim in their own color.
_SPECIAL_RE = re.compile(r"(<\|[^<>|\s]{1,40}\|>|</?think>)")
_PIECE_RE = re.compile(r"[ \t\r\n]+|[^ \t\r\n]+")
_THINK_PREFIX = ("  │ ", SUBTLE)
_ANSWER_PREFIX = ("  ", "")


def _bar_block(role: str, body: Text, bar_color: str, role_style: str, role_width: int):
    """Print a conversation turn: the role and the wrapped body behind a vertical bar."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(no_wrap=True, width=role_width)
    grid.add_column(overflow="fold")
    grid.add_row(Text(role, style=role_style), body)
    bar = Segment(f"{USER_BAR} ", Style.parse(bar_color))
    segments = []
    for line in console.render_lines(grid, console.options.update(width=console.width - 2), pad=False):
        segments.append(bar)
        segments.extend(line)
        segments.append(Segment.line())
    console.print(Segments(segments))


def render_input(messages: List[Dict], system_lines: int = 4):
    """Print the input messages, cutting the system prompt to `system_lines` lines."""
    roles = [str(m.get("role", "?")) for m in messages]
    role_width = max(len(r) for r in roles) if roles else 4
    for m, role in zip(messages, roles):
        content = str(m.get("content", "")).strip("\n")
        if role == "system":
            lines = content.splitlines() or [""]
            body = Text("\n".join(lines[:system_lines]), style=MUTED)
            if len(lines) > system_lines:
                body.append(f"\n… (+{len(lines) - system_lines} more lines)", style=f"italic {SUBTLE}")
            _bar_block(role, body, SUBTLE, f"bold {MUTED}", role_width)
        else:
            _bar_block(role, Text(content), CYAN, f"bold {CYAN}", role_width)
    console.print()


class StreamRenderer:
    """Prints streamed text with a hanging indent.

    The reasoning inside <think>...</think> is dimmed and marked with a gutter. Special tokens are
    kept and highlighted.

    With `harmony`, the reply is a sequence of Harmony messages of the form
    `<|start|>role<|channel|>channel<|message|>text<|end|>`. Each header and each `<|end|>` is
    printed on its own line, and the analysis channel is shown as reasoning.
    """

    def __init__(self, think_open: bool, harmony: bool = False):
        self.in_think = think_open
        self.harmony = harmony
        # Header text read so far, None inside a message body.
        self.header: Optional[str] = "" if harmony else None
        self.width = max(console.width, 40)
        self.col = 0
        self.line_start = True
        self.wrapped = False
        self.carry = ""
        self.lock = threading.Lock()

    def begin(self):
        console.print(Text.assemble((f"{BULLET} ", ACCENT), ("Output", "bold")))
        if self.in_think:
            # The chat template opened the thinking block in the prompt, so show the tag here.
            self._emit("<think>", tag=True)
            self._emit("\n")

    def _prefix(self):
        return _THINK_PREFIX if self.in_think else _ANSWER_PREFIX

    def _wrap(self, out: Text):
        p, ps = self._prefix()
        out.append("\n")
        out.append(p, style=ps)
        self.col = len(p)
        self.wrapped = True

    def _emit(self, text: str, tag: bool = False):
        out = Text()
        style = ACCENT_DARK if tag else (f"italic {THINK}" if self.in_think else "")
        limit = self.width - 1
        # Wrap by word. Words that are overlong or contain wide (CJK) characters wrap by character.
        for piece in _PIECE_RE.findall(text):
            if piece[0] not in " \t\r\n" and not self.line_start:
                cells = sum(get_character_cell_size(c) for c in piece)
                if cells == len(piece) and self.col + cells > limit and cells <= limit - len(self._prefix()[0]):
                    self._wrap(out)
            for ch in piece:
                if ch == "\r":
                    continue
                if ch == "\n":
                    if self.line_start and self.in_think:
                        out.append(_THINK_PREFIX[0].rstrip(), style=_THINK_PREFIX[1])  # keep the gutter on blank lines
                    out.append("\n")
                    self.line_start, self.col, self.wrapped = True, 0, False
                    continue
                if self.line_start:
                    p, ps = self._prefix()
                    out.append(p, style=ps)
                    self.col, self.line_start = len(p), False
                if ch == " " and self.wrapped:
                    continue  # no leading space after an automatic wrap
                w = 4 if ch == "\t" else get_character_cell_size(ch)
                if self.col + w > limit:
                    self._wrap(out)
                    if ch == " ":
                        continue
                out.append("    " if ch == "\t" else ch, style=style)
                self.col += w
                self.wrapped = False
        if out:
            console.print(out, end="", soft_wrap=True)

    def write(self, text: str, final: bool = False):
        """Print the next piece of the reply. `final` flushes the text held back."""
        with self.lock:
            text = self.carry + text
            self.carry = ""
            if not final:
                # Hold back a possible start of a special token that is split across chunks.
                i = text.rfind("<")
                if i != -1 and ">" not in text[i:] and len(text) - i < 48:
                    text, self.carry = text[:i], text[i:]
            for part in _SPECIAL_RE.split(text):
                if not part:
                    continue
                if self.harmony:
                    self._write_harmony(part)
                elif _SPECIAL_RE.fullmatch(part):
                    self._emit(part, tag=True)
                    if part == "</think>":
                        self.in_think = False
                    elif part == "<think>":
                        self.in_think = True
                else:
                    self._emit(part)

    def _write_harmony(self, part: str):
        if part == "<|end|>":
            self.in_think = False
            if not self.line_start:
                self._emit("\n")
            self._emit(part, tag=True)
            self._emit("\n")
            self.header = ""
        elif part == "<|message|>":
            self._emit(part, tag=True)
            self._emit("\n")
            self.in_think = "<|channel|>analysis" in (self.header or "")
            self.header = None
        elif self.header is not None:
            self._emit(part, tag=True)
            self.header += part
        else:
            self._emit(part, tag=_SPECIAL_RE.fullmatch(part) is not None)

    def end(self):
        self.write("", final=True)
        with self.lock:
            if not self.line_start:
                console.print()
                self.line_start, self.col = True, 0
            console.print()


def _fmt_rate(rate: Optional[float]) -> Optional[str]:
    return None if rate is None else f"{rate * 100:.2f}%"


def fmt_hit(decode: Optional[float]) -> Text:
    if decode is None:
        return Text("— (all experts resident on the GPU)", style=MUTED)
    return Text(_fmt_rate(decode), style=f"bold {ACCENT}")


def fmt_recall(recall: Optional[Dict[int, float]], margin: int):
    """Format the top-K recalls as a table, split into blocks that fit the terminal width.

    Args:
        recall: K -> recall of the top-K predictions.
        margin: Width taken by the rest of the row.
    """
    if recall is None:
        return Text("—", style=MUTED)
    cells = [(f"top-{k}", _fmt_rate(v)) for k, v in recall.items()]
    width = max(len(s) for cell in cells for s in cell)
    per_block = max((console.width - margin + 2) // (width + 2), 1)
    n_blocks = math.ceil(len(cells) / per_block)
    per_block = math.ceil(len(cells) / n_blocks)    # blocks of equal size

    grid = Table.grid(padding=(0, 2))
    for _ in range(per_block):
        grid.add_column(no_wrap=True, width=width)
    for i in range(0, len(cells), per_block):
        heads, rates = zip(*cells[i:i + per_block])
        grid.add_row(*heads, style=MUTED)
        grid.add_row(*rates, style="bold")
    return grid


def fmt_recall_line(recall: Optional[Dict[int, float]]) -> str:
    """Format the top-K recalls on one line of plain text."""
    return "—" if recall is None else "  ".join(f"top-{k} {_fmt_rate(v)}" for k, v in recall.items())


def fmt_gib(nbytes: Optional[int]) -> Text:
    return Text("—", style=MUTED) if nbytes is None else Text(f"{nbytes / GiB:.2f} GiB", style="bold")


def fmt_mem(used: Optional[int], weights: Optional[int]) -> Text:
    """Format an amount of GPU memory, with its ratio to the size of the model weights."""
    if used is None:
        return Text("—", style=MUTED)
    # Style spans instead of the Text, whose base style would apply to the appended text too.
    cell = Text.assemble((f"{used / GiB:.2f} GiB", "bold"))
    if weights:
        cell.append_text(Text.assemble(("  ", ""), (f"{used / weights * 100:.1f}%", f"bold {ACCENT}"),
                                       (f" of the model weights ({weights / GiB:.2f} GiB)", MUTED)))
    return cell


def mem_rows(rec: Dict, weights: Optional[int]) -> List[tuple]:
    """Build the memory rows of a request.

    They show the GPU memory held by the PyTorch allocator, and the share of it taken by the model
    weights and by the KV cache.
    """
    return [
        ("Allocated memory", fmt_gib(rec.get("allocated"))),
        ("Reserved memory", fmt_gib(rec.get("reserved"))),
        ("Weight memory", fmt_mem(rec.get("weight_mem"), weights)),
        ("KV Cache memory", fmt_gib(rec.get("kv_mem"))),
    ]


def render_metrics(rec: Dict, weights: Optional[int] = None):
    """Print the metrics of one request."""
    tps = rec["decode_tps"]
    grid = Table.grid(padding=(0, 2))
    grid.add_column(no_wrap=True, style=SUBTLE)
    grid.add_column(no_wrap=True, style=MUTED)
    grid.add_column(no_wrap=True)
    rows = [
        ("Prefill length", Text(f"{rec['num_input']:,} tokens", style="bold")),
        ("Decoding length", Text(f"{rec['num_response']:,} tokens", style="bold")),
        ("Decoding throughput", Text("—", style=MUTED) if _nan(tps) else Text(f"{tps:.2f} tokens/s", style=f"bold {ACCENT}")),
        ("Expert hit rate", fmt_hit(rec["decode_hit_rate"])),
        ("Predictor recall", fmt_recall(rec["decode_recall"], margin=26)),
        *mem_rows(rec, weights),
    ]
    for i, (k, v) in enumerate(rows):
        grid.add_row(f"  {ELBOW}" if i == 0 else "", k, v)
    console.print(grid)
    console.print()


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _mean(xs) -> Optional[float]:
    xs = [x for x in xs if not _nan(x)]
    return sum(xs) / len(xs) if xs else None


def mean_recall(records: List[Dict]) -> Optional[Dict[int, float]]:
    """Average the top-K recalls over the requests, as a dict from K to recall."""
    recalls = [r["decode_recall"] for r in records if r["decode_recall"] is not None]
    return {k: _mean(r[k] for r in recalls) for k in recalls[0]} if recalls else None


def render_summary(records: List[Dict], weights: Optional[int] = None):
    """Print the memory after the last request and the averages over all requests.

    Every request has the same weight in the averages, whatever its length.
    """
    n = len(records)
    tps = _mean(r["decode_tps"] for r in records)
    hit_d = _mean(r["decode_hit_rate"] for r in records)

    grid = Table.grid(padding=(0, 3))
    grid.add_column(no_wrap=True, style=MUTED)
    grid.add_column(no_wrap=True)
    for k, v in mem_rows(records[-1] if records else {}, weights):
        grid.add_row(k, v)
    grid.add_row("Avg decoding throughput",
                 Text("—", style=MUTED) if tps is None else Text(f"{tps:.2f} tokens/s", style=f"bold {ACCENT}"))
    grid.add_row("Avg expert hit rate", fmt_hit(hit_d))
    grid.add_row("Avg predictor recall", fmt_recall(mean_recall(records), margin=32))
    console.print()
    console.print(Panel(grid, title=Text(f" Summary · {n} request{'s' if n != 1 else ''} ", style="bold"),
                        title_align="left", box=box.ROUNDED, border_style=ACCENT, padding=(1, 2), expand=False))


def elapsed(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60}m {sec % 60:02d}s" if sec >= 60 else f"{sec}s"


class WorkingLine:
    """Animated status line, e.g. `• Prefilling 1,234 tokens (3s · ctrl+c to interrupt)`."""

    def __init__(self, label: str, hint: str = ""):
        self.label = label
        self.hint = hint
        self.t0 = time.time()

    def __rich__(self):
        t = time.time() - self.t0
        tail = f"  ({elapsed(t)}" + (f" · {self.hint})" if self.hint else ")")
        return Text.assemble((f"{BULLET} ", CYAN)) + shimmer(self.label, t) + Text(tail, style=SUBTLE)


def notice(text: str, style: str = WARNING, sign: str = WARN_SIGN):
    console.print(Text(f"  {sign} {text}", style=style))
