"""Keyboard-driven input widgets built on prompt_toolkit.

Widgets render inline and erase themselves when done. The selection widgets return the chosen
value, or `BACK` when Esc is pressed. Ctrl+C raises KeyboardInterrupt, except in `ChatInput`.
"""
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings, merge_key_bindings
from prompt_toolkit.key_binding.defaults import load_key_bindings
from prompt_toolkit.layout import Dimension, HSplit, Layout, VSplit, Window, FormattedTextControl
from prompt_toolkit.layout.controls import BufferControl
from prompt_toolkit.layout.processors import Processor, Transformation
from prompt_toolkit.styles import Style

from .theme import (
    TERMINAL, ACCENT, ACCENT_LIGHT, CYAN, MUTED, SUBTLE, ERROR, WARNING, SUCCESS, INPUT_BORDER,
    POINTER, RADIO_ON, RADIO_OFF, CHECK, hints,
)


class _Back:
    """Type of the `BACK` sentinel."""

    def __repr__(self):
        return "BACK"


BACK = _Back()

STYLE = Style.from_dict({
    "pointer": f"{CYAN} bold",
    "sel": f"{ACCENT} bold",
    "opt": "",
    "desc": MUTED,
    "hint": MUTED,
    "warn": WARNING,
    "disabled": SUBTLE,
    "error": ERROR,
    "ok": SUCCESS,
    "check-on": f"{ACCENT} bold",
    "check-off": MUTED,
    "confirm": f"{ACCENT_LIGHT} bold",
    "typed": "bold",
    "cursor": CYAN,
    "placeholder": f"{SUBTLE} italic",
    "input.border": INPUT_BORDER,
    "input.prompt": f"{CYAN} bold",
})


@dataclass
class Option:
    """An entry of `select()` or `multiselect()`."""

    label: str
    value: Any = None
    desc: str = ""                 # dim line under the label
    hint: str = ""                 # dim text right of the label
    hint_style: str = "class:hint"
    disabled: bool = False


def _run(control_fn: Callable[[], list], kb: KeyBindings):
    """Run an inline application that displays the fragments returned by `control_fn`."""
    TERMINAL.flush()
    app = Application(
        layout=Layout(Window(FormattedTextControl(control_fn, show_cursor=False), dont_extend_height=True)),
        key_bindings=kb,
        style=STYLE,
        full_screen=False,
        erase_when_done=True,
        mouse_support=False,
    )
    app.ttimeoutlen = 0.05   # treat a lone Esc as a key, not as the start of an escape sequence
    app.timeoutlen = 0.05
    return app.run()


def _common_keys(kb: KeyBindings, allow_back: bool = True):
    @kb.add("c-c")
    def _(event):
        event.app.exit(exception=KeyboardInterrupt())

    if allow_back:
        @kb.add("escape", eager=True)
        def _(event):
            event.app.exit(result=BACK)


def _footer(pairs, allow_back: bool = True):
    pairs = [p for p in pairs if allow_back or p[0] != "esc"]
    return [("", "\n"), ("", "  ")] + hints(pairs)


def _option_lines(i: int, opt: Option, focused: bool, mark: Optional[list] = None):
    out = []
    if focused:
        out.append(("class:pointer", f"  {POINTER} "))
    else:
        out.append(("", "    "))
    if mark:
        out.extend(mark)
    if opt.disabled:
        out.append(("class:disabled", opt.label))
    else:
        out.append(("class:sel" if focused else "class:opt", opt.label))
    if opt.hint:
        out.append(("", "  "))
        out.append(("class:disabled" if opt.disabled else opt.hint_style, opt.hint))
    out.append(("", "\n"))
    if opt.desc:
        pad = "      " + ("  " if mark else "")
        for line in opt.desc.split("\n"):
            out.append(("class:disabled" if opt.disabled else "class:desc", f"{pad}{line}\n"))
    return out


def _step(options: Sequence[Option], idx: int, delta: int) -> int:
    """Return the next enabled index from `idx` in direction `delta`, wrapping around."""
    n = len(options)
    for k in range(1, n + 1):
        j = (idx + delta * k) % n
        if not options[j].disabled:
            return j
    return idx


def select(options: Sequence[Option], default: int = 0, allow_back: bool = True):
    """Ask for a single choice and return the value of the chosen option, or `BACK`."""
    assert any(not o.disabled for o in options), "select() needs an enabled option"
    state = {"idx": default if 0 <= default < len(options) and not options[default].disabled
             else _step(options, -1 if default <= 0 else default, 1)}

    def render():
        out = []
        for i, opt in enumerate(options):
            out.extend(_option_lines(i, opt, i == state["idx"]))
        out.extend(_footer([("↑/↓", "to navigate"), ("enter", "to select"), ("esc", "to go back")], allow_back))
        return FormattedText(out)

    kb = KeyBindings()
    _common_keys(kb, allow_back)

    @kb.add("up")
    @kb.add("k")
    def _(event):
        state["idx"] = _step(options, state["idx"], -1)

    @kb.add("down")
    @kb.add("j")
    @kb.add("tab")
    def _(event):
        state["idx"] = _step(options, state["idx"], 1)

    @kb.add("enter")
    def _(event):
        event.app.exit(result=options[state["idx"]].value)

    for d in range(1, min(len(options), 9) + 1):
        @kb.add(str(d))
        def _(event, d=d):
            if not options[d - 1].disabled:
                state["idx"] = d - 1

    return _run(render, kb)


def multiselect(options: Sequence[Option], selected: Optional[Sequence[int]] = None,
                validate: Optional[Callable[[List[Any]], Optional[str]]] = None,
                confirm_label: str = "Confirm selection"):
    """Ask for any number of choices, followed by a confirmation row.

    Args:
        options: The options to choose from.
        selected: Indices of the options selected at the start.
        validate: Returns an error message for a list of chosen values, or None to accept it.
        confirm_label: Label of the confirmation row.

    Returns:
        The list of chosen values, or `BACK`.
    """
    chosen = set(i for i in (selected or []) if 0 <= i < len(options) and not options[i].disabled)
    confirm = Option(confirm_label)
    rows = list(options) + [confirm]
    first = next((i for i, o in enumerate(options) if not o.disabled), len(options))
    state = {"idx": first, "error": ""}

    def values():
        return [options[i].value for i in sorted(chosen)]

    def render():
        out = []
        for i, opt in enumerate(options):
            on = i in chosen
            mark = [("class:check-on" if on else "class:check-off", f"{RADIO_ON if on else RADIO_OFF} ")]
            out.extend(_option_lines(i, opt, i == state["idx"], mark))
        focused = state["idx"] == len(options)
        out.append(("", "\n"))
        out.append(("class:pointer", f"  {POINTER} ") if focused else ("", "    "))
        out.append(("class:confirm" if focused else "class:opt", f"{CHECK} {confirm_label}"))
        out.append(("class:hint", f"  ({len(chosen)} selected)\n"))
        if state["error"]:
            out.append(("class:error", f"\n    {state['error']}\n"))
        out.extend(_footer([("↑/↓", "to navigate"), ("space", "to toggle"), ("enter", "to confirm"), ("esc", "to go back")]))
        return FormattedText(out)

    kb = KeyBindings()
    _common_keys(kb)

    @kb.add("up")
    @kb.add("k")
    def _(event):
        state["idx"] = _step(rows, state["idx"], -1)

    @kb.add("down")
    @kb.add("j")
    @kb.add("tab")
    def _(event):
        state["idx"] = _step(rows, state["idx"], 1)

    def toggle():
        i = state["idx"]
        if i < len(options) and not options[i].disabled:
            chosen.symmetric_difference_update({i})
            state["error"] = ""

    @kb.add("space")
    def _(event):
        toggle()

    @kb.add("enter")
    def _(event):
        if state["idx"] < len(options):
            toggle()
            return
        err = validate(values()) if validate else None
        if err:
            state["error"] = err
        else:
            event.app.exit(result=values())

    return _run(render, kb)


@dataclass
class Preset:
    """A suggested value of `number_input()`."""

    value: int
    note: str = ""


def number_input(presets: Sequence[Preset], default: Optional[int] = None,
                 validate: Optional[Callable[[int], Optional[str]]] = None,
                 unit: str = "", current: Optional[int] = None):
    """Ask for a number, either one of the presets or a typed value.

    Args:
        presets: The suggested values.
        default: The recommended value, marked "(default)" in the list. None shows no marker.
        validate: Returns an error message for a value, or None to accept it.
        unit: Unit shown after each preset.
        current: The previous choice, used as the initial selection. A value that is not a preset
            is prefilled as the custom value.

    Returns:
        The chosen number, or `BACK`.
    """
    presets = list(presets)
    start = current if current is not None else default
    idx = next((i for i, p in enumerate(presets) if p.value == start), None)
    buf = ""
    if idx is None:
        idx = next((i for i, p in enumerate(presets) if p.value == default), 0)
        if start is not None:
            buf = str(start)
    state = {"idx": idx, "buf": buf, "error": ""}
    width = max(len(f"{p.value:,}") for p in presets)

    def render():
        out = []
        typing = bool(state["buf"])
        for i, p in enumerate(presets):
            focused = (i == state["idx"]) and not typing
            out.append(("class:pointer", f"  {POINTER} ") if focused else ("", "    "))
            out.append(("class:sel" if focused else "class:opt", f"{p.value:>{width},}"))
            if unit:
                out.append(("class:hint", f" {unit}"))
            if p.note:
                out.append(("class:hint", f"   {p.note}"))
            if default is not None and p.value == default:
                out.append(("class:ok", "   (default)"))
            out.append(("", "\n"))
        out.append(("", "\n"))
        out.append(("class:pointer", f"  {POINTER} ") if typing else ("", "    "))
        out.append(("class:hint", "Custom value: "))
        if typing:
            out.append(("class:typed", state["buf"]))
            out.append(("class:cursor", "▏"))
        else:
            out.append(("class:placeholder", "type a number"))
        out.append(("", "\n"))
        if state["error"]:
            out.append(("class:error", f"\n    {state['error']}\n"))
        out.extend(_footer([("↑/↓", "for presets"), ("type", "a custom value"), ("enter", "to confirm"), ("esc", "to go back")]))
        return FormattedText(out)

    kb = KeyBindings()
    _common_keys(kb)

    @kb.add("up")
    def _(event):
        state["buf"], state["error"] = "", ""
        state["idx"] = (state["idx"] - 1) % len(presets)

    @kb.add("down")
    @kb.add("tab")
    def _(event):
        state["buf"], state["error"] = "", ""
        state["idx"] = (state["idx"] + 1) % len(presets)

    for d in "0123456789":
        @kb.add(d)
        def _(event, d=d):
            if len(state["buf"]) < 9:
                state["buf"] += d
                state["error"] = ""

    @kb.add("backspace")
    @kb.add("c-h")
    def _(event):
        state["buf"] = state["buf"][:-1]
        state["error"] = ""

    @kb.add("enter")
    def _(event):
        value = int(state["buf"]) if state["buf"] else presets[state["idx"]].value
        err = validate(value) if validate else None
        if err:
            state["error"] = err
        else:
            event.app.exit(result=value)

    return _run(render, kb)


def press_enter():
    """Wait for Enter. Ctrl+C raises KeyboardInterrupt."""
    kb = KeyBindings()
    _common_keys(kb, allow_back=False)

    @kb.add("enter")
    def _(event):
        event.app.exit(result=True)

    return _run(lambda: FormattedText([("", "")]), kb)


class _Placeholder(Processor):
    """Shows a dim placeholder text while the input is empty."""

    def __init__(self, text: str):
        self.text = text

    def apply_transformation(self, ti):
        if not ti.document.text and ti.lineno == 0:
            return Transformation([("class:placeholder", self.text)])
        return Transformation(ti.fragments)


class ChatInput:
    """Multi-line chat input box with history.

    Enter sends the message, Ctrl+J or Alt+Enter inserts a newline, and ↑/↓ browse the history.
    """

    HINTS = [("enter", "to send"), ("ctrl+j", "for newline"), ("/new", "for a new session"),
             ("/help", "for commands")]

    def __init__(self):
        self.history = InMemoryHistory()

    def read(self) -> Optional[str]:
        """Read one message. Returns None on Ctrl+C, or on Ctrl+D with an empty input."""
        TERMINAL.flush()
        buf = Buffer(history=self.history, multiline=True)
        kb = KeyBindings()

        @kb.add("enter")
        def _(event):
            buf.append_to_history()
            event.app.exit(result=buf.text)

        @kb.add("c-j")
        @kb.add("escape", "enter")
        def _(event):
            buf.insert_text("\n")

        @kb.add("c-c")
        def _(event):
            event.app.exit(result=None)

        @kb.add("c-d")
        def _(event):
            if not buf.text:
                event.app.exit(result=None)
            else:
                buf.delete()

        def edge(left: str, right: str):
            # `char` fills the window, so the line stretches to the terminal width.
            return VSplit([Window(width=1, height=1, char=left, style="class:input.border"),
                           Window(height=1, char="─", style="class:input.border"),
                           Window(width=1, height=1, char=right, style="class:input.border")])

        # The height follows the input, and the side borders fill it.
        side = lambda: Window(width=1, height=Dimension(min=1, preferred=1), char="│",
                              style="class:input.border")
        body = VSplit([
            side(),
            Window(FormattedTextControl([("class:input.prompt", " > ")]),
                   width=3, dont_extend_width=True, dont_extend_height=True),
            Window(BufferControl(buf, input_processors=[_Placeholder("Ask SeqMoE anything…")]),
                   wrap_lines=True, dont_extend_height=True),
            Window(width=1, dont_extend_height=True),
            side(),
        ])
        layout = HSplit([
            edge("╭", "╮"),
            body,
            edge("╰", "╯"),
            Window(FormattedTextControl(FormattedText([("", "  ")] + hints(self.HINTS))),
                   height=1),
        ])
        app = Application(
            layout=Layout(layout, focused_element=buf),
            key_bindings=merge_key_bindings([load_key_bindings(), kb]),
            style=STYLE,
            full_screen=False,
            erase_when_done=True,
            mouse_support=False,
        )
        app.ttimeoutlen = 0.05
        return app.run()
