"""Colors, symbols and the shared terminal console.

The console writes to a duplicate of the stdout descriptor made at import time, so its output
still reaches the terminal while stdout and stderr are redirected to a file (see
`session.Session.capture`).
"""
import os
import sys

from rich.console import Console
from rich.theme import Theme

# Palette: a warm primary accent (brand, key numbers, selections) and a cyan secondary accent
# (prompts, pointers, live status, user turns).
ACCENT = "#D97757"
ACCENT_LIGHT = "#F2B48C"
ACCENT_DARK = "#B65A3C"
CYAN = "#5FB7C9"
CYAN_LIGHT = "#B4E6F0"
CYAN_DIM = "#3F7F8C"
MUTED = "#8A8A8A"
SUBTLE = "#5F5F5F"
SUCCESS = "#5FB97A"
WARNING = "#E5B567"
ERROR = "#E06C75"
THINK = "#9A9A9A"
KEY = "#A8A8A8"            # key names in the hint lines
HINT_SEP = "#444444"       # the · between hints
INPUT_BORDER = "#6B6B6B"   # outline of the input box

GRADIENT = [ACCENT_DARK, ACCENT, "#E8956E", ACCENT_LIGHT]

# Symbols.
BULLET = "•"
ELBOW = "└"
SPARK = "✻"
POINTER = ">"
USER_BAR = "▌"
CHECK = "✔"
CROSS = "✘"
RADIO_ON = "◉"
RADIO_OFF = "◯"
WARN_SIGN = "⚠"

THEME = Theme({
    "accent": ACCENT,
    "accent.bold": f"bold {ACCENT}",
    "accent.light": ACCENT_LIGHT,
    "muted": MUTED,
    "subtle": SUBTLE,
    "ok": SUCCESS,
    "warn": WARNING,
    "err": ERROR,
    "think": f"italic {THINK}",
    "label": MUTED,
    "value": "bold",
    "tag": f"{ACCENT_DARK}",
})


def _open_terminal():
    try:
        return os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1, encoding="utf-8", errors="replace")
    except (OSError, ValueError, AttributeError):
        return sys.stdout


TERMINAL = _open_terminal()
console = Console(file=TERMINAL, theme=THEME, highlight=False, soft_wrap=False)


def hex_to_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def lerp_color(stops, t: float) -> str:
    """Return the color at position `t` in [0, 1] of a multi-stop gradient, as #rrggbb."""
    t = min(max(t, 0.0), 1.0)
    if len(stops) == 1:
        return stops[0]
    seg = t * (len(stops) - 1)
    i = min(int(seg), len(stops) - 2)
    f = seg - i
    a, b = hex_to_rgb(stops[i]), hex_to_rgb(stops[i + 1])
    r, g, bl = (round(a[k] + (b[k] - a[k]) * f) for k in range(3))
    return f"#{r:02x}{g:02x}{bl:02x}"


def shimmer(text: str, t: float, base: str = CYAN_DIM, peak: str = CYAN_LIGHT,
            spread: float = 5.0, period: float = 1.8):
    """Render `text` with a bright band sweeping across it, as of time `t` in seconds."""
    from rich.text import Text
    n = len(text)
    pos = (t % period) / period * (n + 2 * spread) - spread
    out = Text()
    for i, ch in enumerate(text):
        k = max(0.0, 1.0 - abs(i - pos) / spread)
        out.append(ch, style=lerp_color([base, peak], k))
    return out


def hints(pairs) -> list:
    """Build a line of key hints, e.g. `enter to select  ·  esc to go back`.

    Args:
        pairs: The (key, action) pairs to show.

    Returns:
        The line as prompt_toolkit (style, text) fragments.
    """
    out = []
    for i, (key, action) in enumerate(pairs):
        if i:
            out.append((HINT_SEP, "  ·  "))
        out.append((KEY, key))
        if action:
            out.append((SUBTLE, f" {action}"))
    return out


def hint_text(pairs):
    """Return the key hints of `hints()` as a rich Text."""
    from rich.text import Text
    return Text.assemble(*[(text, style) for style, text in hints(pairs)])
