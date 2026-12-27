"""Welcome screen: the SeqMoE pixel logo with a gradient and a soft drop shadow."""
from rich.align import Align
from rich.console import Group
from rich.panel import Panel
from rich.text import Text
from rich import box

from .theme import console, GRADIENT, SUBTLE, ACCENT, SUCCESS, SPARK, lerp_color, hint_text

TAGLINE = "Toward Full-Load Performance via Predictive and Graph-Compatible MoE Offloading"
TAGLINE_SPLIT = ("Toward Full-Load Performance via", "Predictive and Graph-Compatible MoE Offloading")

# Glyphs 5 pixels wide: rows 0-6 span the cap height, rows 7-8 the descender.
_GLYPHS = {
    "S": [".####", "#....", "#....", ".###.", "....#", "....#", "####.", ".....", "....."],
    "e": [".....", ".....", ".###.", "#...#", "#####", "#....", ".####", ".....", "....."],
    "q": [".....", ".....", ".####", "#...#", "#...#", "#...#", ".####", "....#", "....#"],
    "M": ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#", ".....", "....."],
    "o": [".....", ".....", ".###.", "#...#", "#...#", "#...#", ".###.", ".....", "....."],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####", ".....", "....."],
}


def logo(word: str = "SeqMoE") -> Text:
    """Render `word` as pixel art with a gradient and a drop shadow.

    Each pixel is two terminal cells wide, which makes it roughly square. The shadow is the same
    shape shifted one cell right and one row down.
    """
    rows = len(_GLYPHS["S"])
    pixels = ["".join(_GLYPHS[ch][r] + "." for ch in word).rstrip(".") for r in range(rows)]
    width = max(len(p) for p in pixels) * 2 + 1
    filled = [[False] * width for _ in range(rows + 1)]
    for r, line in enumerate(pixels):
        for x, p in enumerate(line):
            if p == "#":
                filled[r][2 * x] = filled[r][2 * x + 1] = True

    text = Text()
    for r in range(rows + 1):
        line = Text()
        for c in range(width):
            if filled[r][c]:
                line.append("█", style=lerp_color(GRADIENT, c / (width - 1)))
            elif r > 0 and c > 0 and filled[r - 1][c - 1]:
                line.append("░", style=SUBTLE)
            else:
                line.append(" ")
        line.rstrip()
        text.append_text(line)
        if r < rows:
            text.append("\n")
    return text


def tagline(width: int) -> Text:
    lines = (TAGLINE,) if width >= len(TAGLINE) + 8 else TAGLINE_SPLIT
    return Text("\n".join(lines), style=f"italic {SUCCESS}", justify="center")


def show_welcome():
    console.clear()
    width = console.width
    header = Text.assemble((f"{SPARK} ", f"bold {ACCENT}"), ("Welcome to", "bold"))
    if width >= 80:
        art = Align.center(logo())
    else:
        art = Align.center(Text("S e q M o E", style=f"bold {ACCENT}"))
    body = Group(
        header,
        Text(""),
        art,
        Text(""),
        Align.center(tagline(width - 6)),
        Text(""),
    )
    console.print(Panel(body, box=box.ROUNDED, border_style=ACCENT, padding=(1, 2)))
    console.print()
    console.print(Align.center(hint_text([("enter", "to continue"), ("ctrl+c", "to quit")])))
