import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from seqmoe.cli.widgets import BACK, ChatInput, Option, Preset, multiselect, number_input, select

UP, DOWN, ENTER, ESC, BACKSPACE = "\x1b[A", "\x1b[B", "\r", "\x1b", "\x7f"
CTRL_C, CTRL_D, CTRL_J = "\x03", "\x04", "\n"


@pytest.fixture
def keys():
    """Return a function that queues key presses for the next widget."""
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        yield lambda *presses: pipe.send_text("".join(presses))


def options(*disabled) -> list[Option]:
    return [Option(v, v, disabled=v in disabled) for v in "abc"]


@pytest.mark.parametrize("presses, expected", [
    ([ENTER], "a"), ([DOWN, ENTER], "b"), ([UP, ENTER], "c"), (["3", ENTER], "c"), ([ESC], BACK),
])
def test_select(keys, presses, expected):
    keys(*presses)
    assert select(options()) == expected


def test_select_skips_disabled_options(keys):
    keys(DOWN, ENTER)
    assert select(options("b")) == "c"
    keys(ENTER)
    assert select(options("a"), default=0) == "b"


def test_ctrl_c_interrupts(keys):
    keys(CTRL_C)
    with pytest.raises(KeyboardInterrupt):
        select(options())


def test_multiselect(keys):
    keys(" ", DOWN, DOWN, " ", DOWN, ENTER)
    assert multiselect(options()) == ["a", "c"]


def test_multiselect_keeps_asking_until_valid(keys):
    # Confirm without a selection, which is rejected, then select "c" and confirm again.
    keys(UP, ENTER, UP, " ", DOWN, ENTER)
    assert multiselect(options(), validate=lambda v: None if v else "Select one.") == ["c"]


@pytest.mark.parametrize("presses, expected", [
    ([ENTER], 20), ([DOWN, ENTER], 30), (["4", "5", ENTER], 45), (["4", "5", BACKSPACE, ENTER], 4), ([ESC], BACK),
])
def test_number_input(keys, presses, expected):
    keys(*presses)
    assert number_input([Preset(10), Preset(20), Preset(30)], default=20) == expected


def test_number_input_starts_from_the_current_value(keys):
    keys(ENTER)
    assert number_input([Preset(10), Preset(20)], default=20, current=17) == 17


def test_number_input_rejects_invalid_values(keys):
    keys("9", ENTER, BACKSPACE, "5", ENTER)
    assert number_input([Preset(1)], validate=lambda v: None if v < 9 else "Too large.") == 5


def test_chat_input(keys):
    keys("first", CTRL_J, "second", ENTER)
    assert ChatInput().read() == "first\nsecond"


@pytest.mark.parametrize("key", [CTRL_C, CTRL_D])
def test_chat_input_quits(keys, key):
    keys(key)
    assert ChatInput().read() is None
