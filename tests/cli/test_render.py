import math

import pytest

from seqmoe.cli import render
from seqmoe.cli.render import StreamRenderer, fmt_hit, fmt_mem, fmt_recall_line, mean_recall

GiB = 1024 ** 3


def record(**overrides) -> dict:
    return {
        "num_input": 1234, "num_response": 56, "decode_tps": 100.0, "decode_hit_rate": 0.9,
        "decode_recall": {8: 0.5, 9: 0.75}, "allocated": 10 * GiB, "reserved": 12 * GiB,
        "weight_mem": 8 * GiB, "kv_mem": GiB, **overrides,
    }


def stream(chunks, output, **kwargs) -> str:
    renderer = StreamRenderer(**kwargs)
    renderer.begin()
    for chunk in chunks:
        renderer.write(chunk)
    renderer.end()
    return output.getvalue()


def test_reasoning_has_a_gutter_and_the_answer_has_none(output):
    text = stream(["plan\nmore", "</think>", "\nanswer"], output, think_open=True)

    assert "  │ <think>\n  │ plan\n  │ more</think>\n  answer\n" in text


def test_special_token_split_across_chunks(output):
    text = stream(["plan</th", "ink>", "\nanswer<", " 5"], output, think_open=True)

    assert "  │ plan</think>\n" in text
    assert "  answer< 5" in text


def test_long_lines_wrap_between_words(output):
    words = " ".join(["word"] * 60)
    lines = stream([words], output, think_open=False).splitlines()[1:]

    assert all(len(line) < 80 for line in lines)
    assert " ".join(" ".join(lines).split()) == words


def test_wide_characters_wrap_by_width(output):
    lines = stream(["专" * 100], output, think_open=False).splitlines()[1:]

    assert "".join(line.strip() for line in lines) == "专" * 100
    assert all(2 * len(line.strip()) + 2 < 80 for line in lines)


def test_harmony_channels(output):
    reply = ["<|channel|>analysis<|message|>think", "<|end|>", "<|start|>assistant<|channel|>final<|message|>",
             "answer<|return|>"]
    text = stream(reply, output, think_open=False, harmony=True)

    assert "\n  │ think\n" in text
    assert "\n  answer<|return|>" in text


def test_render_metrics(output):
    render.render_metrics(record(), weights=16 * GiB)
    text = output.getvalue()

    for expected in ("1,234 tokens", "56 tokens", "100.00 tokens/s", "90.00%", "50.00%", "75.00%",
                     "8.00 GiB  50.0% of the model weights"):
        assert expected in text


def test_metrics_without_offloading(output):
    render.render_metrics(record(decode_tps=math.nan, decode_hit_rate=None, decode_recall=None, kv_mem=None))
    assert "all experts resident on the GPU" in output.getvalue()


def test_summary_averages_ignore_missing_values(output):
    records = [record(decode_tps=100.0, decode_hit_rate=0.8), record(decode_tps=200.0, decode_hit_rate=1.0),
               record(decode_tps=math.nan, decode_hit_rate=None)]
    render.render_summary(records)
    text = output.getvalue()

    assert "Summary · 3 requests" in text
    assert "150.00 tokens/s" in text
    assert "90.00%" in text


def test_mean_recall():
    records = [record(decode_recall={8: 0.5}), record(decode_recall={8: 1.0}), record(decode_recall=None)]
    assert mean_recall(records) == {8: 0.75}
    assert mean_recall([record(decode_recall=None)]) is None


def test_formatters():
    assert fmt_hit(0.98765).plain == "98.77%"
    assert fmt_recall_line({8: 0.5, 9: 1.0}) == "top-8 50.00%  top-9 100.00%"
    assert fmt_recall_line(None) == "—"
    assert fmt_mem(None, GiB).plain == "—"
    assert fmt_mem(GiB, None).plain == "1.00 GiB"


@pytest.mark.parametrize("seconds, expected", [(5.9, "5s"), (59, "59s"), (61, "1m 01s")])
def test_elapsed(seconds, expected):
    assert render.elapsed(seconds) == expected
