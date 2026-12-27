import pytest

from seqmoe.cli import runinfo
from seqmoe.cli.runinfo import config_rows, environment_rows
from seqmoe.cli.session import LoadView, RunLog, _clip_messages, log_tail
from seqmoe.cli.wizard import Config

from .conftest import MODEL
from .test_render import record

STAGES = [("weights", None), ("offload", "Offloading to Host"), ("capture", "Capturing Decode CUDA Graphs")]


@pytest.fixture
def config(project) -> Config:
    project.add_model()
    return Config(mode="chat", model=MODEL, offload=1, predictors=project.add_predictors((0, 24), (24, 48)),
                  num_slots=2880, gpu_uuid="GPU-none", gpu_index=0, gpu_name="Fake GPU")


def test_run_log(tmp_path, config):
    path = tmp_path / "run.log"
    log = RunLog(str(path), weights=None)
    log.header(config)
    log.request("[1/2] MATH", record())
    log.summary([record(decode_tps=100.0), record(decode_tps=300.0)])
    log.close()
    text = path.read_text()

    assert text.startswith("Configuration\n")
    assert "\nEnvironment\n" in text
    assert "[1/2] MATH\n  Prefill length       1,234 tokens\n" in text
    assert "Summary · 2 requests" in text
    assert "Avg decoding throughput  200.00 tokens/s" in text


def test_config_rows_list_the_predictor_files(config):
    rows = config_rows(config)
    index = next(i for i, (title, _) in enumerate(rows) if title == "Predictors")

    assert [value for _, value in rows[index + 1:index + 3]] == config.predictors
    assert "Dataset" not in dict(rows)


def test_environment_rows_omit_what_cannot_be_read(config, monkeypatch):
    monkeypatch.setattr(runinfo, "_cpu", lambda: 1 / 0)
    monkeypatch.setenv("SEQMOE_EXT_VERBOSE", "1")
    rows = dict(environment_rows(config))

    assert "CPU" not in rows
    assert "torch" in rows
    assert rows["SEQMOE_EXT_VERBOSE"] == "1"


def test_load_view_follows_the_progress_bars(tmp_path):
    path = tmp_path / "lib.log"
    path.touch()
    view = LoadView(str(path), STAGES)
    with open(path, "a") as log:
        log.write("Loading checkpoint shards: 3/16\r")
        log.flush()
        view.poll()
        assert (view.cur, view.progress()) == (0, "3/16")

        # The keyword of the next stage arrives in two reads.
        log.write("\nOffloading to ")
        log.flush()
        view.poll()
        assert view.cur == 0
        log.write("Host and Update Ref Experts:  10%| 5/48\r")
        log.flush()
        view.poll()
        assert (view.cur, view.progress()) == (1, "5/48")
    view.close()


def test_log_tail_drops_ansi_codes_and_stale_progress(tmp_path):
    path = tmp_path / "lib.log"
    path.write_bytes(b"first\n\n\x1b[31mred\x1b[0m\nprogress 1/3\rprogress 3/3\n")

    assert log_tail(str(path), 10) == "first\nred\nprogress 3/3"
    assert log_tail(str(path), 1) == "progress 3/3"
    assert log_tail(str(tmp_path / "missing.log"), 10) == ""


def test_clip_messages():
    long, short = _clip_messages([
        {"role": "user", "content": "\n".join(f"line {i}" for i in range(20))},
        {"role": "assistant", "content": None},
    ])

    assert long["content"].endswith("line 7\n… (+12 more lines)")
    assert short == {"role": "assistant", "content": ""}
