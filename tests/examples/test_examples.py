import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"
SCRIPTS = sorted(p.name for p in EXAMPLES_DIR.glob("*.py") if p.name not in ("engine_args.py", "quickstart.py"))


def load_example(name: str):
    spec = importlib.util.spec_from_file_location(f"examples_{name}", EXAMPLES_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("script", SCRIPTS)
def test_help(script, tmp_path):
    """Every example starts from any directory and documents its options."""
    result = subprocess.run([sys.executable, str(EXAMPLES_DIR / script), "--help"], cwd=tmp_path,
                            capture_output=True, text=True, env={**os.environ, "COLUMNS": "100"})
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("usage:")


def test_readme_lists_every_example():
    readme = (EXAMPLES_DIR / "README.md").read_text(encoding="utf-8")
    for path in EXAMPLES_DIR.glob("*.py"):
        assert f"({path.name})" in readme


@pytest.fixture
def engine_args(monkeypatch, tmp_path):
    """The helper module, with an empty predictor directory and an engine that records its arguments."""
    module = load_example("engine_args")
    monkeypatch.setattr(module, "PREDICTOR_DIR", tmp_path)
    monkeypatch.setattr(module.seqmoe, "SeqMoEInfer", lambda **kwargs: SimpleNamespace(**kwargs), raising=False)
    return module


def create(engine_args, *argv):
    import argparse

    parser = argparse.ArgumentParser()
    engine_args.add_engine_args(parser)
    return engine_args.create_engine(parser.parse_args(list(map(str, argv))))


def test_engine_args_find_the_predictors_of_the_model(engine_args, tmp_path):
    model = tmp_path / "Qwen3-30B-A3B-Thinking-2507"
    model.mkdir()
    for name in ("Qwen3-30B-A3B-Thinking-2507.24.48", "Qwen3-30B-A3B-Thinking-2507.0.24",
                 "Qwen3-30B-A3B-Thinking-2507-FP8.0.24"):
        (tmp_path / f"SeqMoE.Predictor.{name}.x.pt").touch()
    engine = create(engine_args, "--model", model)

    assert [Path(p).name for p in engine.predictor_file_list] == [
        "SeqMoE.Predictor.Qwen3-30B-A3B-Thinking-2507.0.24.x.pt",
        "SeqMoE.Predictor.Qwen3-30B-A3B-Thinking-2507.24.48.x.pt"]
    assert (engine.num_slots, engine.is_offloading) == (2765, True)
    assert (engine.preds_topk, engine.preds_times, engine.is_interval_rollout) == (10, 6, True)

    engine = create(engine_args, "--model", model, "--num-slots", 922)
    assert (engine.num_slots, engine.preds_topk, engine.preds_times, engine.is_interval_rollout) == (922, 6, 4, False)


@pytest.mark.parametrize("model, other", [("", "-FP8"), ("-FP8", "")])
def test_engine_args_use_the_predictors_of_another_precision(engine_args, tmp_path, model, other):
    path = tmp_path / f"Qwen3-30B-A3B-Thinking-2507{model}"
    path.mkdir()
    predictor = tmp_path / f"SeqMoE.Predictor.Qwen3-30B-A3B-Thinking-2507{other}.0.48.x.pt"
    predictor.touch()
    assert create(engine_args, "--model", path).predictor_file_list == [str(predictor)]


def test_engine_args_report_what_is_missing(engine_args, tmp_path):
    with pytest.raises(SystemExit, match="Unsupported model"):
        create(engine_args, "--model", tmp_path / "Unknown")
    model = tmp_path / "GPT-OSS-120B"
    with pytest.raises(SystemExit, match="does not exist"):
        create(engine_args, "--model", model)
    model.mkdir()
    with pytest.raises(SystemExit, match="--predictors"):
        create(engine_args, "--model", model)
    assert create(engine_args, "--model", model, "--full-load").predictor_file_list == []
