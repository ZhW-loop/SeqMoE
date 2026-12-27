"""Fixtures of the console tests: a project directory with fake models, predictors and datasets."""
import io
import json
from pathlib import Path

import pytest
from rich.console import Console

from seqmoe.cli import catalog, render, wizard

MODEL = "Qwen3-30B-A3B-Thinking-2507"
MODEL_FP8 = f"{MODEL}-FP8"
QWEN3_CONFIG = {
    "num_hidden_layers": 48, "num_experts": 128, "num_experts_per_tok": 8, "hidden_size": 2048,
    "moe_intermediate_size": 768, "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
}


def predictor_name(start: int, end: int, model: str = MODEL) -> str:
    return f"SeqMoE.Predictor.{model}.{start}.{end}.math.4500.mamba2.3072.1024.3.128.True.pt"


class Project:
    """A project directory in the layout expected by `catalog`."""

    def __init__(self, root: Path):
        self.root = root
        self.models = root / "llm_models"
        self.predictors = root / "checkpoints"
        self.datasets = root / "dataset"

    def add_model(self, name: str = MODEL, config: dict | None = None, **overrides) -> Path:
        path = self.models / name
        path.mkdir(parents=True)
        (path / "config.json").write_text(json.dumps({**(config or QWEN3_CONFIG), **overrides}))
        return path

    def add_predictors(self, *ranges, model: str = MODEL) -> list[str]:
        self.predictors.mkdir(exist_ok=True)
        names = [predictor_name(start, end, model) for start, end in ranges]
        for name in names:
            (self.predictors / name).write_bytes(b"\0" * 1024)
        return names

    def add_dataset(self, name: str = "eval.jsonl", rows: list[dict] | None = None) -> Path:
        self.datasets.mkdir(exist_ok=True)
        if rows is None:
            rows = [{"dataset_name": n, "messages": [{"role": "user", "content": f"question {i}"}]}
                    for i, n in enumerate(["MATH", "MATH", "GSM8K"])]
        path = self.datasets / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path


@pytest.fixture
def project(tmp_path, monkeypatch) -> Project:
    """An empty project directory that replaces the repository root."""
    project = Project(tmp_path)
    monkeypatch.setattr(catalog, "ROOT", project.root)
    for module in (catalog, wizard):
        monkeypatch.setattr(module, "MODELS_DIR", project.models)
        monkeypatch.setattr(module, "PREDICTOR_DIR", project.predictors)
        monkeypatch.setattr(module, "DATASET_DIR", project.datasets)
    monkeypatch.setattr(wizard, "LAST_CONFIG", tmp_path / "config" / "seqmoe" / "last_config.json")
    return project


@pytest.fixture
def gpus(monkeypatch) -> list[catalog.GPUInfo]:
    """Two fake GPUs, of which the first is busy."""
    gpus = [
        catalog.GPUInfo(0, "GPU-aaaa", "Fake GPU", 24 * catalog.GiB, 20 * catalog.GiB, 90),
        catalog.GPUInfo(1, "GPU-bbbb", "Fake GPU", 24 * catalog.GiB, 0, 0),
    ]
    monkeypatch.setattr(catalog, "list_gpus", lambda: gpus)
    return gpus


@pytest.fixture
def output(monkeypatch) -> io.StringIO:
    """The plain text printed by the renderers, on a terminal 80 columns wide."""
    buffer = io.StringIO()
    console = Console(file=buffer, width=80, color_system=None, legacy_windows=False)
    monkeypatch.setattr(render, "console", console)
    monkeypatch.setattr(wizard, "console", console)
    return buffer
