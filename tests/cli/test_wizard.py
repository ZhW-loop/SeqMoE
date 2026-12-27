import json
import socket
from dataclasses import replace

import pytest

from seqmoe.cli import catalog, wizard
from seqmoe.cli.widgets import BACK
from seqmoe.cli.wizard import Config, Wizard, load_last_config, port_error, save_last_config

from .conftest import MODEL, MODEL_FP8


@pytest.fixture
def config(project, gpus) -> Config:
    """A complete chat configuration whose files exist."""
    project.add_model()
    return Config(
        mode="chat", model=MODEL, offload=1, predictors=project.add_predictors((0, 24), (24, 48)),
        num_slots=2880, max_new_tokens=8192, preds_topk=10, preds_times=6, max_static_cache_len=10240,
        do_sample=1, e2e_cuda_graph=1, offloadcg_compile=1,
        gpu_uuid=gpus[1].uuid, gpu_index=gpus[1].index, gpu_name=gpus[1].name,
    )


def active_keys(**options) -> list[str]:
    wizard = Wizard()
    wizard.cfg = Config(**options)
    return wizard.active_keys()


def test_every_step_has_a_title_and_a_screen():
    for key, _ in wizard.STEPS:
        assert key in wizard.TITLES
        assert callable(getattr(Wizard, f"ask_{key}"))


def test_steps_depend_on_the_mode():
    assert "dataset" not in active_keys(mode="chat") and "api_port" not in active_keys(mode="chat")
    assert {"dataset", "max_test_num"} <= set(active_keys(mode="dataset"))
    assert {"api_host", "api_port"} <= set(active_keys(mode="api"))


def test_full_load_hides_the_offloading_steps():
    assert active_keys(mode="chat", offload=0) == [
        "mode", "model", "offload", "max_new_tokens", "max_static_cache_len", "do_sample", "e2e_cuda_graph", "gpu"]


def test_dependent_offloading_steps():
    assert "preds_topk" not in active_keys(offload=1, prefetch=0)
    assert "interval_rollout" not in active_keys(offload=1, preds_times=1)
    assert "offloadcg_compile" not in active_keys(offload=1, e2e_cuda_graph=0)


class ScriptedWizard(Wizard):
    """Replaces the screens with scripted answers. Unscripted steps get a default answer."""

    def __init__(self, answers: dict):
        super().__init__()
        self.answers = {key: list(values) for key, values in answers.items()}
        self.asked = []
        for key, _ in wizard.STEPS:
            setattr(self, f"ask_{key}", lambda key=key: self.answer(key))

    def answer(self, key):
        self.asked.append(key)
        return self.answers[key].pop(0) if self.answers.get(key) else 1

    def set(self, key, value):
        if key not in ("gpu", "model"):
            super().set(key, value)


def test_run_steps_skips_inactive_steps():
    w = ScriptedWizard({"mode": ["chat"], "offload": [0]})

    assert w.run_steps()
    assert w.asked == ["mode", "model", "offload", "max_new_tokens", "max_static_cache_len", "do_sample",
                       "e2e_cuda_graph", "gpu"]


def test_back_returns_to_the_previous_active_step():
    w = ScriptedWizard({"mode": ["chat"], "offload": [0, 0], "max_new_tokens": [BACK, 1024]})

    assert w.run_steps()
    # The offloading steps between the two are inactive and must be skipped backwards too.
    assert w.asked[2:6] == ["offload", "max_new_tokens", "offload", "max_new_tokens"]
    assert w.cfg.max_new_tokens == 1024


def test_back_from_the_first_step():
    assert not ScriptedWizard({"mode": [BACK]}).run_steps()


def test_changing_the_model_drops_foreign_predictors(project):
    bf16 = project.add_predictors((0, 48))
    gptoss = project.add_predictors((0, 36), model="GPT-OSS-120B")
    w = Wizard()
    w.cfg.predictors = bf16 + gptoss
    w.set("model", MODEL_FP8)
    assert w.cfg.predictors == bf16         # another precision of the same model

    w.set("model", "GPT-OSS-120B")
    assert w.cfg.predictors == []


@pytest.mark.parametrize("model, other", [(MODEL, MODEL_FP8), (MODEL_FP8, MODEL)])
@pytest.mark.parametrize("has_own", [False, True])
def test_predictors_are_shared_between_precisions(project, output, monkeypatch, model, other, has_own):
    """The predictors of both precisions can be selected, and those of the model itself are preselected."""
    shown = {}

    def multiselect(options, selected=None, validate=None):
        shown["enabled"] = {o.value.name for o in options if not o.disabled}
        chosen = [options[i].value for i in selected]
        assert validate(chosen) is None
        return chosen

    monkeypatch.setattr(wizard, "multiselect", multiselect)
    project.add_model(model)
    project.add_predictors((0, 48), model="GPT-OSS-120B")
    shared = project.add_predictors((0, 24), (24, 48), model=other)
    own = project.add_predictors((0, 24), (24, 48), model=model) if has_own else []
    w = Wizard()
    w.cfg = Config(mode="chat", offload=1, model=model)

    assert w.ask_predictors() == (own or shared)
    assert shown["enabled"] == {*shared, *own}


@pytest.mark.parametrize("model, num_slots, expected", [
    *[(model, *row) for model in (MODEL, MODEL_FP8) for row in (
        (922, (0, 4, 6)), (1536, (1, 6, 8)), (2150, (1, 6, 10)), (2765, (1, 6, 10)))],
    ("GPT-OSS-120B", 691, (1, 4, 4)), ("GPT-OSS-120B", 1152, (1, 4, 5)),
    ("GPT-OSS-120B", 1613, (1, 4, 6)), ("GPT-OSS-120B", 2074, (1, 4, 8)),
    (MODEL, 1000, (0, 4, 6)), (MODEL, 2880, (1, 6, 10)),        # custom values: the nearest preset
])
def test_num_slots_selects_the_predictor_defaults(project, output, monkeypatch, model, num_slots, expected):
    """The screens offer the defaults of the chosen capacity, whatever was configured before."""
    shown = {}

    def number_input(presets, default=None, validate=None, unit="", current=None):
        shown["number"] = ([p.value for p in presets], default, current)
        return current

    def select(options, default=0, allow_back=True):
        shown["select"] = (options[default].value, [o.value for o in options if o.hint == "(default)"])

    monkeypatch.setattr(wizard, "number_input", number_input)
    monkeypatch.setattr(wizard, "select", select)
    project.add_model(model)
    w = Wizard()
    w.cfg = Config(mode="chat", offload=1, num_slots=3000, preds_topk=16, preds_times=8, interval_rollout=1)
    w.set("model", model)
    w.ask_num_slots()
    assert shown["number"] == (list(catalog.SUPPORTED_MODELS[model]["slots"]),
                               catalog.SUPPORTED_MODELS[model]["default_slots"], None)

    w.set("num_slots", num_slots)
    interval_rollout, preds_times, preds_topk = expected
    for ask, value in ((w.ask_preds_topk, preds_topk), (w.ask_preds_times, preds_times)):
        ask()
        presets, default, current = shown["number"]
        assert default == current == value and value in presets
    w.ask_interval_rollout()
    assert shown["select"] == (interval_rollout, [interval_rollout])


def test_unchanged_num_slots_keeps_the_predictor_options():
    w = Wizard()
    w.cfg = Config(model=MODEL, num_slots=922, preds_topk=12, preds_times=2, interval_rollout=1)
    w.set("model", MODEL)
    w.set("num_slots", 922)
    assert (w.cfg.preds_topk, w.cfg.preds_times, w.cfg.interval_rollout) == (12, 2, 1)


def test_summary_formats_every_option(config, output):
    w = Wizard()
    w.cfg = config
    for line in w.summary_lines(w.active_keys()):
        wizard.console.print(line)
    text = output.getvalue()

    assert "2 files · layers 0-24, 24-48" in text
    assert "46.9% of experts" in text                       # 2880 of 48 * 128
    assert "GPU 1 · Fake GPU" in text
    assert "—" not in text                                  # every option has a value


def test_config_paths(project, config):
    assert config.model_path == str(project.models / MODEL)
    assert config.predictor_paths == [str(project.predictors / p) for p in config.predictors]


# ── Saved configuration ──────────────────────────────────────────────────────

def test_saved_config_round_trips(config):
    save_last_config(config)
    assert load_last_config() == config


def test_saved_config_tolerates_unknown_fields(config):
    save_last_config(config)
    raw = json.loads(wizard.LAST_CONFIG.read_text())
    wizard.LAST_CONFIG.write_text(json.dumps({**raw, "removed_option": 1}))
    assert load_last_config() == config


@pytest.mark.parametrize("change", [
    {"mode": "unknown"}, {"model": None}, {"model": "Missing-Model"}, {"num_slots": None}, {"preds_topk": None},
    {"predictors": []}, {"predictors": ["missing.pt"]}, {"predictor_dtype": "int8"}, {"gpu_uuid": "GPU-gone"},
    {"mode": "api"}, {"mode": "dataset", "max_test_num": 10, "dataset": "missing.jsonl"},
])
def test_stale_saved_config_is_ignored(config, change):
    save_last_config(replace(config, **change))
    assert load_last_config() is None


def test_missing_or_corrupt_saved_config(project):
    assert load_last_config() is None
    wizard.LAST_CONFIG.parent.mkdir(parents=True)
    wizard.LAST_CONFIG.write_text("{")
    assert load_last_config() is None


def test_full_load_config_needs_no_predictors(config):
    full_load = replace(config, offload=0, predictors=[], num_slots=None, preds_topk=None, preds_times=None)
    save_last_config(full_load)
    assert load_last_config() == full_load


def test_port_error():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert f"127.0.0.1:{port}" in port_error("127.0.0.1", port)
    assert port_error("127.0.0.1", port) is None
