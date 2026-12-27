import pytest

from seqmoe.cli.catalog import SUPPORTED_MODELS
from seqmoe.cli.wizard import Config, Wizard
from seqmoe.inference.memory import PredictorContainer
from seqmoe.utils.model_config import MODEL_CONFIG, Qwen3_idx_parser


@pytest.mark.parametrize("name, expected", [
    ("model.layers.3.mlp.gate", (3, None)),
    ("model.layers.12.mlp.experts", (12, None)),
    ("model.layers.12.mlp.experts.7", (12, 7)),
    ("model.layers.12.mlp.experts.7.gate_proj", (12, 7)),
    ("Qwen3-30B-A3B.model.layers.0", (0, None)),
])
def test_module_name_parser(name, expected):
    assert Qwen3_idx_parser(name) == expected


@pytest.mark.parametrize("name", list(SUPPORTED_MODELS))
def test_console_models_are_supported_by_the_runtime(name):
    config, defaults = MODEL_CONFIG[name], SUPPORTED_MODELS[name]

    for key in ("experts_implementation", "_3d_experts_module", "router_module", "idx_parser",
                "skip_offload_params", "resident_params_slot_copy"):
        assert key in config
    assert defaults["default_slots"] in defaults["slots"]
    for slots in defaults["slots"]:
        assert config["num_experts"] < slots < config["layer_num"] * config["num_experts"]


def test_console_states_the_rollout_interval():
    wizard = Wizard()
    wizard.cfg = Config(interval_rollout=1)
    assert f"every {PredictorContainer.ROLLOUT_INTERVAL} steps" in wizard.fmt("interval_rollout")
