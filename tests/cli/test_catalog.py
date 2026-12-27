import json

import pytest

from seqmoe.cli import catalog
from seqmoe.cli.catalog import PredictorInfo, check_predictor_cover, load_model_info, parse_predictor

from .conftest import MODEL, MODEL_FP8, QWEN3_CONFIG, predictor_name


def test_load_model_info_reads_shapes(project):
    info = load_model_info(project.add_model())

    assert info.supported
    assert (info.layers, info.experts, info.topk) == (48, 128, 8)
    assert info.total_experts == 48 * 128
    assert info.expert_bytes == 3 * 2048 * 768 * 2                # three BF16 projections
    assert info.kv_bytes_per_token == 48 * 2 * 4 * 128 * 2        # K and V of all layers in BF16


@pytest.mark.parametrize("quant_method, dtype, bytes_per_value", [
    (None, "bf16", 2), ("fp8", "fp8", 1), ("mxfp4", "mxfp4", 0.5),
])
def test_expert_size_depends_on_the_quantization(project, quant_method, dtype, bytes_per_value):
    quantization = {"quantization_config": {"quant_method": quant_method}} if quant_method else {}
    info = load_model_info(project.add_model(**quantization))

    assert info.expert_dtype == dtype
    assert info.expert_bytes == 3 * 2048 * 768 * bytes_per_value


def test_load_model_info_reads_gpt_oss_field_names(project):
    config = {"num_hidden_layers": 36, "num_local_experts": 128, "num_experts_per_tok": 4, "hidden_size": 2880,
              "intermediate_size": 2880, "num_attention_heads": 64, "num_key_value_heads": 8}
    info = load_model_info(project.add_model("GPT-OSS-120B", config))

    assert (info.experts, info.moe_inter) == (128, 2880)
    assert info.head_dim == 2880 // 64      # derived, because the config has no head_dim


def test_model_size_from_index_or_files(project):
    path = project.add_model()
    (path / "model-00001-of-00001.safetensors").write_bytes(b"\0" * 100)
    assert load_model_info(path).total_bytes == 100

    (path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 12345}}))
    assert load_model_info(path).total_bytes == 12345


def test_unusable_models_are_reported(project):
    assert not load_model_info(project.add_model("Some-Other-Model")).supported

    path = project.add_model()
    (path / "config.json").write_text("not json")
    info = load_model_info(path)
    assert not info.supported
    assert "config.json" in info.reason


def test_list_models_skips_files_and_hidden_directories(project):
    assert catalog.list_models() == []

    project.add_model(MODEL)
    project.add_model(MODEL_FP8)
    (project.models / ".cache").mkdir()
    (project.models / "notes.txt").touch()
    assert [m.name for m in catalog.list_models()] == [MODEL, MODEL_FP8]


def test_symlinked_model_reports_its_target(project):
    target = project.root / "elsewhere"
    target.mkdir()
    (target / "config.json").write_text(json.dumps(QWEN3_CONFIG))
    project.models.mkdir()
    (project.models / MODEL).symlink_to(target)

    info, = catalog.list_models()
    assert info.supported
    assert info.link_target == str(target)


@pytest.mark.parametrize("model", list(catalog.SUPPORTED_MODELS))
def test_parse_predictor(tmp_path, model):
    path = tmp_path / predictor_name(0, 24, model)
    path.write_bytes(b"\0" * 2 * 1024 ** 2)
    info = parse_predictor(path)

    assert info.ok
    assert info.model_name == model       # a model name may be the prefix of another
    assert (info.start, info.end) == (0, 24)
    assert info.desc == "Mamba2 · d_model 1024 · 3 layers · 2 MiB"


@pytest.mark.parametrize("name", [
    "predictor.pt",
    f"SeqMoE.Predictor.{MODEL}.24.24.mamba2.3072.1024.3.pt",    # empty layer range
    f"SeqMoE.Predictor.{MODEL}.0.24.transformer.pt",
    "SeqMoE.Predictor.Unknown-Model.0.24.mamba2.3072.1024.3.pt",
])
def test_parse_predictor_rejects_other_names(tmp_path, name):
    assert not parse_predictor(tmp_path / name).ok


@pytest.mark.parametrize("ranges, error", [
    ([(0, 24), (24, 48)], None),
    ([(24, 48), (0, 24)], None),                      # in any order
    ([(0, 48)], None),
    ([], "at least one"),
    ([(0, 24)], "24-47 are not covered"),
    ([(24, 48)], "0-23 are not covered"),
    ([(0, 24), (0, 24), (24, 48)], "overlap"),
    ([(0, 16), (16, 48)], "same number of layers"),
])
def test_check_predictor_cover(ranges, error):
    predictors = [PredictorInfo("p", None, MODEL, start, end) for start, end in ranges]
    message = check_predictor_cover(predictors, 48)

    if error is None:
        assert message is None
    else:
        assert error in message


def test_datasets(project):
    path = project.add_dataset()
    (project.datasets / "broken.jsonl").write_text('{"prompt": "no messages"}\n')

    broken, valid = catalog.list_datasets()
    assert not broken.ok
    assert valid.ok
    assert valid.count == 3
    assert valid.breakdown == {"MATH": 2, "GSM8K": 1}
    assert [r["dataset_name"] for r in catalog.load_dataset_rows(path, 2)] == ["MATH", "MATH"]


@pytest.mark.parametrize("visible, expected", [
    (None, [0, 1]), ("", [0, 1]), ("1", [1]), ("1,0", [1, 0]), ("GPU-bbbb", [1]), ("7", [0, 1]),
])
def test_cuda_visible_devices_filters_gpus(gpus, monkeypatch, visible, expected):
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert [g.index for g in catalog._visible_filter(gpus)] == expected


def test_paths_are_shown_relative_to_the_root(project):
    assert catalog.rel(project.models / MODEL) == f"llm_models/{MODEL}"
    assert catalog.rel("/elsewhere/model") == "/elsewhere/model"
