"""Smoke tests of the released models. Run them with `pytest --run-slow`.

They need the checkpoints in llm_models/ and the predictors in checkpoints/, and skip what is missing.
"""
import pytest

from seqmoe.cli import catalog

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


def find_predictors(model: catalog.ModelInfo) -> list[str]:
    """Return the first set of predictors that covers the model, or an empty list."""
    sets = {}
    for predictor in catalog.list_predictors():
        if predictor.fits(model.name):
            key = predictor.name.replace(f".{predictor.start}.{predictor.end}.", ".", 1)
            sets.setdefault(key, []).append(predictor)
    for _, predictors in sorted(sets.items(), reverse=True):
        if catalog.check_predictor_cover(predictors, model.layers) is None:
            return [str(p.path) for p in predictors]
    return []


@pytest.fixture(params=list(catalog.SUPPORTED_MODELS))
def engine(request):
    from seqmoe import SeqMoEInfer

    model = catalog.load_model_info(catalog.MODELS_DIR / request.param)
    predictors = find_predictors(model)
    if not model.supported or not predictors:
        pytest.skip(f"{request.param} or its predictors are not available")
    num_slots = catalog.SUPPORTED_MODELS[model.name]["default_slots"]
    defaults = catalog.slot_defaults(model.name, num_slots)
    engine = SeqMoEInfer(
        str(model.path), num_slots=num_slots, predictor_file_list=predictors,
        preds_topk=defaults["preds_topk"], preds_times=defaults["preds_times"],
        is_interval_rollout=bool(defaults["interval_rollout"]), max_new_tokens=2048, is_do_sample=False,
        max_static_cache_len=4096)
    yield engine
    engine.close()


def test_answer_and_metrics(engine):
    messages = [{"role": "user", "content": "What is 17 * 23? Reply with the number only."}]
    *_, stats, truncated = engine.chat(messages, return_profiling=True)

    assert not truncated
    assert "391" in engine.history_messages[-1]["content"]
    assert stats["decode_hit_rate"] > 0.8
    assert max(stats["decode_recall"].values()) > 0.8
    engine.memory_manager.check_errors()
