from types import SimpleNamespace

import pytest
import torch

from seqmoe.inference.memory import PredictorContainer, load_predictor_checkpoints
from seqmoe.predictor.forecasting.model import MambaModel

from ...helpers.checkpoints import NUM_EXPERTS, NUM_LAYERS, TOP_K, predictor_config


# ── Checkpoint validation ────────────────────────────────────────────────────

@pytest.fixture
def save(tmp_path):
    """Return a function that writes checkpoints with the given configs and returns their paths."""
    def save(*configs):
        paths = []
        for i, config in enumerate(configs):
            paths.append(str(tmp_path / f"{i}.pt"))
            torch.save({"config": config, "state_dict": {}}, paths[-1])
        return paths
    return save


def load(paths, layer_num=NUM_LAYERS):
    return load_predictor_checkpoints(paths, layer_num, NUM_EXPERTS)


def test_checkpoints_are_sorted_by_layer(save):
    ckpts = load(save(predictor_config(2, 4), predictor_config(0, 2)))
    assert [c["config"]["start_layer_id"] for c in ckpts] == [0, 2]


@pytest.mark.parametrize("configs, message", [
    ([], "no predictor"),
    ([predictor_config(0, 2)], "must cover 4 layers"),
    ([predictor_config(0, 1), predictor_config(2, 4)], "contiguous"),
    ([predictor_config(0, 3), predictor_config(2, 4)], "contiguous"),
    ([predictor_config(0, 1), predictor_config(1, 4)], "same size"),
    ([predictor_config(0, 2), predictor_config(2, 4, preprocess_type="zscore")], "same preprocess_type"),
    ([predictor_config(0, 2), predictor_config(2, 4, sparseksoftmax_topkk=1)], "same sparseksoftmax_topkk"),
    ([predictor_config(0, 4, num_experts=NUM_EXPERTS * 2)], "io_dim"),
])
def test_unsuitable_checkpoints_are_rejected(save, configs, message):
    with pytest.raises(ValueError, match=message):
        load(save(*configs))


def test_checkpoint_without_config_is_rejected(tmp_path):
    torch.save({"state_dict": {}}, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="'config' and 'state_dict'"):
        load([str(tmp_path / "bad.pt")])


# ── Rollout schedule ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("num_predictors, interval, expected", [
    (2, 4, [(0,), (), (1,), ()]),
    (4, 4, [(0,), (1,), (2,), (3,)]),
    (1, 4, [(0,), (), (), ()]),
    (2, 1, [(0, 1)] * 4),
])
def test_rollouts_are_spread_over_the_interval(num_predictors, interval, expected):
    container = SimpleNamespace(num_predictors=num_predictors, rollout_interval=interval)

    def rollouts(step):
        return PredictorContainer.rollout_predictors(container, step)

    assert rollouts(0) == tuple(range(num_predictors))      # the prefill refreshes all scores
    assert [rollouts(step) for step in range(4, 8)] == expected


# ── Prediction ───────────────────────────────────────────────────────────────

PREDS_TOPK, PREDS_TIMES, NUM_RANKS = 4, 3, 6


@pytest.fixture
def container(tiny_models, tiny_predictors):
    return PredictorContainer(
        "Qwen3-Tiny", NUM_LAYERS, NUM_EXPERTS, tiny_predictors, PREDS_TOPK, PREDS_TIMES, NUM_RANKS,
        max_seqlen=64, max_batch_size=1, dtype=torch.float32,
    )


def forward(container, logits: torch.Tensor) -> list[tuple]:
    """Feed router logits of shape [layers, tokens, experts] and return the output of each predictor."""
    outputs = []
    for layer in range(NUM_LAYERS):
        container.add_router_logits(logits[layer])
        is_trigger, index = container.check_trigger(layer)
        assert is_trigger == (layer in (1, 3))
        if is_trigger:
            is_rollout = container.predict(index)
            outputs.append((is_rollout, [t.clone() for t in container.join_preds_output()]))
    return outputs


def reference(path: str, activations: torch.Tensor) -> torch.Tensor:
    """Run a predictor in one pass. Returns the scores after every step, [steps, layers, experts]."""
    ckpt = torch.load(path, weights_only=True)
    model = MambaModel(**ckpt["config"]["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    with torch.no_grad():
        return model.cuda().eval()(activations[None])[0]


def sparse_softmax(x: torch.Tensor) -> torch.Tensor:
    values, indices = x.topk(TOP_K + 4, dim=-1)
    return torch.zeros_like(x).scatter_(-1, indices, values.softmax(-1))


@pytest.mark.gpu
def test_incremental_prediction_matches_one_pass(container, tiny_predictors, seed):
    prompt, steps = 7, 5
    logits = 3 * torch.randn(NUM_LAYERS, prompt + steps, NUM_EXPERTS, device="cuda")
    outputs = [forward(container, logits[:, :prompt])]
    outputs += [forward(container, logits[:, prompt + i:prompt + i + 1]) for i in range(steps)]

    for index, path in enumerate(tiny_predictors):
        activations = sparse_softmax(logits[2 * index:2 * index + 2].transpose(0, 1))
        expected = reference(path, activations)[prompt - 1:]
        for output, scores in zip(outputs, expected):
            confidence, indices, _, ranked = output[index][1]
            values, order = scores.softmax(-1).topk(NUM_RANKS)
            torch.testing.assert_close(confidence, values[:, :PREDS_TOPK], atol=1e-4, rtol=1e-3)
            assert torch.equal(indices, ranked[:, :PREDS_TOPK])
            assert torch.equal(ranked, order)


@pytest.mark.gpu
def test_cache_scores_decay_over_the_forecast_steps(container, tiny_predictors, seed):
    logits = 3 * torch.randn(NUM_LAYERS, 7, NUM_EXPERTS, device="cuda")
    outputs = forward(container, logits)

    for index, path in enumerate(tiny_predictors):
        activations = sparse_softmax(logits[2 * index:2 * index + 2].transpose(0, 1))
        expected, total = 0, 0
        # Roll the predictor forward by feeding its own predictions back.
        for step in range(PREDS_TIMES - 1):
            activations = torch.cat([activations, sparse_softmax(reference(path, activations)[-1:])])
            weight = container.cache_decay ** step
            expected = expected + weight * reference(path, activations)[-1].softmax(-1)
            total += weight
        is_rollout, (_, _, scores, _) = outputs[index]

        assert is_rollout
        torch.testing.assert_close(scores, expected / total, atol=1e-4, rtol=1e-3)


@pytest.mark.gpu
def test_reset_forgets_the_previous_request(container, seed):
    logits = torch.randn(NUM_LAYERS, 5, NUM_EXPERTS, device="cuda")
    first = forward(container, logits)
    forward(container, logits[:, :1])
    container.reset()
    again = forward(container, logits)

    for (_, a), (_, b) in zip(first, again):
        for x, y in zip(a, b):
            assert torch.equal(x, y)


@pytest.mark.gpu
def test_capture_mode_restores_the_state(container):
    with container.capture_mode(step=6):
        assert container.step == 6
        assert all(p.seqlen_offset == 1 for p in container.infer_params_list)
    assert container.step == 0
    assert all(p.seqlen_offset == 0 for p in container.infer_params_list)


@pytest.mark.gpu
def test_layer_ranges(container):
    assert [container.get_preds_range(layer) for layer in range(NUM_LAYERS)] == [(0, 2), (0, 2), (2, 4), (2, 4)]
    assert container.get_preds_range(NUM_LAYERS) == (-1, -1)
