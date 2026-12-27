"""End-to-end tests of the engine on tiny checkpoints, with the whole model on the GPU as the reference."""
from dataclasses import dataclass

import pytest
import torch
from transformers import StaticCache

from seqmoe import SeqMoEInfer

from ..helpers.checkpoints import NUM_EXPERTS, NUM_LAYERS, TINY_MODELS, TOP_K

pytestmark = pytest.mark.gpu

NUM_SLOTS = 48      # of 64 experts
MAX_CACHE_LEN = 256
MAX_NEW_TOKENS = 32
PROMPTS = ["Hello, tiny model!", "The quick brown fox jumps over the lazy dog. " * 2, "a"]
# Largest and mean difference between the logits of the best and of the chosen token, according to the reference.
# They allow for BF16 rounding, which may change the choice between nearly equal tokens. A random token is about
# 13 below the best one.
MAX_LOGIT_GAP = 1.0
MEAN_LOGIT_GAP = 0.05


@dataclass(frozen=True)
class Mode:
    """How the engine runs the decode step."""

    cuda_graph: bool
    compile: bool = False


MODES = {"eager": Mode(False), "graph": Mode(True), "compile": Mode(True, compile=True)}


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


@pytest.fixture(scope="module")
def make_engine(tiny_checkpoint, tiny_predictors):
    """Return a function that creates an offloading engine."""
    def make(model="Qwen3-Tiny", mode=MODES["graph"], **options) -> SeqMoEInfer:
        return SeqMoEInfer(**{
            "model_path": tiny_checkpoint(model), "num_slots": NUM_SLOTS, "predictor_file_list": tiny_predictors,
            "preds_topk": 2, "preds_times": 3, "max_new_tokens": MAX_NEW_TOKENS, "is_do_sample": False,
            "max_static_cache_len": MAX_CACHE_LEN, "is_e2e_use_cuda_graph": mode.cuda_graph,
            "is_offloadcg_use_torch_compile": mode.compile, **options,
        })
    return make


@pytest.fixture(scope="module")
def reference(make_engine):
    """Return a function that checks a greedy reply against the fully loaded model."""
    engines = {}

    @torch.no_grad()
    def check(model: str, prompt_ids: torch.Tensor, reply_ids: torch.Tensor):
        if model not in engines:
            engines[model] = make_engine(
                model, MODES["eager"], is_offloading=False, predictor_file_list=[])
        run = engines[model].model
        cache = StaticCache(config=run.config, max_cache_len=MAX_CACHE_LEN)
        # Feed the reply token by token, so that the reference uses the decode kernels too.
        logits = [run(prompt_ids[None], past_key_values=cache).logits[0, -1]]
        for token in reply_ids[:-1]:
            logits.append(run(token.view(1, 1), past_key_values=cache).logits[0, -1])
        logits = torch.stack(logits).float()
        gap = logits.amax(-1) - logits.gather(-1, reply_ids[:, None])[:, 0]
        assert gap.max() <= MAX_LOGIT_GAP, f"token {gap.argmax()} is {gap.max():.2f} below the best one"
        assert gap.mean() <= MEAN_LOGIT_GAP, f"the tokens are {gap.mean():.3f} below the best ones on average"

    yield check
    for engine in engines.values():
        engine.close()


@pytest.fixture(scope="module")
def engine(make_engine):
    """An engine shared by the tests that do not depend on the model or the mode."""
    engine = make_engine()
    yield engine
    engine.close()


@pytest.fixture(autouse=True)
def restore_shared_engine(request):
    yield
    if "engine" in request.fixturenames:
        engine = request.getfixturevalue("engine")
        engine.new_chat()
        engine.memory_manager.check_errors()


# ── Correctness ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model", list(TINY_MODELS))
@pytest.mark.parametrize("mode", list(MODES))
def test_greedy_reply_matches_full_load(make_engine, reference, model, mode):
    engine = make_engine(model, MODES[mode])
    try:
        for prompt in PROMPTS:
            for soft_reset in (False, True):
                _, _, prompt_ids, reply_ids, stats = engine.single_decode(
                    user(prompt), return_profiling=True, soft_reset=soft_reset)
                reference(model, prompt_ids, reply_ids)
                assert 0 < stats["decode_hit_rate"] <= 1
        engine.memory_manager.check_errors()
    finally:
        engine.close()


@pytest.mark.parametrize("options", [
    {"is_prefetch": False},
    {"is_interval_rollout": False},
    {"preds_times": 1},
    {"predictor_dtype": torch.float32},
    {"preds_topk": 6},
    {"num_slots": 40},
], ids=lambda options: next(iter(options)))
def test_offloading_options_do_not_change_the_reply(make_engine, reference, options):
    engine = make_engine(**options)
    try:
        for prompt in PROMPTS:
            _, _, prompt_ids, reply_ids = engine.single_decode(user(prompt))
            reference("Qwen3-Tiny", prompt_ids, reply_ids)
        engine.memory_manager.check_errors()
        if options.get("is_prefetch") is False:
            assert engine.memory_manager.prefetch_worker.stats()["collected"] == 0
    finally:
        engine.close()


def test_interrupted_generation_does_not_affect_the_next(engine, reference, monkeypatch):
    graph = engine.offload_cuda_graph
    decode_step, calls = graph.decode_step, []

    def interrupted(*args):
        calls.append(args)
        if len(calls) == 5:
            raise KeyboardInterrupt
        return decode_step(*args)

    with monkeypatch.context() as patch:
        patch.setattr(graph, "decode_step", interrupted)
        with pytest.raises(KeyboardInterrupt):
            engine.single_decode(user(PROMPTS[0]))

    _, _, prompt_ids, reply_ids = engine.single_decode(user(PROMPTS[0]), soft_reset=True)
    reference("Qwen3-Tiny", prompt_ids, reply_ids)


# ── Interface ────────────────────────────────────────────────────────────────

def test_metrics(engine):
    *_, prompt_ids, reply_ids, stats = engine.single_decode(user("hi"), return_profiling=True)

    assert (stats["num_input"], stats["num_response"]) == (len(prompt_ids), len(reply_ids))
    assert stats["total_time"] == pytest.approx(stats["prefill_time"] + stats["decode_time"])
    assert stats["decode_tps"] == pytest.approx((len(reply_ids) - 1) / stats["decode_time"])
    recall = stats["decode_recall"]
    assert list(recall) == list(range(TOP_K, TOP_K + 9))
    assert list(recall.values()) == sorted(recall.values())     # a larger K cannot lower the recall


def test_streamed_text_matches_the_reply(engine):
    from seqmoe.inference.openai_api import _Streamer

    pieces, prompts = [], []
    streamer = _Streamer(engine.tokenizer, pieces.append, on_prompt=prompts.append, skip_special_tokens=False)
    prompt, reply, *_ = engine.single_decode(user("hi"), streamer=streamer)

    assert "".join(pieces) == reply
    assert engine.tokenizer.decode(prompts[0][0]) == prompt


def test_max_new_tokens(engine):
    assert len(engine.single_decode(user("hi"), max_new_tokens=1)[3]) == 1
    assert len(engine.single_decode(user("hi"), max_new_tokens=5)[3]) <= 5


def test_chat_completion_is_limited_by_the_cache(engine):
    prompt = "x" * 200
    *_, prompt_ids, reply_ids, finish_reason = engine.chat_completion(user(prompt), max_tokens=1000)
    assert len(prompt_ids) + len(reply_ids) <= MAX_CACHE_LEN
    assert finish_reason in ("stop", "length")


def test_seeded_sampling_is_reproducible(engine):
    def sample(seed):
        torch.manual_seed(seed)
        return engine.single_decode(user("hi"), sampling={"do_sample": True, "temperature": 2.0, "top_p": 1.0,
                                                          "top_k": 0})[3].tolist()

    assert sample(0) == sample(0)
    assert sample(0) != sample(1)


def test_soft_reset_keeps_the_cached_experts(engine):
    engine.single_decode(user("hi"))
    cached = engine.memory_manager.device_expert_cache.lookup_s2e.clone()
    assert (cached >= 0).any()

    engine.memory_manager.reset(1, soft=True)
    assert torch.equal(engine.memory_manager.device_expert_cache.lookup_s2e, cached)
    engine.memory_manager.reset(1)
    assert (engine.memory_manager.device_expert_cache.lookup_s2e == -1).all()


# ── Memory ───────────────────────────────────────────────────────────────────

def test_offloading_reduces_the_weights_on_the_device(engine):
    expert_bytes = engine.memory_manager.expert_params_info.nbytes
    memory = engine.device_memory()

    assert memory["weights"] >= NUM_SLOTS * expert_bytes
    assert memory["weights"] < NUM_LAYERS * NUM_EXPERTS * expert_bytes
    assert memory["kv_cache"] == NUM_LAYERS * 2 * 2 * 128 * MAX_CACHE_LEN * 2     # K and V of 2 BF16 heads


def allocated_memory() -> int:
    """Return the allocated memory without the cuBLAS workspaces, which PyTorch caches for each stream."""
    torch._C._cuda_clearCublasWorkspaces()
    return torch.cuda.memory_allocated()


def test_close_releases_the_device_memory(make_engine):
    before = allocated_memory()
    engine = make_engine()
    engine.single_decode(user("hi"))
    assert allocated_memory() > before + NUM_SLOTS * engine.memory_manager.expert_params_info.nbytes
    engine.close()

    assert allocated_memory() <= before + 1024 ** 2


# ── Validation ───────────────────────────────────────────────────────────────

def test_predictors_are_validated_before_the_model_is_loaded(make_engine, tiny_predictors):
    with pytest.raises(ValueError, match="must cover 4 layers"):
        make_engine(predictor_file_list=tiny_predictors[:1], model_path="missing/Qwen3-Tiny")


def test_unknown_model():
    with pytest.raises(KeyError):
        SeqMoEInfer("path/to/Unknown-Model", 1, [], 1, 1)
