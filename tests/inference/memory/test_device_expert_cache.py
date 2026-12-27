import random

import pytest
import torch

from seqmoe.inference.memory import (
    SLOT_STATE_COMPUTE, SLOT_STATE_FETCH, SLOT_STATE_UNUSED, SLOT_STATE_USED, DeviceExpertCache, ResidentExpertParams)

from .conftest import EXPERTS, LAYERS, SLOTS

pytestmark = pytest.mark.gpu


# ── Lookup, demand loading and eviction ──────────────────────────────────────

def test_missed_experts_are_loaded(setup):
    slots = setup.run_layer(1, [5, 2, 5])

    assert slots[0] == slots[2] != slots[1]
    for expert, slot in zip([5, 2], slots):
        assert setup.content(slot) == {setup.gid(1, expert)}
        assert setup.slot_of(1, expert) == slot
        assert setup.state(slot) == SLOT_STATE_USED     # released after the computation


def test_resident_experts_are_not_moved(setup):
    first = setup.run_layer(0, [1, 2])
    setup.run_layer(1, [1, 2])
    assert setup.run_layer(0, [2, 1]) == first[::-1]


@pytest.mark.parametrize("shapes", [
    ((4, 8), (8,)),     # multiples of 16 bytes: vectorized copy
    ((2,), (6, 3)),     # 4-byte copy
])
def test_every_parameter_is_copied(make_setup, shapes):
    setup = make_setup(shapes=shapes)
    for layer in range(LAYERS):
        for expert, slot in zip([0, 3, 7], setup.run_layer(layer, [0, 3, 7])):
            assert setup.content(slot) == {setup.gid(layer, expert)}


def test_lowest_priority_is_evicted_first(setup):
    setup.run_layer(0, list(range(8)))
    setup.run_layer(1, [0, 1, 2, 3])                                        # the cache is full
    setup.cache.experts_priority[:12] = torch.arange(12, 0, -1).float()     # expert 3 of layer 1 has the lowest
    setup.run_layer(2, [0, 1])

    assert setup.slot_of(1, 3) == setup.slot_of(1, 2) == -1
    assert all(setup.slot_of(0, e) >= 0 for e in range(8))


@pytest.mark.parametrize("experts, slots, max_active", [
    (8, 12, 4),         # few victims: repeated argmin
    (64, 100, 40),      # many victims: radix select
    (64, 2100, 64),     # several slots per thread
])
def test_random_accesses_match_a_reference_cache(make_setup, experts, slots, max_active):
    """Compare every binding with a straightforward Python model of the eviction policy."""
    layers = max(4, slots // experts + 2)
    setup = make_setup(layers=layers, experts=experts, slots=slots)
    rng = random.Random(0)
    bound = {}                      # slot -> global expert id
    hits = lookups = 0

    for step in range(3 if slots > 1000 else 8):
        priority = [rng.choice([-1.0, 0.0, 0.25, 0.5, rng.random()]) for _ in range(layers * experts)]
        setup.cache.experts_priority.copy_(torch.tensor(priority))
        for layer in range(layers):
            active = rng.sample(range(experts), rng.randint(1, max_active))
            gids = sorted(setup.gid(layer, e) for e in active)
            slot_of = {gid: slot for slot, gid in bound.items()}
            missed = [gid for gid in gids if gid not in slot_of]
            held = {slot_of[gid] for gid in gids if gid in slot_of}
            # Empty slots first, then the lowest priority, with ties broken by the slot id.
            victims = sorted((s for s in range(slots) if s not in held),
                             key=lambda s: (s in bound, priority[bound[s]] if s in bound else 0, s))
            bound.update(zip(victims, missed))
            if step > 0:
                hits, lookups = hits + len(held), lookups + len(gids)

            setup.run_layer(layer, active, is_prefetch=False)
            expected = [bound.get(slot, -1) for slot in range(slots)]
            # The order in which the misses take the victims is not specified for radix select.
            assert sorted(setup.cache.lookup_s2e.tolist()) == sorted(expected)
            bound = {s: gid for s, gid in enumerate(setup.cache.lookup_s2e.tolist()) if gid >= 0}

    setup.cache.check_errors()
    assert setup.ops.hit_rates()["decode"] == pytest.approx(hits / lookups)
    for slot, gid in random.Random(1).sample(sorted(bound.items()), 10):
        assert setup.content(slot) == {gid}


# ── Prefetching, with the worker simulated by the test ───────────────────────

PREDICTIONS = [[0, 1], [0, 1], [0, 1], [0, 1]]


def finish(setup, slot: int, dropped: bool = False, ticket_offset: int = 0):
    """Report the prefetch into `slot` as finished, as the worker does."""
    ticket = setup.worker.ticket_of_slot[slot].item() + ticket_offset
    setup.worker.finished_prefetch_tasks[slot] = ticket << 1 | dropped


def fetching_slot(setup, layer: int, expert: int) -> int:
    """Return the slot that a prefetch of the expert is filling."""
    pending = (setup.worker.pending_gid == setup.gid(layer, expert)) & (setup.cache.slots_state == SLOT_STATE_FETCH)
    slot, = pending.nonzero().view(-1).tolist()
    return slot


@pytest.fixture
def predicted(setup):
    """A setup after a forward pass in which layer 3 predicted the experts 0 and 1 for every layer.

    Of these, only the experts of layer 0 are resident.
    """
    setup.run_layer(0, [0, 1])
    setup.run_layer(3, [7], PREDICTIONS)
    return setup


def test_predicted_residents_are_held_until_their_layer(predicted):
    slots = [predicted.slot_of(0, e) for e in (0, 1)]
    assert [predicted.state(s) for s in slots] == [SLOT_STATE_COMPUTE] * 2

    predicted.run_layer(0, [1])         # the prediction of expert 0 was wrong
    assert [predicted.state(s) for s in slots] == [SLOT_STATE_USED] * 2


def test_missing_predictions_become_tasks(predicted):
    slot = fetching_slot(predicted, layer=2, expert=1)
    gid, deadline, confidence, ticket = predicted.worker.generated_prefetch_tasks[slot].tolist()

    assert gid == predicted.gid(2, 1)
    assert deadline == 2 * LAYERS + 2                       # layer 2 of the next forward pass, the second
    assert torch.tensor(confidence, dtype=torch.int32).view(torch.float32).item() == pytest.approx(0.9 - 5 * 0.8 / 7)
    assert ticket == predicted.worker.ticket_of_slot[slot].item() > 0
    assert predicted.worker.generated_prefetch_tasks_seq.item() == 6      # layers 1 to 3, two experts each


def test_finished_prefetch_is_bound_and_held(predicted):
    slot = fetching_slot(predicted, 1, 0)
    finish(predicted, slot)
    predicted.run_layer(0, [0])

    assert predicted.slot_of(1, 0) == slot
    assert predicted.state(slot) == SLOT_STATE_COMPUTE
    assert predicted.run_layer(1, [0]) == [slot]
    assert predicted.state(slot) == SLOT_STATE_USED


def test_late_prefetch_is_bound_but_evictable(predicted):
    slot = fetching_slot(predicted, 1, 0)
    predicted.run_layer(0, [0])
    predicted.run_layer(1, [5])
    finish(predicted, slot)
    predicted.run_layer(2, [5])

    assert predicted.slot_of(1, 0) == slot
    assert predicted.state(slot) == SLOT_STATE_USED


def test_dropped_prefetch_frees_the_slot(predicted):
    slot = fetching_slot(predicted, 1, 0)
    finish(predicted, slot, dropped=True)
    predicted.run_layer(0, [0])

    assert predicted.state(slot) == SLOT_STATE_UNUSED
    assert predicted.slot_of(1, 0) == -1


def test_completion_of_an_older_task_is_ignored(predicted):
    slot = fetching_slot(predicted, 1, 0)
    finish(predicted, slot, ticket_offset=-1)
    predicted.run_layer(0, [0])

    assert predicted.state(slot) == SLOT_STATE_FETCH


def test_expert_loaded_on_demand_during_its_prefetch(predicted):
    fetching = fetching_slot(predicted, 1, 0)
    predicted.run_layer(0, [0])
    loaded, = predicted.run_layer(1, [0])
    assert loaded != fetching

    finish(predicted, fetching)         # the copy is redundant now
    predicted.run_layer(3, [7])
    assert predicted.state(fetching) == SLOT_STATE_UNUSED
    assert predicted.slot_of(1, 0) == loaded


# ── Errors and reset ─────────────────────────────────────────────────────────

def test_exhausted_cache_is_reported(make_setup):
    setup = make_setup(preds_topk=4)
    setup.run_layer(0, [0], [[0, 1, 2, 3]] * LAYERS)    # 16 predictions for 12 slots
    with pytest.raises(RuntimeError, match="no slot to take"):
        setup.cache.check_errors()


def test_unbound_expert_is_reported(setup):
    indices = torch.tensor([3], device="cuda")
    setup.ops.after_load(0, False, indices)

    assert indices.tolist() == [0]                      # a valid slot, so that the experts stay in bounds
    with pytest.raises(RuntimeError, match="no slot holds"):
        setup.cache.check_errors()


def test_soft_reset_keeps_the_experts(predicted):
    fetching = fetching_slot(predicted, 1, 0)
    slot = predicted.slot_of(0, 0)
    predicted.cache.reset(soft=True)

    assert predicted.slot_of(0, 0) == slot
    assert predicted.state(slot) == SLOT_STATE_USED
    assert predicted.state(fetching) == SLOT_STATE_UNUSED


def test_hard_reset_empties_the_cache(predicted):
    predicted.cache.reset()

    assert (predicted.cache.lookup_e2s == -1).all()
    assert (predicted.cache.lookup_s2e == -1).all()
    assert (predicted.cache.slots_state == SLOT_STATE_UNUSED).all()


@pytest.mark.parametrize("slots", [EXPERTS, LAYERS * EXPERTS])
def test_number_of_slots_is_checked(setup, slots):
    with pytest.raises(AssertionError):
        DeviceExpertCache(LAYERS, EXPERTS, slots, setup.host._3d_experts_params_info, setup.host.expert_params_info)


# ── Statistics ───────────────────────────────────────────────────────────────

def test_hit_rates_separate_prefill_and_decode(setup):
    assert setup.ops.hit_rates() == {"prefill": None, "decode": None}

    setup.run_layer(0, [0, 1, 2, 3])        # prefill
    setup.run_layer(1, [0, 0])
    setup.run_layer(0, [0, 1, 1, 7])        # decode: two of three distinct experts are resident
    assert setup.ops.hit_rates() == {"prefill": 0.0, "decode": pytest.approx(2 / 3)}

    setup.ops.reset()
    assert setup.ops.hit_rates() == {"prefill": None, "decode": None}


def test_recall_counts_the_ranks_of_the_active_experts(setup):
    ranked = torch.tensor([[5, 0, 1, 2]] * LAYERS, device="cuda")
    setup.ops.record_preds(0, LAYERS, ranked)
    setup.run_layer(0, [5])                 # the prefill is not counted
    assert setup.ops.decode_recall() is None

    setup.run_layer(0, [5, 1])
    setup.run_layer(1, [2, 7])
    assert setup.ops.decode_recall() == {2: 0.25, 3: 0.5, 4: 0.75}


# ── Parameters that stay on the device ───────────────────────────────────────

@pytest.mark.parametrize("repeat", [1, 20])     # one warp per entry, or compacted
def test_resident_parameters_follow_their_expert(make_setup, repeat):
    scales = torch.randn(LAYERS * EXPERTS, 4, 2)
    setup = make_setup(resident=scales)
    slots = setup.run_layer(2, [6, 1] * repeat)

    table = setup.resident.get_module_views()["scale"]
    for expert, slot in zip([6, 1], slots):
        assert torch.equal(table[slot].cpu(), scales[setup.gid(2, expert)])


def test_resident_parameters_without_slot_table():
    scales = torch.randn(EXPERTS, 4)
    params = ResidentExpertParams(1, EXPERTS, SLOTS, {"scale": scales}, slot_copy=False)
    params.add_3d_experts(0, {"scale": scales})

    assert params.banks() == []
    assert torch.equal(params.get_module_views()["scale"].cpu(), scales)


def test_resident_parameters_are_validated():
    params = ResidentExpertParams(1, EXPERTS, SLOTS, {"scale": torch.zeros(EXPERTS, 4)})
    with pytest.raises(ValueError, match="expected"):
        params.add_3d_experts(0, {"scale": torch.zeros(EXPERTS, 5)})
    with pytest.raises(ValueError, match="expected"):
        ResidentExpertParams(1, EXPERTS, SLOTS, {"scale": torch.zeros(EXPERTS + 1, 4)})
