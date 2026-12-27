"""Tests of the prefetch worker thread. They write to the shared buffers in place of the GPU."""
import struct
import time

import pytest
import torch

from seqmoe.inference.memory import PrefetchWorker

pytestmark = pytest.mark.gpu

NOW = 10
TIMEOUT = 10.0


def start_and_publish(worker, tasks: list[tuple]):
    """Start the worker and publish tasks (slot, global expert id, deadline, confidence) at position `NOW`.

    The worker first runs idle, as it does before the first prediction. The doorbell is written last, so the
    worker sees all tasks at once.
    """
    worker.start()
    time.sleep(0.02)
    worker.gen_pos[0] = NOW
    for ticket, (slot, gid, deadline, confidence) in enumerate(tasks, 1):
        bits, = struct.unpack("i", struct.pack("f", confidence))
        worker.generated_prefetch_tasks[slot] = torch.tensor([gid, deadline, bits, ticket], dtype=torch.int32)
    worker.generated_prefetch_tasks_seq[0] = len(tasks)


def wait_until(condition):
    deadline = time.monotonic() + TIMEOUT
    while not condition():
        assert time.monotonic() < deadline, "the prefetch worker did not respond"
        time.sleep(0.0005)


def completion_order(worker, n: int) -> list[int]:
    """Return the slots in the order in which their tasks finish."""
    order = []

    def poll():
        finished = worker.finished_prefetch_tasks.clone().nonzero().view(-1).tolist()
        order.extend(s for s in finished if s not in order)
        return len(order) == n

    wait_until(poll)
    return order


@pytest.fixture
def slow_worker(setup):
    """Return a function that creates a worker slowed down by a demand load that never ends.

    Each copy waits for the pause timeout, which makes the order of the transfers observable.
    """
    workers = []

    def make(budget: float) -> PrefetchWorker:
        worker = PrefetchWorker(
            setup.layers, setup.experts, setup.slots, setup.preds_topk,
            [a for layer in setup.host.host_single_expert_addr for a in layer],
            setup.cache.device_single_expert_addr, pause_timeout_us=20_000, budget_init=budget)
        worker.pause_for_miss[0] = 1
        workers.append(worker)
        return worker

    yield make
    for worker in workers:
        worker.stop()


def test_experts_are_copied_to_their_slots(setup):
    tasks = [(3, 17, NOW + 2, 0.5), (0, 31, NOW + 3, 0.5), (11, 0, NOW + 2, 0.5)]
    start_and_publish(setup.worker, tasks)
    wait_until(lambda: setup.worker.stats()["done"] == 3)

    for ticket, (slot, gid, *_) in enumerate(tasks, 1):
        assert setup.content(slot) == {gid}
        assert setup.worker.finished_prefetch_tasks[slot].item() == ticket << 1


def test_tasks_that_cannot_arrive_in_time_are_dropped(setup):
    start_and_publish(setup.worker, [(0, 1, NOW, 0.9), (1, 2, NOW + 1, 0.9), (2, 3, NOW + 2, 0.1)])
    order = completion_order(setup.worker, 3)
    stats = setup.worker.stats()

    assert set(order) == {0, 1, 2}
    assert (stats["dropped"], stats["done"], stats["pending"]) == (2, 1, 0)
    assert [w & 1 for w in setup.worker.finished_prefetch_tasks[:3].tolist()] == [1, 1, 0]
    assert setup.content(0) == {-1}         # nothing was copied


def test_earliest_deadline_first_within_the_budget(slow_worker):
    worker = slow_worker(budget=8)
    start_and_publish(worker, [(0, 1, NOW + 4, 0.9), (1, 2, NOW + 2, 0.1), (2, 3, NOW + 3, 0.5)])

    assert completion_order(worker, 3) == [1, 2, 0]


def test_confidence_first_when_the_budget_is_short(slow_worker):
    """At first, only three transfers fit before position NOW + 3, so the least confident task has to wait."""
    worker = slow_worker(budget=1)
    start_and_publish(worker, [(0, 1, NOW + 2, 0.1), (1, 2, NOW + 3, 0.9), (2, 3, NOW + 3, 0.8), (3, 4, NOW + 3, 0.7)])

    assert completion_order(worker, 4) == [1, 0, 2, 3]
    assert worker.stats()["pause_timeouts"] > 0


def test_invalid_expert_id_is_reported_once(setup):
    start_and_publish(setup.worker, [(0, setup.layers * setup.experts, NOW + 2, 0.5)])

    def failed():
        try:
            setup.worker.raise_if_failed()
        except RuntimeError as error:
            assert "out-of-range expert id" in str(error)
            return True
        return False

    wait_until(failed)
    setup.worker.raise_if_failed()


def test_restart_after_reset(setup):
    worker = setup.worker
    for gid in (5, 6):
        start_and_publish(worker, [(0, gid, NOW + 2, 0.5)])
        wait_until(lambda: worker.stats()["done"] == 1)
        worker.stop()
        assert setup.content(0) == {gid}
        worker.reset()
        assert worker.stats()["done"] == 0


def test_lifecycle_errors(setup):
    setup.worker.start()
    with pytest.raises(RuntimeError, match="already running"):
        setup.worker.start()
    with pytest.raises(RuntimeError, match="must be stopped before reset"):
        setup.worker.reset()
    setup.worker.stop()
    setup.worker.stop()     # idempotent
