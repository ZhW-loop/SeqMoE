import pytest
import torch

from seqmoe.inference.memory import RefExpertContainer

from .conftest import EXPERTS, LAYERS, SLOTS

pytestmark = pytest.mark.gpu


def test_addresses_locate_the_weights_of_an_expert(setup):
    for layer in range(LAYERS):
        for expert in range(EXPERTS):
            for address in setup.host.get_single_expert_addr(layer, expert):
                assert (address.get() == setup.gid(layer, expert) + 1).all()


def test_pool_is_pinned(setup):
    assert setup.host.host_expert_pool.is_pinned()


def test_mismatched_parameters_are_rejected(setup):
    params = {name: p.half() for name, p in setup.layer_params(0).items()}
    with pytest.raises(AssertionError):
        setup.host.add_3d_experts(0, params)


def test_module_parameters_are_views_of_the_slot_pool(setup):
    host = setup.host
    ref = RefExpertContainer(LAYERS, EXPERTS, host._3d_experts_params_info, host.expert_params_info)
    ref.set_3d_experts_ref(setup.cache.device_expert_pool, SLOTS)
    slot, = setup.run_layer(1, [3])

    for layer in range(LAYERS):     # all layers share the pool
        handles = ref.get_3d_experts_ref(layer)
        assert {name: tuple(h.shape) for name, h in handles.items()} == {"w0": (SLOTS, 4, 8), "w1": (SLOTS, 8)}
        assert all((h[slot] == setup.gid(1, 3) + 1).all() for h in handles.values())
        assert torch.equal(handles["w0"], ref.get_3d_experts_ref(0)["w0"])
