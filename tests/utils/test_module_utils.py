import pytest
import torch
from torch import nn

from seqmoe.utils.module_utils import (
    get_all_sub_modules, get_module_parameters, get_target_sub_modules, update_module_parameters,
)


@pytest.fixture
def model():
    return nn.Sequential(nn.Linear(2, 3), nn.Sequential(nn.ReLU(), nn.Linear(3, 1, bias=False)))


def test_submodule_lookup(model):
    assert set(get_all_sub_modules(model, "m")) == {"m", "m.0", "m.1", "m.1.0", "m.1.1"}
    assert get_target_sub_modules(model, "m", nn.Linear) == {"m.0": model[0], "m.1.1": model[1][1]}


def test_update_module_parameters_replaces_the_tensors(model):
    new = {name: torch.ones_like(p) for name, p in get_module_parameters(model, "m").items()}
    assert set(new) == {"m.0.weight", "m.0.bias", "m.1.1.weight"}

    update_module_parameters(model, new, "m")
    assert model[1][1].weight is new["m.1.1.weight"]
    assert model(torch.ones(1, 2)).item() == 9.0


def test_update_module_parameters_requires_the_same_names(model):
    with pytest.raises(AssertionError, match="missing"):
        update_module_parameters(model, {"0.weight": torch.ones(3, 2)})
