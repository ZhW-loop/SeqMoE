import pytest
import torch
from torch import nn

from seqmoe.inference.hook import add_hook_to_module, remove_hook_from_module
from seqmoe.inference.hook.hook import ModelHook


class Recorder(ModelHook):
    """Adds `offset` to the output and records the calls."""

    def __init__(self, name, calls, offset=0.0):
        self.name, self.calls, self.offset = name, calls, offset

    def pre_forward(self, module, *args, **kwargs):
        self.calls.append(f"{self.name}.pre")
        return args, kwargs

    def post_forward(self, module, output):
        self.calls.append(f"{self.name}.post")
        return output + self.offset

    def detach_hook(self, module):
        self.calls.append(f"{self.name}.detach")
        return module


@pytest.fixture
def calls():
    return []


def test_hook_changes_the_output(calls):
    module = add_hook_to_module(nn.Identity(), Recorder("a", calls, offset=1.0))

    assert module(torch.zeros(1)).item() == 1.0
    assert calls == ["a.pre", "a.post"]


def test_chained_hooks_nest(calls):
    module = add_hook_to_module(nn.Identity(), Recorder("a", calls))
    add_hook_to_module(module, Recorder("b", calls))
    calls.clear()
    module(torch.zeros(1))

    assert calls == ["a.pre", "b.pre", "b.post", "a.post"]


def test_append_false_replaces_the_hook(calls):
    module = add_hook_to_module(nn.Identity(), Recorder("a", calls, offset=1.0))
    add_hook_to_module(module, Recorder("b", calls, offset=2.0), append=False)

    assert module(torch.zeros(1)).item() == 2.0


def test_forward_runs_without_grad(calls):
    module = add_hook_to_module(nn.Linear(2, 2), Recorder("a", calls))
    assert not module(torch.ones(1, 2)).requires_grad


def test_remove_hook_restores_the_module(calls):
    model = nn.Sequential(nn.Identity())
    forward = model[0].forward
    add_hook_to_module(model[0], Recorder("a", calls, offset=1.0))
    remove_hook_from_module(model, recurse=True)

    assert model[0].forward == forward
    assert model(torch.zeros(1)).item() == 0.0
    assert calls == ["a.detach"]
