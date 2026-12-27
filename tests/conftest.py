"""Fixtures and options shared by all tests."""
import pytest

from .helpers.tokenizer import build_tokenizer


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False,
                     help="also run the tests that load a released model from llm_models/")


def pytest_collection_modifyitems(config, items):
    import torch

    skip_gpu = pytest.mark.skip(reason="needs a CUDA device")
    skip_slow = pytest.mark.skip(reason="needs --run-slow")
    for item in items:
        if "gpu" in item.keywords and not torch.cuda.is_available():
            item.add_marker(skip_gpu)
        if "slow" in item.keywords and not config.getoption("--run-slow"):
            item.add_marker(skip_slow)


@pytest.fixture(scope="session")
def tokenizer():
    """The byte-level test tokenizer."""
    return build_tokenizer()


@pytest.fixture(scope="session")
def tiny_models():
    """Make the tiny models known to `MODEL_CONFIG`."""
    from .helpers.checkpoints import register_tiny_models

    with pytest.MonkeyPatch.context() as monkeypatch:
        register_tiny_models(monkeypatch)
        yield


@pytest.fixture(scope="session")
def tiny_checkpoint(tiny_models, tmp_path_factory):
    """Return a function that maps a tiny model name to its checkpoint directory."""
    from .helpers.checkpoints import build_checkpoint

    root = tmp_path_factory.mktemp("llm_models")
    paths = {}

    def get(name: str) -> str:
        if name not in paths:
            paths[name] = str(build_checkpoint(root, name))
        return paths[name]

    return get


@pytest.fixture(scope="session")
def tiny_predictors(tmp_path_factory):
    """Paths of two predictors that cover the layers of the tiny models."""
    from .helpers.checkpoints import build_predictors

    return build_predictors(tmp_path_factory.mktemp("checkpoints"))


@pytest.fixture
def seed():
    """Seed the global random number generators."""
    import torch

    torch.manual_seed(0)
