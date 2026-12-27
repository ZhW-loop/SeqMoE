"""SeqMoE: MoE inference with predictive expert offloading.

Example:
    from seqmoe import SeqMoEInfer
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("seqmoe")
except PackageNotFoundError:
    __version__ = "unknown"

# Public names, resolved on first access: importing the engine loads torch and vLLM.
_LAZY = {
    "SeqMoEInfer": "seqmoe.inference.engine",
    "PromptTooLongError": "seqmoe.inference.engine",
}

__all__ = ["__version__", *_LAZY]


def __getattr__(name):
    if name in _LAZY:
        import importlib
        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
