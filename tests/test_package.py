"""Import-time guarantees, checked in fresh interpreters."""
import subprocess
import sys

import pytest

import seqmoe


@pytest.mark.parametrize("module", ["seqmoe", "seqmoe.cli.main", "seqmoe.cli.wizard", "seqmoe.cli.session"])
def test_import_does_not_load_torch(module):
    """The console sets CUDA_VISIBLE_DEVICES first, which has no effect once CUDA is initialized."""
    code = f"import sys, {module}; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_public_names():
    assert set(seqmoe.__all__) <= set(dir(seqmoe))
    with pytest.raises(AttributeError, match="no attribute 'missing'"):
        seqmoe.missing


def test_console_needs_a_terminal():
    result = subprocess.run([sys.executable, "-m", "seqmoe"], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert result.returncode == 1
    assert "needs an interactive terminal" in result.stderr
