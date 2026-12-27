"""Header of the run log: the selected options and the environment.

Like `catalog`, this module must not import torch, because the header is written before the model
is loaded. Items that cannot be read on the current machine are omitted.
"""
import os
import platform
import re
from datetime import datetime
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from .catalog import GiB
from .wizard import Config, TITLES, Wizard

Rows = List[Tuple[str, str]]

PACKAGES = ["transformers", "vllm", "mamba-ssm", "causal-conv1d", "triton", "flashinfer-python"]

# Environment variables that affect the runtime, logged when set.
ENV_PREFIXES = ("SEQMOE_", "PYTORCH_", "TORCH_")
ENV_NAMES = ("VLLM_TUNED_CONFIG_FOLDER", "VLLM_USE_DEEP_GEMM_E8M0", "CUDA_LAUNCH_BLOCKING", "OMP_NUM_THREADS")


def _try(read: Callable[[], str]) -> Optional[str]:
    """Return `read()`, or None if it fails."""
    try:
        return read()
    except Exception:
        return None


def config_rows(cfg: Config) -> Rows:
    """List the options that apply to this configuration, formatted as in the wizard's summary.

    The predictor file names follow the row of the predictors.
    """
    wizard = Wizard()
    wizard.cfg = cfg
    rows = []
    for key in wizard.active_keys():
        # Fall back to the plain value if it cannot be formatted.
        rows.append((TITLES[key], _try(lambda: wizard.fmt(key)) or str(getattr(cfg, key, cfg.gpu_name))))
        if key == "predictors":
            rows += [("", name) for name in cfg.predictors]
    return rows


def environment_rows(cfg: Config) -> Rows:
    """List the host, the GPU and the package versions."""
    rows = [
        ("Start time", f"{datetime.now():%Y-%m-%d %H:%M:%S}"),
        ("OS", _try(platform.platform)),
        ("CPU", _try(_cpu)),
        ("Host memory", _try(_host_memory)),
        *_gpu_rows(cfg.gpu_uuid),
        ("Python", platform.python_version()),
        ("torch", _try(_torch_version) or _try(lambda: metadata.version("torch"))),
        *[(name, _try(lambda: metadata.version(name))) for name in PACKAGES],
        *[(k, v) for k, v in sorted(os.environ.items()) if k.startswith(ENV_PREFIXES) or k in ENV_NAMES],
    ]
    return [(k, v) for k, v in rows if v]


def _torch_version() -> str:
    """Return the versions of torch and of the CUDA toolkit it is built for.

    The latter is read from `torch/version.py`, because the package metadata may lack it.
    """
    text = (Path(find_spec("torch").origin).parent / "version.py").read_text(encoding="utf-8")
    cuda = re.search(r"^cuda\b.*=\s*['\"]([\d.]+)['\"]", text, re.M).group(1)
    return f"{metadata.version('torch')}  (CUDA {cuda})"


def _cpu() -> str:
    with open("/proc/cpuinfo", encoding="utf-8") as f:
        name = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    return f"{name}  ({os.cpu_count()} logical CPUs)"


def _host_memory() -> str:
    with open("/proc/meminfo", encoding="utf-8") as f:
        kib = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in f)}
    return f"{kib['MemTotal'] * 1024 / GiB:.1f} GiB  ({kib['MemAvailable'] * 1024 / GiB:.1f} GiB available)"


def _gpu_rows(uuid: Optional[str]) -> Rows:
    """Describe the driver and the selected GPU, with its memory in use before loading."""
    try:
        import pynvml as nvml
        nvml.nvmlInit()
    except Exception:
        return []

    def driver():
        cuda = nvml.nvmlSystemGetCudaDriverVersion()
        return f"{nvml.nvmlSystemGetDriverVersion()}  (CUDA {cuda // 1000}.{cuda % 1000 // 10})"

    def memory():
        mem = nvml.nvmlDeviceGetMemoryInfo(nvml.nvmlDeviceGetHandleByUUID(uuid))
        return f"{mem.total / GiB:.1f} GiB  ({mem.used / GiB:.1f} GiB in use before loading)"

    def pcie():
        gpu = nvml.nvmlDeviceGetHandleByUUID(uuid)
        return f"Gen{nvml.nvmlDeviceGetMaxPcieLinkGeneration(gpu)} x{nvml.nvmlDeviceGetCurrPcieLinkWidth(gpu)}"

    rows = [("NVIDIA driver", _try(driver)), ("GPU memory", _try(memory)), ("GPU PCIe link", _try(pcie))]
    _try(nvml.nvmlShutdown)
    return rows
