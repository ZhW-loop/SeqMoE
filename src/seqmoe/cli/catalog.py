"""Discovery of the available models, predictors, datasets and GPUs.

This module must not import torch: the GPU is selected through CUDA_VISIBLE_DEVICES before torch
and the CUDA runtime are loaded.
"""
import json
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = ROOT / "llm_models"
PREDICTOR_DIR = ROOT / "checkpoints"
DATASET_DIR = ROOT / "dataset"

GiB = 1024 ** 3

# The suggested NUM_SLOTS values (15%, 25%, 35% and 45% of the experts), each with the defaults of the
# predictor options at that capacity.
_QWEN3_SLOTS = {
    922: {"interval_rollout": 0, "preds_times": 4, "preds_topk": 6},
    1536: {"interval_rollout": 1, "preds_times": 6, "preds_topk": 8},
    2150: {"interval_rollout": 1, "preds_times": 6, "preds_topk": 10},
    2765: {"interval_rollout": 1, "preds_times": 6, "preds_topk": 10},
}
_GPTOSS_SLOTS = {
    691: {"interval_rollout": 1, "preds_times": 4, "preds_topk": 4},
    1152: {"interval_rollout": 1, "preds_times": 4, "preds_topk": 5},
    1613: {"interval_rollout": 1, "preds_times": 4, "preds_topk": 6},
    2074: {"interval_rollout": 1, "preds_times": 4, "preds_topk": 8},
}

# Models supported by the offloading runtime, with the suggested and the default NUM_SLOTS. Models of
# one family differ only in precision and share their predictors.
SUPPORTED_MODELS: Dict[str, Dict] = {
    "Qwen3-30B-A3B-Thinking-2507": {
        "family": "Qwen3-30B-A3B-Thinking-2507", "slots": _QWEN3_SLOTS, "default_slots": 2765},
    "Qwen3-30B-A3B-Thinking-2507-FP8": {
        "family": "Qwen3-30B-A3B-Thinking-2507", "slots": _QWEN3_SLOTS, "default_slots": 2765},
    "GPT-OSS-120B": {"family": "GPT-OSS-120B", "slots": _GPTOSS_SLOTS, "default_slots": 2074},
}


def slot_defaults(model_name: str, num_slots: int) -> Dict[str, int]:
    """Return the defaults of the predictor options for a cache of `num_slots` experts.

    A custom capacity takes the defaults of the nearest suggested one.
    """
    slots = SUPPORTED_MODELS[model_name]["slots"]
    return slots[min(slots, key=lambda v: abs(v - num_slots))]


def family_models(model_name: str) -> List[str]:
    """Return the models whose predictors `model_name` can use, itself first."""
    family = SUPPORTED_MODELS[model_name]["family"]
    return sorted((name for name, spec in SUPPORTED_MODELS.items() if spec["family"] == family),
                  key=lambda name: name != model_name)


# Matches "{model}.{start layer}.{end layer}." in a predictor file name.
_PRED_LAYERS_RE = re.compile(
    r"(?:^|\.)(" + "|".join(map(re.escape, SUPPORTED_MODELS)) + r")\.(\d+)\.(\d+)\.")
_PRED_CONFIG_RE = re.compile(r"mamba(\d+)\.(\d+)\.(\d+)\.(\d+)")
_PRED_DTYPES = {"float32": "fp32", "bfloat16": "bf16"}


def ensure_dir(path: Path) -> bool:
    """Create the directory if it is missing and return whether it was created."""
    if path.is_dir():
        return False
    path.mkdir(parents=True, exist_ok=True)
    return True


def rel(path: Path) -> str:
    """Return `path` relative to the repository root, or unchanged if it lies outside."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


# ── Models ────────────────────────────────────────────────────────────────────

@dataclass
class ModelInfo:
    """A model checkpoint and the shape parameters read from its config."""

    name: str
    path: Path
    supported: bool
    reason: str = ""
    layers: int = 0
    experts: int = 0
    topk: int = 0
    hidden: int = 0
    moe_inter: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    total_bytes: int = 0
    gen_config: Dict = field(default_factory=dict)
    # Precision of the expert weights in the slot pool, which excludes the FP8 and MXFP4 scales.
    expert_dtype: str = "bf16"
    expert_dtype_bytes: float = 2

    @property
    def total_experts(self) -> int:
        return self.layers * self.experts

    @property
    def expert_bytes(self) -> int:
        # Gate, up and down projections.
        return int(3 * self.hidden * self.moe_inter * self.expert_dtype_bytes)

    @property
    def kv_bytes_per_token(self) -> int:
        # Keys and values of every layer in BF16.
        return self.layers * 2 * self.kv_heads * self.head_dim * 2

    @property
    def link_target(self) -> Optional[str]:
        return os.readlink(self.path) if self.path.is_symlink() else None


def _read_json(path: Path) -> Dict:
    with open(path) as f:
        return json.load(f)


def load_model_info(path: Path) -> ModelInfo:
    name = path.name
    info = ModelInfo(name=name, path=path, supported=name in SUPPORTED_MODELS)
    if not info.supported:
        info.reason = "not supported by the SeqMoE runtime"
    try:
        cfg = _read_json(path / "config.json")
        info.layers = int(cfg["num_hidden_layers"])
        info.experts = int(cfg.get("num_experts") or cfg.get("num_local_experts", 0))
        info.topk = int(cfg.get("num_experts_per_tok", 0))
        info.hidden = int(cfg["hidden_size"])
        info.moe_inter = int(cfg.get("moe_intermediate_size") or cfg.get("intermediate_size", 0))
        info.kv_heads = int(cfg.get("num_key_value_heads", cfg.get("num_attention_heads", 0)))
        info.head_dim = int(cfg.get("head_dim") or info.hidden // max(int(cfg.get("num_attention_heads", 1)), 1))
        quant_method = (cfg.get("quantization_config") or {}).get("quant_method")
        if quant_method == "fp8":
            info.expert_dtype, info.expert_dtype_bytes = "fp8", 1
        elif quant_method == "mxfp4":
            info.expert_dtype, info.expert_dtype_bytes = "mxfp4", 0.5
    except (OSError, KeyError, ValueError, TypeError):
        info.supported = False
        info.reason = "missing or unreadable config.json"
    try:
        info.total_bytes = int(_read_json(path / "model.safetensors.index.json")["metadata"]["total_size"])
    except (OSError, KeyError, ValueError, TypeError):
        info.total_bytes = sum(f.stat().st_size for f in path.glob("*.safetensors"))
    try:
        info.gen_config = _read_json(path / "generation_config.json")
    except (OSError, ValueError):
        info.gen_config = {}
    return info


def list_models() -> List[ModelInfo]:
    if not MODELS_DIR.is_dir():
        return []
    entries = sorted(p for p in MODELS_DIR.iterdir() if p.is_dir() and not p.name.startswith("."))
    return [load_model_info(p) for p in entries]


# ── Predictors ────────────────────────────────────────────────────────────────

@dataclass
class PredictorInfo:
    """A predictor checkpoint, described by its file name."""

    name: str
    path: Path
    model_name: str = ""
    start: int = -1
    end: int = -1
    desc: str = ""
    size_bytes: int = 0
    ok: bool = True

    def fits(self, model_name: str) -> bool:
        """Return whether the predictor can be used with the model."""
        return self.ok and self.model_name in family_models(model_name)


def parse_predictor(path: Path) -> PredictorInfo:
    name = path.name
    info = PredictorInfo(name=name, path=path)
    try:
        info.size_bytes = path.stat().st_size
    except OSError:
        pass
    layers = _PRED_LAYERS_RE.search(name)
    if not layers or int(layers.group(2)) >= int(layers.group(3)):
        info.ok = False
        info.desc = "unrecognized file name"
        return info
    info.model_name = layers.group(1)
    info.start, info.end = int(layers.group(2)), int(layers.group(3))
    m = _PRED_CONFIG_RE.search(name)
    parts = []
    if m:
        parts.append(f"Mamba{m.group(1)} · d_model {m.group(3)} · {m.group(4)} layers")
    dtype = next((_PRED_DTYPES[f] for f in name.split(".") if f in _PRED_DTYPES), None)
    if dtype:
        parts.append(dtype)
    if info.size_bytes:
        parts.append(f"{info.size_bytes / 1024 ** 2:.0f} MiB")
    info.desc = " · ".join(parts)
    if not m:
        info.ok = False
        info.desc = "cannot parse the predictor config from its name"
    return info


def list_predictors() -> List[PredictorInfo]:
    if not PREDICTOR_DIR.is_dir():
        return []
    files = sorted(p for p in PREDICTOR_DIR.iterdir() if p.suffix == ".pt" and p.is_file())
    return [parse_predictor(p) for p in files]


def check_predictor_cover(preds: List[PredictorInfo], layer_num: int) -> Optional[str]:
    """Check that the predictors cover [0, layer_num) with contiguous, equal-sized layer ranges.

    Returns an error message, or None if the selection is valid.
    """
    if not preds:
        return "Select at least one predictor."
    preds = sorted(preds, key=lambda p: p.start)
    spans = {p.end - p.start for p in preds}
    if len(spans) > 1:
        return "All predictors must cover the same number of layers."
    pos = 0
    for p in preds:
        if p.start < pos:
            return f"Layer ranges overlap at layer {p.start} ({pos}-{p.start} covered twice)."
        if p.start > pos:
            return f"Layers {pos}-{p.start - 1} are not covered by any selected predictor."
        pos = p.end
    if pos != layer_num:
        return f"Layers {pos}-{layer_num - 1} are not covered (the model has {layer_num} layers)."
    return None


# ── Datasets ──────────────────────────────────────────────────────────────────

@dataclass
class DatasetInfo:
    """An evaluation set, with its number of prompts per source dataset."""

    name: str
    path: Path
    count: int = 0
    breakdown: Counter = field(default_factory=Counter)
    ok: bool = True


def load_dataset_info(path: Path) -> DatasetInfo:
    info = DatasetInfo(name=path.name, path=path)
    try:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "messages" not in row:
                    raise ValueError
                info.count += 1
                info.breakdown[row.get("dataset_name", "?")] += 1
    except (OSError, ValueError):
        info.ok = False
    return info


def list_datasets() -> List[DatasetInfo]:
    if not DATASET_DIR.is_dir():
        return []
    files = sorted(p for p in DATASET_DIR.iterdir() if p.suffix == ".jsonl" and p.is_file())
    return [load_dataset_info(p) for p in files]


def load_dataset_rows(path: Path, limit: int) -> List[Dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if len(rows) >= limit:
                break
            if line.strip():
                rows.append(json.loads(line))
    return rows


# ── GPUs ──────────────────────────────────────────────────────────────────────

@dataclass
class GPUInfo:
    """A GPU and its current load, with memory sizes in bytes."""

    index: int          # NVML index, in PCI bus order
    uuid: str
    name: str
    mem_total: int
    mem_used: int
    util: Optional[int]


def _visible_filter(gpus: List[GPUInfo]) -> List[GPUInfo]:
    """Keep the GPUs listed in CUDA_VISIBLE_DEVICES, or all of them if none matches."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is None or not env.strip():
        return gpus
    keep = []
    for tok in env.split(","):
        tok = tok.strip()
        for g in gpus:
            if (tok.isdigit() and int(tok) == g.index) or (tok and g.uuid.startswith(tok)):
                if g not in keep:
                    keep.append(g)
    return keep or gpus


def list_gpus() -> List[GPUInfo]:
    """List the visible GPUs through NVML, falling back to `nvidia-smi`."""
    gpus: List[GPUInfo] = []
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            for i in range(pynvml.nvmlDeviceGetCount()):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(h)
                uuid = pynvml.nvmlDeviceGetUUID(h)
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
                except pynvml.NVMLError:
                    util = None
                gpus.append(GPUInfo(i, uuid if isinstance(uuid, str) else uuid.decode(),
                                    name if isinstance(name, str) else name.decode(),
                                    int(mem.total), int(mem.used), util))
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        gpus = []
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=True,
            ).stdout
            for line in out.strip().splitlines():
                idx, uuid, name, total, used, util = [x.strip() for x in line.split(",")]
                gpus.append(GPUInfo(int(idx), uuid, name, int(total) * 1024 ** 2, int(used) * 1024 ** 2,
                                    int(util) if util.isdigit() else None))
        except Exception:
            return []
    return _visible_filter(gpus)
