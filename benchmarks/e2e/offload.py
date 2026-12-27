"""Evaluate SeqMoE at 45%, 35% and 25% Loaded, for reproducing the artifacts.

    python benchmarks/e2e/offload.py

The script checks the dataset, the models and the predictors, asks for the model and the GPU, and
replays the evaluation prompts once per capacity of the GPU expert cache. All other options are the
defaults of the `seqmoe` setup, and every run is displayed and logged like its Dataset mode.
"""
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

from rich import box
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from seqmoe.cli import catalog
from seqmoe.cli.catalog import DATASET_DIR, MODELS_DIR, PREDICTOR_DIR, ROOT, GiB, GPUInfo, rel
from seqmoe.cli.main import _check_deps
from seqmoe.cli.session import LOG_DIR, run_session
from seqmoe.cli.theme import (ACCENT, BULLET, CHECK, ELBOW, ERROR, MUTED, SUBTLE, SUCCESS, WARN_SIGN,
                              console)
from seqmoe.cli.widgets import BACK, Option, select
from seqmoe.cli.wizard import TITLES, Config, Wizard

DATASET = "infer_eval_dataset.jsonl"
LOADED = (45, 35, 25)   # percentage of the experts cached on the GPU, one run each

_TRAINING_SET = "codeforces.4500.gsm8k.4500.math.4500.openorca.27000.sharegpt.4500"
MODELS: Dict[str, Dict] = {
    "Qwen3-30B-A3B-Thinking-2507-FP8": {
        "predictors": [
            f"SeqMoE.Predictor.Qwen3-30B-A3B-Thinking-2507.{layers}.{_TRAINING_SET}.mamba2.3072.1024.3.128.True.s32.pt"
            for layers in ("0.24", "24.48")],
        "gpu": "RTX 4090",
        "gpu_pattern": r"RTX 4090$",    # excludes the 4090 D and the laptop GPU
        "download": "hf download Qwen/Qwen3-30B-A3B-Thinking-2507-FP8 "
                    "--local-dir llm_models/Qwen3-30B-A3B-Thinking-2507-FP8",
    },
    "GPT-OSS-120B": {
        "predictors": [
            f"SeqMoE.Predictor.GPT-OSS-120B.{layers}.{_TRAINING_SET}.mamba2.2304.1024.3.128.True.s32.pt"
            for layers in ("0.18", "18.36")],
        "gpu": "RTX PRO 6000 Blackwell",
        "gpu_pattern": r"RTX PRO 6000 Blackwell",
        "download": 'hf download openai/gpt-oss-120b --exclude "original/*" --exclude "metal/*" '
                    "--local-dir llm_models/GPT-OSS-120B",
    },
}
DATASET_DOWNLOAD = 'hf download BaiwanWang/SeqMoE-Eval --repo-type dataset --include "dataset/*" --local-dir .'
PREDICTOR_DOWNLOAD = 'hf download BaiwanWang/SeqMoE-Predictor --include "*.pt" --local-dir checkpoints'

# Options that depend on the capacity of the expert cache.
RUN_KEYS = ("num_slots", "preds_topk", "preds_times", "interval_rollout")


# ── Files ─────────────────────────────────────────────────────────────────────

def available_models() -> List[str]:
    return [name for name in MODELS if catalog.load_model_info(MODELS_DIR / name).supported]


def check_files(predictors: bool = True) -> bool:
    """Check the dataset, the models and, optionally, their predictors, and print how to download missing ones."""
    problems = []   # (description, missing files, download commands)

    dataset = catalog.load_dataset_info(DATASET_DIR / DATASET)
    if not dataset.ok or not dataset.count:
        problems.append(("The evaluation dataset is missing or unreadable:", [rel(dataset.path)], [DATASET_DOWNLOAD]))

    models = available_models()
    if not models:
        problems.append(("No model found. Download at least one of:", [rel(MODELS_DIR / name) for name in MODELS],
                         [spec["download"] for spec in MODELS.values()]))
    for name in models if predictors else []:
        missing = [rel(PREDICTOR_DIR / p) for p in MODELS[name]["predictors"] if not (PREDICTOR_DIR / p).is_file()]
        if missing:
            problems.append((f"Predictors of {name} are missing:", missing, [PREDICTOR_DOWNLOAD]))

    for title, files, commands in problems:
        console.print(Text(f"✘ {title}", style=f"bold {ERROR}"))
        for file in files:
            console.print(Text(f"    {file}"), soft_wrap=True)
        console.print(Text("  Download from Hugging Face:", style=MUTED))
        for command in commands:
            console.print(Text(f"    {command}", style="bold"), soft_wrap=True)
        console.print()
    if problems:
        console.print(Text(f"Run the commands in {ROOT}, then start this script again.", style=MUTED), soft_wrap=True)
    return not problems


# ── Setup ─────────────────────────────────────────────────────────────────────

def make_config(model: str, loaded: int, gpu: GPUInfo) -> Config:
    """Return the default configuration of the setup wizard for a model and a cache capacity."""
    num_slots = round(catalog.load_model_info(MODELS_DIR / model).total_experts * loaded / 100)
    return Config(
        mode="dataset",
        model=model,
        offload=1,
        predictors=MODELS[model]["predictors"],
        dataset=DATASET,
        num_slots=num_slots,
        max_new_tokens=8192,
        prefetch=1,
        predictor_dtype="bfloat16",
        max_test_num=min(600, catalog.load_dataset_info(DATASET_DIR / DATASET).count),
        max_static_cache_len=10240,
        do_sample=1,
        e2e_cuda_graph=1,
        offloadcg_compile=1,
        gpu_uuid=gpu.uuid,
        gpu_index=gpu.index,
        gpu_name=gpu.name,
        **catalog.slot_defaults(model, num_slots),
    )


def is_target(model: str, gpu: GPUInfo) -> bool:
    return re.search(MODELS[model]["gpu_pattern"], gpu.name) is not None


def ask_model() -> str:
    Wizard().header("artifact evaluation")
    console.print(Text.assemble((f"{BULLET} ", ACCENT), ("Which model do you want to evaluate?", "bold")))
    for i, (name, spec) in enumerate(MODELS.items()):
        console.print(Text.assemble((f"  {ELBOW} " if i == 0 else "    ", SUBTLE),
                                    (f"{name} must run on an ", MUTED), (spec["gpu"], f"bold {ACCENT}"), (".", MUTED)))
    console.print()
    available = available_models()
    return select([Option(name, name, hint=spec["gpu"] if name in available else f"not found in {rel(MODELS_DIR)}/",
                          disabled=name not in available)
                   for name, spec in MODELS.items()], allow_back=False)


def ask_gpu(model: str, gpus: List[GPUInfo]):
    """Ask for the GPU and return it, or `BACK`. The least used target GPU is preselected, if any."""
    Wizard().header("artifact evaluation")
    console.print(Text.assemble((f"{BULLET} ", ACCENT), (f"Which GPU should run {model}?", "bold")))
    console.print(Text.assemble((f"  {ELBOW} ", SUBTLE), ("The target GPU is the ", MUTED),
                                (MODELS[model]["gpu"], f"bold {ACCENT}"), (".", MUTED)))
    console.print()
    options = []
    for gpu in gpus:
        busy = gpu.mem_used > GiB
        hint = f"{gpu.mem_used / GiB:.1f} / {gpu.mem_total / GiB:.1f} GiB used"
        if gpu.util is not None:
            hint += f" · {gpu.util}% util"
        if busy:
            hint += "  (in use)"
        options.append(Option(f"GPU {gpu.index}  {gpu.name}", gpu, hint=hint,
                              hint_style="class:warn" if busy else "class:hint",
                              desc="Target GPU" if is_target(model, gpu) else "Not the target GPU"))
    default = min(range(len(gpus)), key=lambda i: (not is_target(model, gpus[i]), gpus[i].mem_used))
    return select(options, default=default)


def show_gpu(model: str, gpu: GPUInfo):
    """Tell whether the GPU is the target GPU of the model."""
    target = MODELS[model]["gpu"]
    if is_target(model, gpu):
        console.print(Text(f"  {CHECK} GPU {gpu.index} · {gpu.name} is the target GPU of the artifact for {model}.",
                           style=f"bold {SUCCESS}"))
    else:
        console.print(Panel(
            Text(f"GPU {gpu.index} · {gpu.name} is not the target GPU of the artifact.\n"
                 f"The target GPU for {model} is the {target}.\n\n"
                 f"You can still run the evaluation, but the throughput will differ from the reported results, "
                 f"and a GPU with less memory may run out of it.", style=ERROR),
            title=Text(f" {WARN_SIGN} WARNING ", style=f"bold {ERROR}"), title_align="left",
            box=box.HEAVY, border_style=ERROR, padding=(1, 2)))
    console.print()


def confirm(model: str, gpu: GPUInfo, configs: List[Config]) -> bool:
    """Show the configuration of all runs. Returns False to choose the model and the GPU again."""
    wizard = Wizard()
    wizard.cfg = configs[0]
    wizard.header("artifact evaluation")
    for line in wizard.summary_lines([k for k in wizard.active_keys() if k not in RUN_KEYS]):
        console.print(line)
    console.print()

    console.print(Text.assemble((f"{BULLET} ", ACCENT), (f"{len(configs)} runs, one after another", "bold")))
    table = Table(box=None, padding=(0, 3, 0, 0), header_style=MUTED)
    table.add_column("  Loaded")
    for key in RUN_KEYS:
        table.add_column(TITLES[key], justify="right")
    for loaded, cfg in zip(LOADED, configs):
        table.add_row(Text(f"  {loaded}%", style=f"bold {ACCENT}"), *[f"{getattr(cfg, k):,}" for k in RUN_KEYS])
    console.print(table)
    console.print()

    show_gpu(model, gpu)
    return select([
        Option("Start SeqMoE", True, desc="Load the model and begin."),
        Option("Reconfigure", BACK, desc="Choose the model and the GPU again."),
    ]) is not BACK


# ── Results ───────────────────────────────────────────────────────────────────

def read_log(path: Path) -> Dict[str, str]:
    """Return the rows of a run log by name. The number of requests is added from the summary title."""
    text = path.read_text(encoding="utf-8")
    rows = dict(re.findall(r"^  (\S.*?) {2,}(.+)$", text, re.M))
    summary = re.search(r"^Summary · (\d+)", text, re.M)
    if summary:
        rows["Requests"] = summary.group(1)
    return rows


def find_log(cfg: Config, before: set) -> Optional[Path]:
    """Return the log written since `before` on the GPU of `cfg`, as other sessions may be running."""
    gpu = f"GPU {cfg.gpu_index} · {cfg.gpu_name}"
    return next((p for p in sorted(set(LOG_DIR.glob("*.log")) - before) if read_log(p).get("GPU") == gpu), None)


def show_results(model: str, gpu: GPUInfo, logs: List[Optional[Path]]):
    """Print the averages of all runs, since each run clears the screen of the previous one."""
    table = Table(box=None, padding=(0, 3, 0, 0), header_style=MUTED)
    table.add_column("Loaded")
    for title in ("Requests", "Throughput", "Hit rate"):
        table.add_column(title, justify="right")
    table.add_column("Log", overflow="fold")
    for loaded, log in zip(LOADED, logs):
        rows = read_log(log) if log else {}
        table.add_row(f"{loaded}%", rows.get("Requests", "0"),
                      Text(rows.get("Avg decoding throughput", "—"), style=f"bold {ACCENT}"),
                      Text(rows.get("Avg expert hit rate", "—"), style=f"bold {ACCENT}"),
                      rel(log) if log else "—")
    console.print()
    console.print(Panel(table, title=Text(f" {model} on {gpu.name} ", style="bold"), title_align="left",
                        box=box.ROUNDED, border_style=ACCENT, padding=(1, 2), expand=False))


def main() -> int:
    if not _check_deps() or not check_files():
        return 1
    if not catalog.list_gpus():
        console.print(Text("✘ No NVIDIA GPU found (NVML and nvidia-smi both failed).", style=f"bold {ERROR}"))
        return 1

    try:
        while True:
            model = ask_model()
            gpu = ask_gpu(model, catalog.list_gpus())
            if gpu is BACK:
                continue
            configs = [make_config(model, loaded, gpu) for loaded in LOADED]
            if confirm(model, gpu, configs):
                break
    except KeyboardInterrupt:
        console.print(Text("  Bye.", style=MUTED))
        return 0

    logs, failed = [], False
    try:
        for i, cfg in enumerate(configs):
            before = set(LOG_DIR.glob("*.log"))
            code = run_session(cfg)
            logs.append(find_log(cfg, before))
            failed = failed or code != 0
            # A run that was interrupted or failed does not have to end the evaluation.
            if code != 0 and i + 1 < len(configs):
                console.print()
                if not select([Option(f"Continue with {LOADED[i + 1]}% Loaded", True),
                               Option("Stop the evaluation", False)], allow_back=False):
                    break
    except KeyboardInterrupt:
        failed = True
    show_results(model, gpu, logs)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
