"""Measure the decoding throughput of vLLM with the whole model on the GPU, as the full-load baseline.

    python benchmarks/e2e/fullload.py

The script checks the dataset and the models, asks for the model and the GPUs, and runs the same
prompts as `offload.py`, one request at a time. If more than one GPU is selected, the layers are
split across them by pipeline parallelism (PP). vLLM reports an error if the model does not fit.
"""
import math
import os
import re
import signal
import sys
import tempfile
import traceback
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, List

from rich import box
from rich.live import Live
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from offload import DATASET, MODELS, ask_model, check_files, is_target
from seqmoe.cli import catalog
from seqmoe.cli.catalog import DATASET_DIR, MODELS_DIR, GiB, GPUInfo, rel
from seqmoe.cli.main import _check_deps
from seqmoe.cli.render import StreamRenderer, WorkingLine, notice, render_input
from seqmoe.cli.runinfo import environment_rows
from seqmoe.cli.session import LOG_DIR, LoadView, PrefillStatus, RunLog, error_panel, log_tail
from seqmoe.cli.theme import (ACCENT, BULLET, CHECK, ELBOW, ERROR, MUTED, SPARK, SUBTLE, SUCCESS, WARN_SIGN,
                              console)
from seqmoe.cli.widgets import BACK, Option, multiselect, select
from seqmoe.cli.wizard import Config, Wizard

# Number of target GPUs that the whole model needs.
TARGET_COUNT = {"Qwen3-30B-A3B-Thinking-2507-FP8": 2, "GPT-OSS-120B": 1}

# The same limits as in `offload.py`.
MAX_TEST_NUM = 600
MAX_NEW_TOKENS = 8192
MAX_MODEL_LEN = 10240

PP_NOTE = ("With more than one GPU, vLLM runs with pipeline parallelism (PP). This is fair: PP approximates",
           "one large GPU, whereas TP would add compute and bandwidth.")

# Loading stages, each with the vLLM log message that marks its start.
STAGES = [
    ("Starting vLLM", None),
    ("Loading model weights", "Starting to load model"),
    ("Compiling the model (torch.compile)", "Model loading took"),
    ("Capturing CUDA graphs", "Capturing CUDA graphs"),
]


# ── Setup ─────────────────────────────────────────────────────────────────────

def show_target(model: str, gpus: List[GPUInfo]):
    """Tell whether the machine has the target GPU of the model."""
    names = ", ".join(sorted({gpu.name for gpu in gpus if is_target(model, gpu)}))
    if names:
        console.print(Text(f"  {CHECK} {names} is the target GPU of the artifact for {model}.",
                           style=f"bold {SUCCESS}"))
    else:
        names = ", ".join(sorted({gpu.name for gpu in gpus}))
        console.print(Panel(
            Text(f"{names} is not the target GPU of the artifact.\n"
                 f"The target GPU for {model} is the {MODELS[model]['gpu']}.\n\n"
                 f"You can still run the baseline, but the throughput will differ from the reported results.",
                 style=ERROR),
            title=Text(f" {WARN_SIGN} WARNING ", style=f"bold {ERROR}"), title_align="left",
            box=box.HEAVY, border_style=ERROR, padding=(1, 2)))
    console.print()


def ask_gpus(model: str, gpus: List[GPUInfo]):
    """Ask for any number of GPUs and return them, or `BACK`."""
    Wizard().header("full-load baseline on vLLM")
    show_target(model, gpus)
    console.print(Text.assemble((f"{BULLET} ", ACCENT), (f"Which GPUs should run {model}?", "bold")))
    console.print(Text.assemble((f"  {ELBOW} ", SUBTLE), ("On the target GPU, the whole model needs ", MUTED),
                                (f"{TARGET_COUNT[model]} × {MODELS[model]['gpu']}", f"bold {ACCENT}"),
                                (". You can select any number of GPUs.", MUTED)))
    for line in PP_NOTE:
        console.print(Text(f"    {line}", style=MUTED))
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
    return multiselect(options, validate=lambda chosen: None if chosen else "Select at least one GPU.")


def config_rows(model: str, gpus: List[GPUInfo], prompts: int) -> List[tuple]:
    n = len(gpus)
    return [
        ("Baseline", "vLLM  (full load)"),
        ("Model", model),
        ("Dataset", f"{DATASET}  ({prompts} prompts)"),
        ("MAX_TEST_NUM", f"{min(MAX_TEST_NUM, prompts):,}  (one request at a time)"),
        ("MAX_NEW_TOKENS", f"{MAX_NEW_TOKENS:,}"),
        ("MAX_MODEL_LEN", f"{MAX_MODEL_LEN:,}"),
        ("DO_SAMPLE", "1  (sampling)"),
        ("Parallelism", f"PP = {n}  (pipeline parallelism)" if n > 1 else "none  (single GPU)"),
        ("GPU", f"GPU {gpus[0].index} · {gpus[0].name}"),
        *[("", f"GPU {gpu.index} · {gpu.name}") for gpu in gpus[1:]],
    ]


def confirm(model: str, gpus: List[GPUInfo], rows: List[tuple]) -> bool:
    """Show the configuration. Returns False to choose the model and the GPUs again."""
    Wizard().header("full-load baseline on vLLM")
    for key, value in rows:
        console.print(Text.assemble((f"  {CHECK} " if key else "    ", SUCCESS), (f"{key:<17}", MUTED),
                                    (value, "bold")))
    console.print()
    others = [f"GPU {gpu.index}" for gpu in gpus if not is_target(model, gpu)]
    if others:
        notice(f"{', '.join(others)}: not the target GPU of the artifact ({MODELS[model]['gpu']}).",
               style=f"bold {ERROR}")
        console.print()
    return select([
        Option("Start vLLM", True, desc="Load the model and begin."),
        Option("Reconfigure", BACK, desc="Choose the model and the GPUs again."),
    ]) is not BACK


# ── Evaluation ────────────────────────────────────────────────────────────────

@contextmanager
def redirect_output(path: str):
    """Send stdout and stderr, also those of the vLLM processes, to a file. The console is not affected."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    with open(path, "ab", buffering=0) as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for fd, original in zip((1, 2), saved):
            os.dup2(original, fd)
            os.close(original)


class VLLMEngine:
    """vLLM with the whole model on the GPUs, serving one request at a time."""

    def __init__(self, model: str, gpus: List[GPUInfo]):
        # NVML numbers the GPUs in PCI bus order; make CUDA do the same.
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu.index) for gpu in gpus)
        # Forking is unsafe here, because the console refreshes in a thread.
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

        from vllm import LLM
        from vllm.sampling_params import RequestOutputKind
        self.llm = LLM(
            model=str(MODELS_DIR / model),
            pipeline_parallel_size=len(gpus),
            max_model_len=MAX_MODEL_LEN,
            disable_log_stats=False,    # records the time of the first and the last token
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.harmony = None
        if model == "GPT-OSS-120B":
            from seqmoe.inference.harmony import HarmonyChat
            self.harmony = HarmonyChat(self.tokenizer)
        # The model's generation config, as in the runs of SeqMoE.
        self.params = self.llm.get_default_sampling_params()
        self.params.skip_special_tokens = False
        self.params.output_kind = RequestOutputKind.DELTA

    def render_prompt(self, messages: List[Dict]) -> List[int]:
        """Convert a conversation to the same prompt tokens as SeqMoE."""
        if self.harmony is not None:
            return self.harmony.render(messages)
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text)["input_ids"]

    def generate(self, request_id: str, prompt_ids: List[int], max_tokens: int, on_text) -> float:
        """Run one request, passing the text to `on_text`, and return the decoding throughput.

        The throughput covers the tokens after the first one, timed inside the vLLM engine.
        """
        params = self.params.clone()
        params.max_tokens = max_tokens
        engine = self.llm.llm_engine
        engine.add_request(request_id, {"prompt_token_ids": prompt_ids}, params)
        num_tokens = 0
        while engine.has_unfinished_requests():
            for output in engine.step():
                num_tokens += len(output.outputs[0].token_ids)
                on_text(output.outputs[0].text)
                metrics = output.metrics
        seconds = metrics.last_token_ts - metrics.first_token_ts
        return (num_tokens - 1) / seconds if num_tokens > 1 and seconds > 0 else math.nan


class LoadCancelled(BaseException):
    """Raised instead of KeyboardInterrupt while vLLM loads, because vLLM ignores the latter there."""


def load(model: str, gpus: List[GPUInfo], lib_log: str) -> VLLMEngine:
    """Load the model while showing the progress."""
    def cancel(signum, frame):
        raise LoadCancelled

    view = LoadView(lib_log, STAGES)
    view.working = WorkingLine("Loading vLLM", "ctrl+c to cancel")
    default_handler = signal.signal(signal.SIGINT, cancel)
    try:
        with Live(view, console=console, refresh_per_second=8, transient=True,
                  redirect_stdout=False, redirect_stderr=False):
            return VLLMEngine(model, gpus)
    except LoadCancelled:
        raise KeyboardInterrupt from None
    finally:
        signal.signal(signal.SIGINT, default_handler)
        view.close()


def show_error(exc: Exception, lib_log: str):
    """Print the error, led by the first one that the vLLM processes logged, which is its cause."""
    # "(EngineCore pid=1) ERROR 01-01 00:00:00 [core.py:1] ValueError: ..." -> "ValueError: ..."
    cause = re.search(r"^(?:\([^)]*\) )?(?:ERROR .*?\] )?((?:\w+\.)*\w*Error: .+)$", log_tail(lib_log, 100000), re.M)
    head = [Text(f"{type(exc).__name__}: {exc}", style=ERROR)]
    if cause:
        head = [Text(cause.group(1), style=f"bold {ERROR}"), Text("")] + head
    tail = log_tail(lib_log, 30)
    traceback.print_exception(exc)
    sys.stderr.flush()
    error_panel("vLLM failed", head, tail, "vLLM output before the error (last 30 lines):", lib_log)


def release(engine: VLLMEngine):
    """Stop the vLLM processes, which takes a few seconds. Ctrl+C skips the wait."""
    try:
        with Live(WorkingLine("Releasing GPU memory"), console=console, transient=True,
                  refresh_per_second=15, redirect_stdout=False, redirect_stderr=False):
            engine.llm.llm_engine.engine_core.shutdown()
    except KeyboardInterrupt:
        pass


def fmt_tps(tps: float) -> str:
    return "—" if math.isnan(tps) else f"{tps:.2f} tokens/s"


def run_dataset(engine: VLLMEngine, rows: List[Dict], log: RunLog, results: List[float]):
    """Run the prompts one by one and append their decoding throughput to `results`."""
    n = len(rows)
    console.print(Text.assemble((f"{BULLET} ", ACCENT), ("Dataset ", "bold"), (DATASET, f"bold {ACCENT}"),
                                (f"   {n} request{'s' if n != 1 else ''} · Ctrl+C stops and reports", MUTED)))
    console.print()
    for i, row in enumerate(rows, 1):
        title = f"[{i}/{n}] {row.get('dataset_name', '')}"
        console.print(Rule(Text(f" {title} ", style="bold"), align="left", style=SUBTLE))
        render_input(row["messages"])
        prompt_ids = engine.render_prompt(row["messages"])
        budget = min(MAX_NEW_TOKENS, MAX_MODEL_LEN - len(prompt_ids))
        if budget < 1:
            notice(f"Skipped: the prompt ({len(prompt_ids):,} tokens) does not fit in MAX_MODEL_LEN "
                   f"({MAX_MODEL_LEN:,}).", style=ERROR)
            console.print()
            continue

        renderer = StreamRenderer(think_open=engine.tokenizer.decode(prompt_ids[-4:]).rstrip().endswith("<think>"),
                                  harmony=engine.harmony is not None)
        renderer.begin()
        status = PrefillStatus(len(prompt_ids))
        status.start()

        def on_text(text: str):
            status.stop()
            renderer.write(text)
        try:
            tps = engine.generate(str(i), prompt_ids, budget, on_text)
        finally:
            status.stop()
            renderer.end()
        results.append(tps)
        log._rows(title, [("Decoding throughput", fmt_tps(tps))])
        console.print(Text.assemble((f"  {ELBOW}  ", SUBTLE), ("Decoding throughput  ", MUTED),
                                    (fmt_tps(tps), f"bold {ACCENT}")))
        console.print()


def show_summary(results: List[float], log: RunLog):
    """Print and log the average decoding throughput. Every request has the same weight."""
    valid = [tps for tps in results if not math.isnan(tps)]
    average = fmt_tps(sum(valid) / len(valid) if valid else math.nan)
    title = f"Summary · {len(results)} request{'s' if len(results) != 1 else ''}"
    log._rows(title, [("Avg decoding throughput", average)])
    console.print(Panel(Text.assemble(("Avg decoding throughput   ", MUTED), (average, f"bold {ACCENT}")),
                        title=Text(f" {title} ", style="bold"), title_align="left",
                        box=box.ROUNDED, border_style=ACCENT, padding=(1, 2), expand=False))


def show_banner(model: str, gpus: List[GPUInfo], log: RunLog):
    grid = Table.grid(padding=(0, 2))
    grid.add_column(no_wrap=True, style=MUTED)
    grid.add_column(overflow="fold")
    grid.add_row("model:", Text(model, style="bold"))
    grid.add_row("runtime:", "vLLM, full load" + (f", PP = {len(gpus)}" if len(gpus) > 1 else ""))
    grid.add_row("gpu:", "\n".join(f"GPU {gpu.index} · {gpu.name}" for gpu in gpus))
    grid.add_row("logs:", rel(log.path))
    console.clear()
    console.print(Panel(grid, title=Text(f" {SPARK} Full-load baseline ", style=f"bold {ACCENT}"), title_align="left",
                        box=box.ROUNDED, border_style=SUBTLE, padding=(0, 1), expand=False))
    console.print()


def evaluate(model: str, gpus: List[GPUInfo], rows: List[tuple]) -> int:
    """Load the model, run the dataset and return the exit code."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = RunLog(str(LOG_DIR / f"fulload_{datetime.now():%Y%m%d_%H%M%S}.log"), None)
    log._rows("Configuration", rows)
    log._rows("Environment", environment_rows(Config(gpu_uuid=gpus[0].uuid)))
    show_banner(model, gpus, log)

    # Output of vLLM, kept only after an error.
    fd, lib_log = tempfile.mkstemp(prefix="fullload_lib_", suffix=".log")
    os.close(fd)
    results: List[float] = []
    engine, code = None, 0
    with redirect_output(lib_log):
        try:
            engine = load(model, gpus, lib_log)
            run_dataset(engine, catalog.load_dataset_rows(DATASET_DIR / DATASET, MAX_TEST_NUM), log, results)
        except KeyboardInterrupt:
            console.print()
            notice("Interrupted." if engine else "Loading cancelled.")
            code = 130
        except Exception as e:
            code = 1
            show_error(e, lib_log)
        if results:
            show_summary(results, log)
        log.close()
        if engine is not None:
            release(engine)
    if code != 1:
        os.remove(lib_log)
    return code


def main() -> int:
    if not _check_deps() or not check_files(predictors=False):
        return 1
    if not catalog.list_gpus():
        console.print(Text("✘ No NVIDIA GPU found (NVML and nvidia-smi both failed).", style=f"bold {ERROR}"))
        return 1
    prompts = catalog.load_dataset_info(DATASET_DIR / DATASET).count
    try:
        while True:
            model = ask_model()
            gpus = ask_gpus(model, catalog.list_gpus())
            if gpus is BACK:
                continue
            rows = config_rows(model, gpus, prompts)
            if confirm(model, gpus, rows):
                break
    except KeyboardInterrupt:
        console.print(Text("  Bye.", style=MUTED))
        return 0
    return evaluate(model, gpus, rows)


if __name__ == "__main__":
    sys.exit(main())
