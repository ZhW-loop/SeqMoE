"""Setup wizard that collects the configuration, one screen per option.

Esc returns to the previous screen, and the answers so far are listed at the top. The confirmed
configuration is saved and offered again on the next launch.
"""
import json
import os
import socket
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Dict, List, Optional

from rich.text import Text

from . import catalog
from .catalog import GiB, ModelInfo, MODELS_DIR, PREDICTOR_DIR, DATASET_DIR, SUPPORTED_MODELS, rel
from .theme import console, ACCENT, MUTED, SUBTLE, SUCCESS, WARNING, ERROR, SPARK, BULLET, ELBOW, CHECK
from .widgets import BACK, Option, Preset, select, multiselect, number_input

# Per-user file under $XDG_CONFIG_HOME (default: ~/.config).
LAST_CONFIG = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "seqmoe" / "last_config.json"


@dataclass
class Config:
    """The options of a run. None marks an option that has not been set."""

    mode: Optional[str] = None                  # "chat" | "dataset" | "api"
    model: Optional[str] = None
    offload: Optional[int] = None
    predictors: List[str] = field(default_factory=list)
    dataset: Optional[str] = None
    num_slots: Optional[int] = None
    max_new_tokens: Optional[int] = None
    prefetch: int = 1
    preds_topk: Optional[int] = None
    preds_times: Optional[int] = None
    interval_rollout: int = 1
    predictor_dtype: str = "bfloat16"           # "bfloat16" | "float32"
    max_test_num: Optional[int] = None
    max_static_cache_len: Optional[int] = None
    do_sample: Optional[int] = None
    e2e_cuda_graph: Optional[int] = None
    offloadcg_compile: Optional[int] = None
    gpu_uuid: Optional[str] = None
    gpu_index: Optional[int] = None
    gpu_name: Optional[str] = None
    api_host: Optional[str] = None
    api_port: Optional[int] = None

    @property
    def model_path(self) -> str:
        return str(MODELS_DIR / self.model)

    @property
    def predictor_paths(self) -> List[str]:
        return [str(PREDICTOR_DIR / p) for p in self.predictors]

    @property
    def dataset_path(self) -> Path:
        return DATASET_DIR / self.dataset

    @property
    def api_url(self) -> str:
        return f"http://{self.api_host}:{self.api_port}/v1"


TITLES = {
    "mode": "Mode",
    "model": "Model",
    "offload": "OFFLOAD",
    "predictors": "Predictors",
    "dataset": "Dataset",
    "api_host": "API_HOST",
    "api_port": "API_PORT",
    "num_slots": "NUM_SLOTS",
    "max_new_tokens": "MAX_NEW_TOKENS",
    "prefetch": "PREFETCH",
    "preds_topk": "PREDS_TOPK",
    "preds_times": "PREDS_TIMES",
    "interval_rollout": "INTERVAL_ROLLOUT",
    "predictor_dtype": "PREDICTOR_DTYPE",
    "max_test_num": "MAX_TEST_NUM",
    "max_static_cache_len": "MAX_STATIC_CACHE_LEN",
    "do_sample": "DO_SAMPLE",
    "e2e_cuda_graph": "E2E_USE_CUDA_GRAPH",
    "offloadcg_compile": "OFFLOADCG_USE_TORCH_COMPILE",
    "gpu": "GPU",
}

# The steps in order, each with the condition under which it applies.
STEPS: List[tuple] = [
    ("mode", lambda c: True),
    ("model", lambda c: True),
    ("offload", lambda c: True),
    ("predictors", lambda c: c.offload != 0),
    ("dataset", lambda c: c.mode == "dataset"),
    ("api_host", lambda c: c.mode == "api"),
    ("api_port", lambda c: c.mode == "api"),
    ("num_slots", lambda c: c.offload != 0),
    ("max_new_tokens", lambda c: True),
    ("prefetch", lambda c: c.offload != 0),
    ("preds_topk", lambda c: c.offload != 0 and c.prefetch != 0),
    ("preds_times", lambda c: c.offload != 0),
    ("interval_rollout", lambda c: c.offload != 0 and c.preds_times != 1),
    ("predictor_dtype", lambda c: c.offload != 0),
    ("max_test_num", lambda c: c.mode == "dataset"),
    ("max_static_cache_len", lambda c: True),
    ("do_sample", lambda c: True),
    ("e2e_cuda_graph", lambda c: True),
    ("offloadcg_compile", lambda c: c.offload != 0 and c.e2e_cuda_graph != 0),
    ("gpu", lambda c: True),
]


class _Quit(Exception):
    """Raised to leave the wizard."""
    pass


def _gib(n: float) -> str:
    return f"{n / GiB:.1f} GiB"


MODE_NAMES = {"chat": "Chat", "dataset": "Dataset", "api": "API"}
PREDICTOR_DTYPES = ["bfloat16", "float32"]
API_HOSTS = {"127.0.0.1": "this machine only", "0.0.0.0": "all network interfaces"}


def port_error(host: str, port: int) -> Optional[str]:
    """Return why the server cannot listen on host:port, or None if it can."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError as e:
            return f"Cannot listen on {host}:{port}: {e.strerror or e}."
    return None


def _bool_options(on: Option, off: Option) -> List[Option]:
    on.value, off.value = 1, 0
    return [on, off]


class Wizard:
    """Walks through the steps and fills in a `Config`.

    Each `ask_<key>` method shows the screen of one option and returns the answer, or `BACK`.
    """

    def __init__(self):
        self.cfg = Config()
        self.models: Dict[str, ModelInfo] = {}
        self.datasets: Dict[str, catalog.DatasetInfo] = {}

    # ── Helpers ───────────────────────────────────────────────────────────────

    @property
    def model(self) -> ModelInfo:
        """The selected model."""
        if self.cfg.model not in self.models:
            self.models[self.cfg.model] = catalog.load_model_info(MODELS_DIR / self.cfg.model)
        return self.models[self.cfg.model]

    @property
    def slot_defaults(self) -> Dict[str, int]:
        """The defaults of the predictor options for the selected model and NUM_SLOTS."""
        return catalog.slot_defaults(self.cfg.model, self.cfg.num_slots)

    def dataset_info(self) -> catalog.DatasetInfo:
        if self.cfg.dataset not in self.datasets:
            self.datasets[self.cfg.dataset] = catalog.load_dataset_info(DATASET_DIR / self.cfg.dataset)
        return self.datasets[self.cfg.dataset]

    def active_keys(self) -> List[str]:
        """Return the keys of the steps that apply to the current answers."""
        return [k for k, cond in STEPS if cond(self.cfg)]

    def fmt(self, key: str) -> str:
        """Format the answer of a step for the summary."""
        c = self.cfg
        v = getattr(c, key, None) if key != "gpu" else c.gpu_uuid
        if v is None or v == []:
            return "—"
        if key == "mode":
            return MODE_NAMES.get(v, str(v))
        if key == "api_host":
            return f"{v}  ({API_HOSTS.get(v, 'custom')})"
        if key == "api_port":
            return f"{v}  ({c.api_url})" if c.api_host else str(v)
        if key == "offload":
            return "1  (offload experts)" if v else "0  (full load)"
        if key == "prefetch":
            return "1  (predictive prefetching)" if v else "0  (load on miss)"
        if key == "interval_rollout":
            return "1  (every 4 steps)" if v else "0  (every step)"
        if key == "predictors":
            ranges = []
            for name in v:
                p = catalog.parse_predictor(PREDICTOR_DIR / name)
                ranges.append((p.start, p.end))
            return f"{len(v)} file{'s' if len(v) > 1 else ''} · layers " + ", ".join(
                f"{a}-{b}" for a, b in sorted(ranges))
        if key == "dataset":
            return f"{v}  ({self.dataset_info().count} prompts)"
        if key == "num_slots":
            m = self.model
            return f"{v:,}  ({v / m.total_experts * 100:.1f}% of experts · ~{_gib(v * m.expert_bytes)})"
        if key == "max_static_cache_len":
            return f"{v:,}  (~{_gib(v * self.model.kv_bytes_per_token)} KV cache)"
        if key == "do_sample":
            return "1  (sampling)" if v else "0  (greedy)"
        if key == "e2e_cuda_graph":
            return "1  (CUDA graphs)" if v else "0  (eager)"
        if key == "offloadcg_compile":
            return "1  (torch.compile)" if v else "0  (no compile)"
        if key == "gpu":
            return f"GPU {c.gpu_index} · {c.gpu_name}"
        if isinstance(v, int):
            return f"{v:,}"
        return str(v)

    def summary_lines(self, keys: List[str]) -> List[Text]:
        width = max(len(t) for t in TITLES.values()) + 3   # same alignment on every screen
        return [Text.assemble((f"  {CHECK} ", SUCCESS), (f"{TITLES[k]:<{width}}", MUTED), (self.fmt(k), "bold"))
                for k in keys]

    def header(self, right: str = ""):
        console.clear()
        console.print(Text.assemble((f"{SPARK} ", f"bold {ACCENT}"), ("SeqMoE", f"bold {ACCENT}"),
                                    ("  setup", MUTED), (f"  ·  {right}" if right else "", SUBTLE)))
        console.print()

    def screen(self, key: str, title: str, lines: List):
        """Draw the screen of a step: the previous answers, the title and the description."""
        active = self.active_keys()
        pos = active.index(key) + 1
        self.header(f"step {pos} of {len(active)}")
        done = self.summary_lines(active[:pos - 1])
        for line in done:
            console.print(line)
        if done:
            console.print()
        console.print(Text.assemble((f"{BULLET} ", ACCENT), (title, "bold")))
        for i, line in enumerate(lines):
            prefix = f"  {ELBOW} " if i == 0 else "    "
            body = line if isinstance(line, Text) else Text(line, style=MUTED)
            console.print(Text(prefix, style=SUBTLE) + body)
        console.print()

    def missing(self, what: str, folder: Path, created: bool, examples) -> bool:
        """Report an empty folder with example commands, then ask as `rescan_or_quit` does."""
        state = "was created" if created else "is empty"
        console.print(Text(f"    {folder.name}/ {state}: no {what} found.", style=WARNING))
        console.print(Text(f"    Put them into {rel(folder)}/, a symlink is fine:", style=MUTED))
        for example in ([examples] if isinstance(examples, str) else examples):
            console.print(Text(f"      {example}", style="bold"))
        console.print()
        return self.rescan_or_quit()

    @staticmethod
    def rescan_or_quit():
        """Return "rescan" or `BACK`. Raises `_Quit` if the user chooses to quit."""
        choice = select([Option("Rescan", "rescan", desc="Look again after adding files"),
                         Option("Quit", "quit")])
        if choice == "quit":
            raise _Quit()
        return choice

    # ── Steps ─────────────────────────────────────────────────────────────────

    def ask_mode(self):
        self.screen("mode", "Chat, Dataset or API", ["How do you want to drive SeqMoE?"])
        opts = [
            Option("Chat", "chat", desc="Chat freely: type any prompt and watch the answer stream back token by token."),
            Option("Dataset", "dataset", desc="Benchmark on a dataset: replay its prompts back to back and report the averages."),
            Option("API", "api", desc="Serve an OpenAI-compatible API (/v1/chat/completions) for agent frameworks; "
                                      "every request is reported as it completes."),
        ]
        modes = [o.value for o in opts]
        default = modes.index(self.cfg.mode) if self.cfg.mode in modes else 0
        return select(opts, default=default, allow_back=False)

    def ask_model(self):
        while True:
            created = catalog.ensure_dir(MODELS_DIR)
            models = catalog.list_models()
            self.screen("model", "Model", [
                f"Checkpoints found under {rel(MODELS_DIR)}/ (Hugging Face format; symlinks are fine).",
                Text(f"Supported models: {', '.join(SUPPORTED_MODELS)}.", style=f"bold {ACCENT}"),
            ])
            if not models:
                if self.missing("models", MODELS_DIR, created,
                                [f"ln -s /path/to/{name} {rel(MODELS_DIR)}/"
                                 for name in SUPPORTED_MODELS]) is BACK:
                    return BACK
                continue
            self.models.update({m.name: m for m in models})
            opts = []
            for m in models:
                if m.supported:
                    hint = f"{m.layers} layers · {m.experts} experts/layer · {_gib(m.total_bytes)}"
                    desc = f"→ {m.link_target}" if m.link_target else ""
                else:
                    hint, desc = m.reason, ""
                opts.append(Option(m.name, m.name, hint=hint, desc=desc, disabled=not m.supported))
            if not any(not o.disabled for o in opts):
                console.print(Text("    None of these models is supported. Supported: "
                                   + ", ".join(SUPPORTED_MODELS), style=ERROR))
                console.print()
                if self.rescan_or_quit() is BACK:
                    return BACK
                continue
            names = [m.name for m in models]
            default = names.index(self.cfg.model) if self.cfg.model in names else 0
            return select(opts, default=default)

    def ask_offload(self):
        m = self.model
        self.screen("offload", "OFFLOAD", [
            "Whether to offload the MoE experts. SeqMoE is an offloading system: expert weights live in",
            "host memory and only a cache of NUM_SLOTS experts stays on the GPU, filled ahead of time by",
            "the expert predictors. Full load keeps the whole model on the GPU, for comparison.",
        ])
        opts = _bool_options(
            Option("1  Offload (SeqMoE)", desc="Experts in host memory, a GPU expert cache and predictive prefetching."),
            Option("0  Full load", desc=f"The whole model on the GPU (~{_gib(m.total_bytes)} of weights), no offloading."),
        )
        return select(opts, default=1 if self.cfg.offload == 0 else 0)

    def ask_predictors(self):
        m = self.model
        while True:
            created = catalog.ensure_dir(PREDICTOR_DIR)
            preds = catalog.list_predictors()
            self.screen("predictors", "Predictors", [
                "Expert predictors forecast which experts the upcoming tokens will be routed to, so they are",
                "prefetched before they are needed. Each checkpoint covers a range of layers: select a set",
                f"that together covers all {m.layers} layers of {m.name}. Read from {rel(PREDICTOR_DIR)}/.",
            ])
            if not preds:
                family = SUPPORTED_MODELS[m.name]["family"]
                if self.missing("predictors", PREDICTOR_DIR, created,
                                f"ln -s /path/to/SeqMoE.Predictor.{family}.*.pt {rel(PREDICTOR_DIR)}/") is BACK:
                    return BACK
                continue
            opts = []
            for p in preds:
                usable = p.fits(m.name)
                if not p.ok:
                    hint = p.desc
                elif not usable:
                    hint = f"for {p.model_name}"
                else:
                    hint = p.desc
                label = f"layers {p.start}-{p.end}" if p.start >= 0 else "layers ?"
                opts.append(Option(label, p, hint=hint, desc=p.name, disabled=not usable))
            usable = [i for i, o in enumerate(opts) if not o.disabled]
            if not usable:
                console.print(Text(f"    No predictor here is for {m.name}.", style=ERROR))
                console.print()
                if self.rescan_or_quit() is BACK:
                    return BACK
                continue
            if self.cfg.predictors:
                pre = [i for i, p in enumerate(preds) if p.name in self.cfg.predictors]
            else:
                # The files named after the model itself come first, then those of its whole family.
                own = [i for i in usable if preds[i].model_name == m.name]
                pre = next((c for c in (own, usable)
                            if catalog.check_predictor_cover([preds[i] for i in c], m.layers) is None), [])
            res = multiselect(opts, selected=pre,
                              validate=lambda vals: catalog.check_predictor_cover(vals, m.layers))
            if res is BACK:
                return BACK
            return [p.name for p in sorted(res, key=lambda p: p.start)]

    def ask_dataset(self):
        while True:
            created = catalog.ensure_dir(DATASET_DIR)
            datasets = catalog.list_datasets()
            self.screen("dataset", "Dataset", [
                f"Evaluation sets in {rel(DATASET_DIR)}/*.jsonl; every line holds a complete chat (\"messages\").",
            ])
            if not datasets:
                if self.missing("datasets", DATASET_DIR, created,
                                f"ln -s /path/to/infer_eval_dataset.jsonl {rel(DATASET_DIR)}/") is BACK:
                    return BACK
                continue
            self.datasets.update({d.name: d for d in datasets})
            opts = []
            for d in datasets:
                if d.ok:
                    desc = " · ".join(f"{k} {n}" for k, n in d.breakdown.most_common())
                    opts.append(Option(d.name, d.name, hint=f"{d.count} prompts", desc=desc, disabled=d.count == 0))
                else:
                    opts.append(Option(d.name, d.name, hint="unreadable (not a messages jsonl)", disabled=True))
            if all(o.disabled for o in opts):
                console.print(Text("    No usable dataset here.", style=ERROR))
                console.print()
                if self.rescan_or_quit() is BACK:
                    return BACK
                continue
            names = [d.name for d in datasets]
            default = names.index(self.cfg.dataset) if self.cfg.dataset in names else 0
            return select(opts, default=default)

    def ask_api_host(self):
        self.screen("api_host", "API_HOST", [
            "The address the OpenAI-compatible API listens on. It has no authentication: anyone who can",
            "reach the address can use the model.",
        ])
        opts = [Option(f"{host}", host, hint=note) for host, note in API_HOSTS.items()]
        opts[0].desc = "Agents on this machine only (recommended)."
        opts[1].desc = "Reachable from other machines too."
        hosts = list(API_HOSTS)
        return select(opts, default=hosts.index(self.cfg.api_host) if self.cfg.api_host in hosts else 0)

    def ask_api_port(self):
        host = self.cfg.api_host
        self.screen("api_port", "API_PORT", [
            f"The TCP port the API listens on; clients use http://{host}:<port>/v1 as the OpenAI base URL.",
            "Requests are served one at a time, in order of arrival.",
        ])

        def validate(v):
            if not 1 <= v <= 65535:
                return "API_PORT must be between 1 and 65535."
            return port_error(host, v)
        return number_input([Preset(v) for v in (8000, 8080, 30000)], 8000, validate,
                            current=self.cfg.api_port)

    def ask_num_slots(self):
        m = self.model
        total = m.total_experts
        self.screen("num_slots", "NUM_SLOTS", [
            "How many experts stay resident on the GPU: the capacity of SeqMoE's device expert cache.",
            f"{m.name} has {m.layers} layers × {m.experts} experts = {total:,} experts "
            f"(~{_gib(total * m.expert_bytes)} in {m.expert_dtype}).",
            "More slots raise the hit rate and cost GPU memory; experts that miss are loaded from host memory.",
        ])
        spec = SUPPORTED_MODELS[m.name]
        presets = [Preset(v, f"{v / total * 100:4.1f}% of experts · ~{_gib(v * m.expert_bytes)}")
                   for v in spec["slots"]]

        def validate(v):
            if not 1 <= v <= total:
                return f"NUM_SLOTS must be between 1 and {total:,}."
            return None
        return number_input(presets, spec["default_slots"], validate, current=self.cfg.num_slots)

    def ask_max_new_tokens(self):
        self.screen("max_new_tokens", "MAX_NEW_TOKENS", [
            "The maximum number of tokens decoded per request; generation stops earlier at the end-of-turn token.",
            "Thinking models reason at length before they answer, so leave them plenty of room.",
        ] + (["In API mode it caps every request; a request's max_tokens can only lower it."]
             if self.cfg.mode == "api" else []))
        presets = [Preset(v) for v in (1024, 2048, 4096, 8192, 16384)]
        return number_input(presets, 8192,
                            lambda v: None if v >= 1 else "MAX_NEW_TOKENS must be at least 1.", unit="tokens",
                            current=self.cfg.max_new_tokens)

    def ask_prefetch(self):
        self.screen("prefetch", "PREFETCH", [
            "Whether to load the predicted experts into the GPU cache before they are needed. Without it, experts",
            "are loaded only when they miss; the predictors still decide which experts the cache keeps.",
        ])
        opts = _bool_options(
            Option("1  Prefetch", desc="Load predicted experts ahead of time (recommended)."),
            Option("0  No prefetch", desc="Load experts on a miss only, for comparison."),
        )
        return select(opts, default=1 if self.cfg.prefetch == 0 else 0)

    def ask_preds_topk(self):
        m = self.model
        self.screen("preds_topk", "PREDS_TOPK", [
            "How many experts per layer the predictor prefetches at each prediction.",
            f"{m.name} routes every token to {m.topk} of the {m.experts} experts in a layer; a larger top-k covers",
            "more of the experts actually used, but moves more weights from host memory.",
        ])
        presets = [Preset(v) for v in (4, 5, 6, 8, 10, 12, 16)]
        return number_input(presets, self.slot_defaults["preds_topk"],
                            lambda v: None if 1 <= v <= m.experts else f"PREDS_TOPK must be between 1 and {m.experts}.",
                            unit="experts", current=self.cfg.preds_topk)

    def ask_preds_times(self):
        self.screen("preds_times", "PREDS_TIMES", [
            "How many decoding steps ahead the predictor forecasts the experts the cache will need.",
            "Nearer steps weigh more in the cache-replacement scores, so the cache keeps what is needed soonest.",
        ])
        presets = [Preset(v) for v in (1, 2, 4, 6, 8)]
        return number_input(presets, self.slot_defaults["preds_times"],
                            lambda v: None if 1 <= v <= 64 else "PREDS_TIMES must be between 1 and 64.", unit="steps",
                            current=self.cfg.preds_times)

    def ask_interval_rollout(self):
        self.screen("interval_rollout", "INTERVAL_ROLLOUT", [
            "How often the predictor looks PREDS_TIMES steps ahead to refresh the cache-replacement scores. That",
            "rollout takes time in the decoding step it runs in; prefetching predicts every step either way.",
        ])
        opts = _bool_options(
            Option("1  Every 4 steps", desc="Reuse the scores in between: faster, with nearly the same hit rate."),
            Option("0  Every step", desc="Always the latest scores, high eviction accuracy."),
        )
        for opt in opts:
            if opt.value == self.slot_defaults["interval_rollout"]:
                opt.hint = "(default)"
        return select(opts, default=1 if self.cfg.interval_rollout == 0 else 0)

    def ask_predictor_dtype(self):
        self.screen("predictor_dtype", "PREDICTOR_DTYPE", [
            "The precision the predictors run in, whatever precision their checkpoints are stored in.",
        ])
        opts = [
            Option("bfloat16", "bfloat16", desc="Half the predictor memory of float32, with nearly the same recall (recommended)."),
            Option("float32", "float32", desc="Full precision, for comparison."),
        ]
        return select(opts, default=PREDICTOR_DTYPES.index(self.cfg.predictor_dtype))

    def ask_max_test_num(self):
        d = self.dataset_info()
        self.screen("max_test_num", "MAX_TEST_NUM", [
            f"How many requests to run from {d.name} ({d.count} prompts, taken in file order).",
            "They run back to back and the averages are reported at the end; Ctrl+C stops early and still reports.",
        ])
        values = [v for v in (10, 50, 100, 600) if v <= d.count]
        if d.count not in values:
            values.append(d.count)
        current = min(self.cfg.max_test_num or 600, d.count)
        return number_input([Preset(v) for v in values], None,
                            lambda v: None if 1 <= v <= d.count else f"MAX_TEST_NUM must be between 1 and {d.count}.",
                            unit="requests", current=current)

    def ask_max_static_cache_len(self):
        m = self.model
        mnt = self.cfg.max_new_tokens
        per_tok = m.kv_bytes_per_token
        self.screen("max_static_cache_len", "MAX_STATIC_CACHE_LEN", [
            "Capacity of the KV cache in tokens (prompt + generated). SeqMoE currently uses a static KV cache,",
            "preallocated at this length, so this value directly sets",
            f"the KV-cache memory: {per_tok / 1024:.0f} KiB per token for {m.name}.",
            f"It must exceed MAX_NEW_TOKENS ({mnt:,}); a request whose prompt would overflow it gets its decoding",
            "budget trimmed to fit.",
        ])
        presets = [Preset(v, f"~{_gib(v * per_tok)} KV cache") for v in (4096, 8192, 10240, 16384, 32768)]

        def validate(v):
            if v <= mnt:
                return f"MAX_STATIC_CACHE_LEN must be larger than MAX_NEW_TOKENS ({mnt:,}) to leave room for the prompt."
            return None
        return number_input(presets, 10240, validate, unit="tokens", current=self.cfg.max_static_cache_len)

    def ask_do_sample(self):
        gc = self.model.gen_config
        official = " · ".join(f"{k.replace('_', '-')} {gc[k]}" for k in ("temperature", "top_p", "top_k") if k in gc)
        self.screen("do_sample", "DO_SAMPLE", ["Whether the LLM samples its next token or decodes greedily."]
                    + (["In API mode, the default for requests that set no temperature; temperature 0 is greedy."]
                       if self.cfg.mode == "api" else []))
        opts = _bool_options(
            Option("1  Sampling", desc=f"The model's official generation config: {official or 'from generation_config.json'}."),
            Option("0  Greedy", desc="Always the most likely token: deterministic, but thinking models tend to repeat themselves."),
        )
        return select(opts, default=1 if self.cfg.do_sample == 0 else 0)

    def ask_e2e_cuda_graph(self):
        if self.cfg.offload:
            self.screen("e2e_cuda_graph", "E2E_USE_CUDA_GRAPH", [
                "Whether to decode on SeqMoE's Graph-Compatible Offloading Runtime: every decode step, including",
                "the expert-cache lookups, the loads of missed experts and the predictor-driven prefetches, is",
                "captured into CUDA graphs and replayed, which takes the CPU off the critical path.",
            ])
            opts = _bool_options(
                Option("1  Graph-Compatible Offloading Runtime", desc="The whole decode step in CUDA graphs (recommended)."),
                Option("0  Eager", desc="Plain PyTorch with router hooks: far more CPU overhead per token."),
            )
        else:
            self.screen("e2e_cuda_graph", "E2E_USE_CUDA_GRAPH", [
                "Whether to capture the decode step into CUDA graphs.",
            ])
            opts = _bool_options(
                Option("1  CUDA graphs", desc="torch.compile (reduce-overhead) on the static-cache decode step."),
                Option("0  Eager", desc="Plain PyTorch decoding."),
            )
        return select(opts, default=1 if self.cfg.e2e_cuda_graph == 0 else 0)

    def ask_offloadcg_compile(self):
        self.screen("offloadcg_compile", "OFFLOADCG_USE_TORCH_COMPILE", [
            "Whether to fuse each decode segment with torch.compile before it is captured into a CUDA graph.",
            "Faster decoding for a longer warm-up; choose 0 if you run into torch.compile errors.",
        ])
        opts = _bool_options(
            Option("1  torch.compile + CUDA graph", desc="Fused kernels inside the graphs (recommended)."),
            Option("0  CUDA graph only", desc="Capture the segments as they are, without compiling."),
        )
        return select(opts, default=1 if self.cfg.offloadcg_compile == 0 else 0)

    def ask_gpu(self):
        while True:
            gpus = catalog.list_gpus()
            self.screen("gpu", "GPU", ["SeqMoE runs on a single GPU. Pick the one to use:"])
            if not gpus:
                console.print(Text("    No NVIDIA GPU found (NVML and nvidia-smi both failed).", style=ERROR))
                console.print()
                if self.rescan_or_quit() is BACK:
                    return BACK
                continue
            opts = []
            for g in gpus:
                busy = g.mem_used > GiB
                util = f" · {g.util}% util" if g.util is not None else ""
                hint = f"{_gib(g.mem_used)} / {_gib(g.mem_total)} used{util}" + ("  (in use)" if busy else "")
                opts.append(Option(f"GPU {g.index}  {g.name}", g, hint=hint,
                                   hint_style="class:warn" if busy else "class:hint"))
            uuids = [g.uuid for g in gpus]
            if self.cfg.gpu_uuid in uuids:
                default = uuids.index(self.cfg.gpu_uuid)
            else:
                default = min(range(len(gpus)), key=lambda i: gpus[i].mem_used)
            res = select(opts, default=default)
            return res

    # ── Flow ──────────────────────────────────────────────────────────────────

    def set(self, key: str, value):
        """Store the answer of a step."""
        changed = key != "gpu" and getattr(self.cfg, key) != value
        if key == "gpu":
            self.cfg.gpu_uuid, self.cfg.gpu_index, self.cfg.gpu_name = value.uuid, value.index, value.name
        else:
            setattr(self.cfg, key, value)
        if key == "model":
            # Predictors are specific to a model family: drop those of another one.
            self.cfg.predictors = [p for p in self.cfg.predictors
                                   if catalog.parse_predictor(PREDICTOR_DIR / p).fits(value)]
            if changed:
                self.cfg.num_slots = None
        elif key == "num_slots" and changed:
            # The predictor options restart from the defaults of the new capacity.
            for option, default in self.slot_defaults.items():
                setattr(self.cfg, option, default)

    def run_steps(self, start: int = 0) -> bool:
        """Run the steps from index `start`. Returns False if the user backs out of the first."""
        i = start
        while i < len(STEPS):
            key, cond = STEPS[i]
            if not cond(self.cfg):
                i += 1
                continue
            res = getattr(self, f"ask_{key}")()
            if res is BACK:
                j = i - 1
                while j >= 0 and not STEPS[j][1](self.cfg):
                    j -= 1
                if j < 0:
                    return False
                i = j
                continue
            self.set(key, res)
            i += 1
        return True

    def confirm(self) -> str:
        """Show the final summary. Returns "start", "edit" or `BACK`."""
        keys = self.active_keys()
        self.header("ready")
        for line in self.summary_lines(keys):
            console.print(line)
        console.print()
        return select([
            Option("Start SeqMoE", "start", desc="Load the model and begin."),
            Option("Reconfigure", "edit", desc="Walk through the options again, starting from your current answers."),
        ])

    def offer_last(self) -> bool:
        """Offer the saved configuration, if any, and return whether to use it."""
        last = load_last_config()
        if last is None:
            return False
        self.cfg = last
        self.header("welcome back")
        console.print(Text.assemble((f"{BULLET} ", ACCENT), ("Use the last configuration?", "bold")))
        console.print()
        for line in self.summary_lines(self.active_keys()):
            console.print(line)
        console.print()
        choice = select([
            Option("Use last configuration", "last", desc="Skip the setup and start right away."),
            Option("Configure", "new", desc="Walk through the options, starting from these answers."),
        ], allow_back=False)
        return choice == "last"

    def run(self) -> Config:
        start = None if self.offer_last() else 0   # None: go directly to the final summary
        while True:
            if start is not None and not self.run_steps(start):
                start = 0
                continue
            res = self.confirm()
            if res == "start":
                save_last_config(self.cfg)
                return self.cfg
            if res is BACK:
                # Return to the last step that applies.
                start = max(i for i, (k, c) in enumerate(STEPS) if c(self.cfg))
            else:
                start = 0


def save_last_config(cfg: Config):
    try:
        LAST_CONFIG.parent.mkdir(parents=True, exist_ok=True)
        with open(LAST_CONFIG, "w") as f:
            json.dump(asdict(cfg), f, indent=2)
    except OSError:
        pass


def load_last_config() -> Optional[Config]:
    """Load the saved configuration, or None if it is incomplete or refers to missing files."""
    try:
        with open(LAST_CONFIG) as f:
            raw = json.load(f)
        names = {f.name for f in fields(Config)}
        cfg = Config(**{k: v for k, v in raw.items() if k in names})
        if cfg.mode not in MODE_NAMES or not cfg.model:
            return None
        if not catalog.load_model_info(MODELS_DIR / cfg.model).supported:
            return None
        required = ["max_new_tokens", "max_static_cache_len", "do_sample", "e2e_cuda_graph", "offload"]
        if cfg.offload:
            required += ["num_slots", "prefetch", "preds_times"]
            if cfg.prefetch:
                required.append("preds_topk")
            if cfg.e2e_cuda_graph:
                required.append("offloadcg_compile")
            if cfg.predictor_dtype not in PREDICTOR_DTYPES:
                return None
            if not cfg.predictors or not all((PREDICTOR_DIR / p).is_file() for p in cfg.predictors):
                return None
        if cfg.mode == "dataset":
            required.append("max_test_num")
            if not cfg.dataset or not (DATASET_DIR / cfg.dataset).is_file():
                return None
        if cfg.mode == "api":
            required += ["api_host", "api_port"]
        if any(getattr(cfg, k) is None for k in required):
            return None
        gpus = {g.uuid: g for g in catalog.list_gpus()}
        if cfg.gpu_uuid not in gpus:
            return None
        cfg.gpu_index, cfg.gpu_name = gpus[cfg.gpu_uuid].index, gpus[cfg.gpu_uuid].name
        return cfg
    except (OSError, ValueError, TypeError):
        return None


def run_wizard() -> Optional[Config]:
    """Run the wizard. Returns None if the user quits."""
    try:
        return Wizard().run()
    except _Quit:
        return None
