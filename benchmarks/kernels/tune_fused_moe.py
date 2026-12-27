#!/usr/bin/env python3
"""Tune vLLM's fused MoE kernel for the expert cache sizes of SeqMoE.

SeqMoE passes the number of slots in the device expert cache to vLLM's fused MoE as the number of
experts E. For example, 48 layers with 20 cached experts each give E=960.

For every requested E, the script writes a temporary copy of the model's `config.json` with a
modified number of experts and runs `benchmark_moe.py` on it. Each run is a separate process, which
limits the GPU memory and allows an interrupted sweep to be resumed. Model weights are not loaded.

With `--config-key shape`, the script writes a single file keyed on the kernel shape
(`N=...,K=...,topk=...`) instead. It is used for every number of slots without an `E=...` file (see
`try_get_optimal_moe_config_e_or_shape`). Example for a block-FP8 checkpoint:

    python benchmarks/kernels/tune_fused_moe.py --model-config <FP8 checkpoint>/config.json \\
        --dtype fp8_w8a8 --config-key shape
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
# Tuned configs shipped with the package.
DEFAULT_SAVE_DIR = SCRIPT_DIR.parents[1] / "src" / "seqmoe" / "inference" / "kernel" / "configs"
DEFAULT_MODEL_CONFIG = Path(
    "./llm_models/Qwen3-30B-A3B-Thinking-2507/config.json"
)
DEFAULT_BATCH_SIZES = (1, 2, 4, 8, 16, 24, 32)

# Values of E tuned by default: 48 layers with 20 to 80 slots per layer in steps of 5, plus 128,
# 1024, 1536, 2048, 2560 and 3072.
DEFAULT_EXPERT_COUNTS = (
    128, 960, 1024, 1200, 1440, 1536, 1680, 1920, 2048,
    2160, 2400, 2560, 2640, 2880, 3072, 3120, 3360, 3600, 3840,
)


def positive_int(value: str) -> int:
    """Parse a positive integer for argparse."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Tune vLLM fused-MoE JSON configs for a range of SeqMoE "
            "device-cache expert counts."
        )
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=DEFAULT_MODEL_CONFIG,
        help=(
            "Source Hugging Face config.json used for N, hidden size, "
            "top-k and dtype."
        ),
    )
    parser.add_argument(
        "--benchmark-script",
        type=Path,
        help=(
            "Path to benchmarks/kernels/benchmark_moe.py from the source tag "
            "matching the installed vLLM version. If omitted, common locations "
            "and VLLM_BENCHMARK_MOE_SCRIPT are checked."
        ),
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=DEFAULT_SAVE_DIR,
        help="Directory for tuned JSON files (default: src/seqmoe/inference/kernel/configs).",
    )
    parser.add_argument(
        "--layers",
        type=positive_int,
        default=48,
        help="Number multiplied by each per-layer cache size (default: 48).",
    )
    parser.add_argument(
        "--min-experts-per-layer",
        type=positive_int,
        default=20,
        help="First per-layer cache size in the inclusive sweep (default: 20).",
    )
    parser.add_argument(
        "--max-experts-per-layer",
        type=positive_int,
        default=80,
        help="Last per-layer cache size in the inclusive sweep (default: 80).",
    )
    parser.add_argument(
        "--step-experts-per-layer",
        type=positive_int,
        default=5,
        help="Per-layer cache-size increment (default: 5).",
    )
    parser.add_argument(
        "--expert-counts",
        type=positive_int,
        nargs="+",
        default=list(DEFAULT_EXPERT_COUNTS),
        help=(
            "Explicit fused-MoE E values (== num_slots) to tune. Defaults to the "
            "SeqMoE set (128, 960..3840, plus 1024/1536/2048/2560/3072). Because "
            "this is always set, the --*-experts-per-layer range flags are ignored "
            "unless you build a range list and pass it here yourself."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        nargs="+",
        default=list(DEFAULT_BATCH_SIZES),
        help="M/token sizes to tune.",
    )
    parser.add_argument(
        "--tp-size",
        type=positive_int,
        default=1,
        help="Tensor-parallel size used by the target inference setup (default: 1).",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "fp8_w8a8", "int8_w8a16", "int4_w4a16"),
        default="auto",
        help="Must match the target fused-MoE inference dtype (default: auto).",
    )
    parser.add_argument(
        "--config-key",
        choices=("E", "shape"),
        default="E",
        help=(
            "E: one file per expert count (E=...,N=...). shape: a single file keyed on "
            "N,K,topk that serves every slot count; --expert-counts is then ignored."
        ),
    )
    parser.add_argument(
        "--shape-num-experts",
        type=positive_int,
        default=2880,
        help="E the benchmark allocates when tuning --config-key shape (default: 2880).",
    )
    parser.add_argument(
        "--cuda-visible-devices",
        help=(
            "Value passed to CUDA_VISIBLE_DEVICES for each tuner subprocess. "
            "Use one GPU to avoid concurrent full-size expert allocations."
        ),
    )
    parser.add_argument(
        "--cache-clear-interval",
        type=int,
        default=50,
        help=(
            "Set VLLM_MOE_TUNE_CACHE_CLEAR_INTERVAL. Use 0 to disable "
            "(default: 50)."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Retune E values that already have a matching JSON in save-dir.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue with the next E if one vLLM tuner subprocess fails.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the sweep and commands without starting Ray or using the GPU.",
    )
    return parser.parse_args()


def installed_vllm_version() -> str:
    try:
        return importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError("vLLM is not installed in this Python environment") from exc


def find_benchmark_script(explicit_path: Path | None) -> Path:
    """Locate `benchmark_moe.py`, trying the explicit path first."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(explicit_path)

    env_path = os.environ.get("VLLM_BENCHMARK_MOE_SCRIPT")
    if env_path:
        candidates.append(Path(env_path))

    candidates.extend(
        [
            # The copy next to this script.
            SCRIPT_DIR / "benchmark_moe.py",
            Path.cwd() / "benchmarks/kernels/benchmark_moe.py",
        ]
    )

    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved.is_file():
            return resolved

    checked = "\n  ".join(str(path.expanduser()) for path in candidates)
    raise FileNotFoundError(
        "Could not find vLLM benchmark_moe.py. Checked:\n"
        f"  {checked}\n"
        "Clone the matching vLLM tag or pass --benchmark-script explicitly."
    )


def load_model_config(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"model config does not exist: {resolved}")
    with resolved.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"expected a JSON object in {resolved}")
    return config


def expert_field(config: dict[str, Any]) -> str:
    """Return the config field that holds the number of experts, which depends on the model."""
    for field in ("num_experts", "n_routed_experts", "num_local_experts"):
        if field in config:
            return field
    raise ValueError(
        "could not find an expert-count field; expected one of "
        "num_experts, n_routed_experts, or num_local_experts"
    )


def moe_intermediate_size(config: dict[str, Any]) -> int:
    for field in ("moe_intermediate_size", "intermediate_size"):
        value = config.get(field)
        if isinstance(value, int) and value > 0:
            return value
    raise ValueError(
        "could not determine MoE intermediate size from moe_intermediate_size "
        "or intermediate_size"
    )


def hidden_size(config: dict[str, Any]) -> int:
    value = config.get("hidden_size")
    if not isinstance(value, int) or value <= 0:
        raise ValueError("config hidden_size must be a positive integer")
    return value


def build_expert_counts(args: argparse.Namespace) -> list[int]:
    """Return the values of E to tune, from the explicit list or the per-layer range."""
    if args.expert_counts:
        return sorted(set(args.expert_counts))

    start = args.min_experts_per_layer
    stop = args.max_experts_per_layer
    step = args.step_experts_per_layer
    if start > stop:
        raise ValueError("--min-experts-per-layer must not exceed the maximum")
    if (stop - start) % step != 0:
        raise ValueError(
            "the inclusive per-layer range does not land on the maximum; "
            "adjust --step-experts-per-layer"
        )
    return [per_layer * args.layers for per_layer in range(start, stop + 1, step)]


def config_selector(dtype: str, config: dict[str, Any]) -> str:
    """Return the part of the config file name that follows the device name.

    It contains `,dtype=...` for a quantized dtype and `,block_shape=[n,k]` for block-FP8.
    """
    if dtype == "auto":
        return ".json"
    selector = f",dtype={dtype}"
    block = (config.get("quantization_config") or {}).get("weight_block_size")
    if dtype == "fp8_w8a8" and block and all(block):
        selector += f",block_shape=[{block[0]},{block[1]}]"
    return selector + ".json"


def existing_config(save_dir: Path, prefix: str, selector: str) -> Path | None:
    """Find a tuned file `<prefix>,device_name=<any device><selector>`, or return None."""
    for path in sorted(save_dir.glob(f"{prefix},device_name=*.json")):
        rest = path.name.split(",device_name=", 1)[1]
        tail = rest[rest.index(","):] if "," in rest else ".json"
        if tail == selector:
            return path
    return None


def tuner_command(
    benchmark_script: Path,
    synthetic_model_dir: Path,
    args: argparse.Namespace,
) -> list[str]:
    return [
        sys.executable,
        str(benchmark_script),
        "--model",
        str(synthetic_model_dir),
        "--tp-size",
        str(args.tp_size),
        "--dtype",
        args.dtype,
        "--batch-size",
        *(str(size) for size in args.batch_size),
        "--tune",
        "--save-dir",
        str(args.save_dir),
        "--config-key",
        args.config_key,
    ]


def write_synthetic_config(
    directory: Path,
    source_config: dict[str, Any],
    expert_count_field: str,
    expert_count: int,
) -> None:
    """Write a copy of the model config with a different number of experts."""
    synthetic_config = dict(source_config)
    synthetic_config[expert_count_field] = expert_count
    output = directory / "config.json"
    with output.open("w", encoding="utf-8") as config_file:
        json.dump(synthetic_config, config_file, indent=2, ensure_ascii=False)
        config_file.write("\n")


def main() -> int:
    args = parse_args()
    vllm_version = installed_vllm_version()
    benchmark_script = find_benchmark_script(args.benchmark_script)
    config = load_model_config(args.model_config)
    count_field = expert_field(config)
    intermediate_size = moe_intermediate_size(config)
    model_hidden_size = hidden_size(config)

    if intermediate_size % args.tp_size != 0:
        raise ValueError(
            f"MoE intermediate size {intermediate_size} is not divisible by "
            f"tp-size {args.tp_size}"
        )
    n = intermediate_size // args.tp_size
    if args.config_key == "shape":
        expert_counts = [args.shape_num_experts]
        topk = config.get("num_experts_per_tok")
        if not isinstance(topk, int) or topk <= 0:
            raise ValueError("--config-key shape needs num_experts_per_tok in the config")
        key_prefix = lambda expert_count: f"N={n},K={model_hidden_size},topk={topk}"
    else:
        expert_counts = build_expert_counts(args)
        key_prefix = lambda expert_count: f"E={expert_count},N={n}"
    selector = config_selector(args.dtype, config)

    args.save_dir = args.save_dir.expanduser().resolve()
    args.save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Installed vLLM:       {vllm_version}")
    print(f"Benchmark script:     {benchmark_script}")
    print(f"Source model config:  {args.model_config.expanduser().resolve()}")
    print(f"Output directory:     {args.save_dir}")
    print(f"MoE shape:            N={n}, hidden_size={model_hidden_size}")
    print(f"Batch sizes (M):      {args.batch_size}")
    print(f"Expert counts (E):    {expert_counts}")
    print(f"Config key:           {args.config_key} ({key_prefix(expert_counts[0])},device_name=...{selector})")
    if args.cuda_visible_devices is None:
        print(
            "CUDA devices:         inherited "
            f"({os.environ.get('CUDA_VISIBLE_DEVICES', 'all visible GPUs')})"
        )
    else:
        print(f"CUDA devices:         {args.cuda_visible_devices}")

    # The BF16 benchmark weights are w1 [E, 2N, H] and w2 [E, H, N].
    largest_e = max(expert_counts)
    estimated_gib = largest_e * 3 * n * model_hidden_size * 2 / 1024**3
    print(f"Largest-E BF16 weight estimate: {estimated_gib:.2f} GiB")

    environment = os.environ.copy()
    environment["VLLM_MOE_TUNE_CACHE_CLEAR_INTERVAL"] = str(
        args.cache_clear_interval
    )
    if args.cuda_visible_devices is not None:
        environment["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    # Reduce memory fragmentation during the sweep. An externally set value takes precedence.
    environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    print(f"Alloc conf:           {environment['PYTORCH_CUDA_ALLOC_CONF']}")

    failures: list[int] = []
    completed = 0
    skipped = 0

    for index, expert_count in enumerate(expert_counts, start=1):
        present = existing_config(args.save_dir, key_prefix(expert_count), selector)
        if present is not None and not args.overwrite:
            print(
                f"\n[{index}/{len(expert_counts)}] Skip E={expert_count}: "
                f"{present.name} already exists"
            )
            skipped += 1
            continue

        with tempfile.TemporaryDirectory(
            prefix=f"seqmoe-moe-E{expert_count}-"
        ) as temporary_dir:
            synthetic_model_dir = Path(temporary_dir)
            write_synthetic_config(
                synthetic_model_dir, config, count_field, expert_count
            )
            command = tuner_command(
                benchmark_script, synthetic_model_dir, args
            )
            print(
                f"\n[{index}/{len(expert_counts)}] Tune E={expert_count}, N={n}"
            )
            print(f"$ {shlex.join(command)}", flush=True)

            if args.dry_run:
                continue

            result = subprocess.run(command, env=environment, check=False)
            if result.returncode == 0:
                completed += 1
                continue

            failures.append(expert_count)
            print(
                f"Tuning E={expert_count} failed with exit code "
                f"{result.returncode}",
                file=sys.stderr,
            )
            if not args.continue_on_error:
                break

    print(
        "\nSummary: "
        f"completed={completed}, skipped={skipped}, failed={len(failures)}"
    )
    if failures:
        print(f"Failed E values: {failures}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
