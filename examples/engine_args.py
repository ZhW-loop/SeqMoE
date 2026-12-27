"""Command-line options shared by the examples, and the creation of the engine from them."""
import argparse
from pathlib import Path

import seqmoe
from seqmoe.cli.catalog import MODELS_DIR, PREDICTOR_DIR, SUPPORTED_MODELS, family_models, slot_defaults

DEFAULT_MODEL = MODELS_DIR / "Qwen3-30B-A3B-Thinking-2507-FP8"


def add_engine_args(parser: argparse.ArgumentParser):
    """Add the options of the engine to `parser`."""
    group = parser.add_argument_group("engine options")
    group.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                       help="checkpoint directory, named after the model (default: %(default)s)")
    group.add_argument("--predictors", type=Path, nargs="+",
                       help="predictor checkpoints that together cover every layer "
                            "(default: checkpoints/SeqMoE.Predictor.<model>.*.pt, "
                            "or those of the same model in another precision)")
    group.add_argument("--num-slots", type=int,
                       help="capacity of the GPU expert cache, in experts (default: depends on the model)")
    group.add_argument("--max-new-tokens", type=int, default=8192,
                       help="maximum number of generated tokens per request (default: %(default)s)")
    group.add_argument("--max-static-cache-len", type=int, default=10240,
                       help="capacity of the KV cache in tokens, prompt included (default: %(default)s)")
    group.add_argument("--greedy", action="store_true", help="decode greedily instead of sampling")
    group.add_argument("--full-load", action="store_true",
                       help="keep the whole model on the GPU instead of offloading the experts")


def find_predictors(model_name: str) -> list[Path]:
    """Return the released predictors of a model, or of its other precisions, in checkpoints/."""
    for name in family_models(model_name):
        predictors = sorted(PREDICTOR_DIR.glob(f"SeqMoE.Predictor.{name}.*.pt"))
        if predictors:
            return predictors
    raise SystemExit(f"No predictor for {model_name} in {PREDICTOR_DIR}. Pass --predictors.")


def create_engine(args: argparse.Namespace) -> "seqmoe.SeqMoEInfer":
    """Load the model selected by the options of `add_engine_args`."""
    name = args.model.name
    if name not in SUPPORTED_MODELS:
        raise SystemExit(f"Unsupported model {name}. Supported models: {', '.join(SUPPORTED_MODELS)}.")
    if not args.model.is_dir():
        raise SystemExit(f"{args.model} does not exist. Download the model or pass --model.")

    num_slots = args.num_slots or SUPPORTED_MODELS[name]["default_slots"]
    defaults = slot_defaults(name, num_slots)
    predictors = [] if args.full_load else args.predictors or find_predictors(name)
    return seqmoe.SeqMoEInfer(
        model_path=str(args.model),
        predictor_file_list=[str(path) for path in predictors],
        num_slots=num_slots,
        preds_topk=defaults["preds_topk"],
        preds_times=defaults["preds_times"],
        is_interval_rollout=bool(defaults["interval_rollout"]),
        is_offloading=not args.full_load,
        is_do_sample=not args.greedy,
        max_new_tokens=args.max_new_tokens,
        max_static_cache_len=args.max_static_cache_len,
    )
