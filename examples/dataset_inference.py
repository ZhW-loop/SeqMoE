"""Run the prompts of a JSONL file and save the replies with their metrics.

    python examples/dataset_inference.py --input dataset/infer_eval_dataset.jsonl --limit 10 --output replies.jsonl

Each input line is a chat: {"dataset_name": "...", "messages": [{"role": "...", "content": "..."}]}.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

from engine_args import add_engine_args, create_engine
from seqmoe import PromptTooLongError
from seqmoe.cli.catalog import DATASET_DIR, load_dataset_rows


def main():
    parser = argparse.ArgumentParser(description="Run offline inference on a dataset.")
    parser.add_argument("--input", type=Path, default=DATASET_DIR / "infer_eval_dataset.jsonl")
    parser.add_argument("--output", type=Path, default=Path("replies.jsonl"))
    parser.add_argument("--limit", type=int, default=10, help="number of prompts to run (default: %(default)s)")
    add_engine_args(parser)
    args = parser.parse_args()

    rows = load_dataset_rows(args.input, args.limit)
    engine = create_engine(args)
    metrics = []
    with open(args.output, "w", encoding="utf-8") as output:
        for i, row in enumerate(rows, 1):
            name = row.get("dataset_name", "")
            try:
                _, reply, _, _, stats, finish_reason = engine.chat_completion(row["messages"], return_profiling=True)
            except PromptTooLongError as error:
                print(f"[{i}/{len(rows)}] {name}: skipped, {error}")
                continue
            metrics.append(stats)
            output.write(json.dumps({
                "dataset_name": name, "reply": reply, "finish_reason": finish_reason,
                "num_input": stats["num_input"], "num_response": stats["num_response"],
                "decode_tps": stats["decode_tps"], "decode_hit_rate": stats["decode_hit_rate"],
            }, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(rows)}] {name}: {stats['num_response']} tokens at {stats['decode_tps']:.2f} tokens/s")
    engine.close()

    if metrics:
        print(f"\nAverage decoding throughput: {mean(m['decode_tps'] for m in metrics):.2f} tokens/s")
        if not args.full_load:
            print(f"Average expert hit rate:     {mean(m['decode_hit_rate'] for m in metrics):.2%}")
    print(f"Replies saved to {args.output}")


if __name__ == "__main__":
    main()
