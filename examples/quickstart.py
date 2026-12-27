"""Generate one reply with expert offloading and print the performance metrics.

    python examples/quickstart.py
"""
from pathlib import Path

from seqmoe import SeqMoEInfer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen3-30B-A3B-Thinking-2507-FP8"
PREDICTOR = "SeqMoE.Predictor.Qwen3-30B-A3B-Thinking-2507"     # shared by the BF16 and FP8 models


def main():
    engine = SeqMoEInfer(
        model_path=str(ROOT / "llm_models" / MODEL),
        # The predictors forecast which experts will be needed. Together they cover all layers.
        predictor_file_list=[str(p) for p in (ROOT / "checkpoints").glob(f"{PREDICTOR}.*.pt")],
        num_slots=2880,             # experts kept on the GPU, out of 48 layers * 128 experts = 6144
        preds_topk=10,              # experts prefetched per layer at each step
        preds_times=6,              # steps forecast for the cache eviction
        max_new_tokens=2048,
        max_static_cache_len=4096,  # prompt and reply must fit
    )

    messages = [{"role": "user", "content": "What is 17 * 23?"}]
    _, reply, _, _, stats = engine.single_decode(messages, return_profiling=True)

    print(reply)
    print(f"\nPrefill:         {stats['num_input']} tokens in {stats['prefill_time']:.2f} s")
    print(f"Decoding:        {stats['num_response']} tokens at {stats['decode_tps']:.2f} tokens/s")
    print(f"Expert hit rate: {stats['decode_hit_rate']:.2%}")

    engine.close()


if __name__ == "__main__":
    main()
