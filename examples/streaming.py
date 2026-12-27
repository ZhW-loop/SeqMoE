"""Print a reply token by token while it is generated.

    python examples/streaming.py --prompt "Why is the sky blue?"
"""
import argparse

from transformers import TextStreamer

from engine_args import add_engine_args, create_engine


def main():
    parser = argparse.ArgumentParser(description="Stream a reply to the terminal.")
    parser.add_argument("--prompt", default="Explain mixture-of-experts models in three sentences.")
    add_engine_args(parser)
    args = parser.parse_args()

    engine = create_engine(args)
    # Any transformers streamer works. It runs on its own thread and does not slow down decoding.
    streamer = TextStreamer(engine.tokenizer, skip_prompt=True, skip_special_tokens=True)
    engine.single_decode([{"role": "user", "content": args.prompt}], streamer=streamer)
    engine.close()


if __name__ == "__main__":
    main()
