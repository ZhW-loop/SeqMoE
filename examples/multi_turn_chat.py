"""Hold a conversation over several turns.

    python examples/multi_turn_chat.py

The engine keeps the history, without the reasoning, and the cached experts between the turns.
"""
import argparse

from engine_args import add_engine_args, create_engine

CONVERSATIONS = [
    ["My name is Ada and I like prime numbers. Reply briefly.", "What is my name, and which number might I like?"],
    ["What is my name? Reply briefly."],
]


def main():
    parser = argparse.ArgumentParser(description="Run two scripted conversations.")
    add_engine_args(parser)
    engine = create_engine(parser.parse_args())

    for prompts in CONVERSATIONS:
        print("=== New conversation ===")
        engine.new_chat()
        for prompt in prompts:
            *_, truncated = engine.chat([{"role": "user", "content": prompt}])
            print(f"User:      {prompt}")
            if truncated:
                # The turn is not added to the history, so the conversation can continue without it.
                print("Assistant: (the reply was cut off by --max-new-tokens)")
            else:
                print(f"Assistant: {engine.history_messages[-1]['content']}")

    engine.close()


if __name__ == "__main__":
    main()
