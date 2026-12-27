"""Query the OpenAI-compatible API with the official client, with and without streaming.

Start a server first, either with `python examples/openai_server.py` or with the API mode of `seqmoe`:

    python examples/openai_client.py --prompt "Why is the sky blue?"
"""
import argparse

from openai import OpenAI


def complete(client: OpenAI, model: str, messages: list[dict]):
    """Request a complete reply."""
    response = client.chat.completions.create(model=model, messages=messages)
    message = response.choices[0].message
    # `reasoning` is an extension of the OpenAI protocol.
    print(f"Reasoning: {getattr(message, 'reasoning', None)}")
    print(f"Answer: {message.content}")
    print(f"Tokens: {response.usage.prompt_tokens} + {response.usage.completion_tokens}")


def stream(client: OpenAI, model: str, messages: list[dict]):
    """Print the reply while it is generated."""
    in_reasoning = False
    for chunk in client.chat.completions.create(model=model, messages=messages, stream=True):
        delta = chunk.choices[0].delta
        reasoning = getattr(delta, "reasoning", None)
        if reasoning:
            print(reasoning if in_reasoning else f"Reasoning: {reasoning}", end="", flush=True)
            in_reasoning = True
        if delta.content:
            print(f"\nAnswer: {delta.content}" if in_reasoning else delta.content, end="", flush=True)
            in_reasoning = False
    print()


def main():
    parser = argparse.ArgumentParser(description="Send a prompt to the OpenAI-compatible API.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--prompt", default="What is 17 * 23?")
    parser.add_argument("--stream", action="store_true", help="print the reply while it is generated")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    model = client.models.list().data[0].id
    messages = [{"role": "user", "content": args.prompt}]
    (stream if args.stream else complete)(client, model, messages)


if __name__ == "__main__":
    main()
