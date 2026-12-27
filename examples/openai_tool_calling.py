"""Let the model call a Python function through the OpenAI-compatible API.

Start a server first, see openai_client.py. Then run:

    python examples/openai_tool_calling.py
"""
import argparse
import json

from openai import OpenAI

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "Name of the city"}},
            "required": ["city"],
        },
    },
}]


def get_weather(city: str) -> dict:
    """Return made-up weather. A real tool would call a weather service."""
    return {"city": city, "temperature_celsius": 21, "condition": "sunny"}


FUNCTIONS = {"get_weather": get_weather}


def main():
    parser = argparse.ArgumentParser(description="Run a tool-calling loop on the OpenAI-compatible API.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--prompt", default="What is the weather in Paris right now?")
    parser.add_argument("--max-turns", type=int, default=5, help="maximum number of requests (default: %(default)s)")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    model = client.models.list().data[0].id
    messages = [{"role": "user", "content": args.prompt}]

    for _ in range(args.max_turns):
        response = client.chat.completions.create(model=model, messages=messages, tools=TOOLS)
        message = response.choices[0].message
        if not message.tool_calls:
            print(f"Answer: {message.content}")
            return
        # Send the calls back together with their results, so that the model can continue.
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            arguments = json.loads(call.function.arguments)
            result = FUNCTIONS[call.function.name](**arguments)
            print(f"Tool call: {call.function.name}({arguments}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
    print(f"No answer after {args.max_turns} requests.")


if __name__ == "__main__":
    main()
