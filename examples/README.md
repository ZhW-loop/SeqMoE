# Examples

Install SeqMoE and place a model and its predictors as described in the [main README](../README.md). Then run
the examples in the `seqmoe` environment:

```bash
conda activate seqmoe
python examples/quickstart.py
```

## Offline inference

| Example | Shows |
|---|---|
| [quickstart.py](quickstart.py) | Creating an engine, generating a reply and reading the metrics |
| [streaming.py](streaming.py) | Printing a reply while it is generated |
| [multi_turn_chat.py](multi_turn_chat.py) | Conversations over several turns |
| [dataset_inference.py](dataset_inference.py) | Running a JSONL file of prompts and saving the replies |

## Online serving

| Example | Shows |
|---|---|
| [openai_server.py](openai_server.py) | Serving the OpenAI-compatible API without the interactive console |
| [openai_client.py](openai_client.py) | Requests with the official client, with and without streaming |
| [openai_tool_calling.py](openai_tool_calling.py) | A tool-calling loop |

Start the server in one terminal and a client in another:

```bash
python examples/openai_server.py --port 8000
python examples/openai_client.py --stream
```

## Options

All examples except `quickstart.py` and the two clients take the engine options of
[engine_args.py](engine_args.py). The most useful ones are:

| Option | Description |
|---|---|
| `--model` | Checkpoint directory. Its name must be the name of a supported model |
| `--predictors` | Predictor checkpoints, if they are not in `checkpoints/` under their released names |
| `--num-slots` | Capacity of the GPU expert cache. Lower it if the GPU runs out of memory |
| `--full-load` | Keep the whole model on the GPU, for comparison |

Run an example with `--help` for the full list. To choose a GPU, set `CUDA_VISIBLE_DEVICES`. Loading takes a few
minutes, because the decode step is compiled and captured into CUDA graphs.
