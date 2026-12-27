# Tests

Install pytest in the `seqmoe` environment and run the tests from the repository root:

```bash
conda activate seqmoe
pip install pytest
pytest
```

Tests that need a GPU are skipped if there is none. No download is needed: the end-to-end tests create tiny
checkpoints with random weights in BF16, FP8 and MXFP4, and run them through the real engine.

| Command | Runs |
|---|---|
| `pytest` | Everything except the tests of the released models |
| `pytest -m "not gpu"` | Only the tests that run without a GPU |
| `pytest tests/inference/kernel` | The tests of one directory |
| `pytest --run-slow tests/test_released_models.py` | The released models in `llm_models/`, with the predictors in `checkpoints/` |

The first run takes longer, because the CUDA and C++ extensions are compiled.

## Layout

The directories mirror `src/seqmoe`.

| Path | Content |
|---|---|
| `cli/` | The interactive console: discovery of models, setup wizard, rendering, run log |
| `inference/kernel/` | Custom kernels, compared with plain PyTorch references |
| `inference/memory/` | Expert cache, demand loading, prefetching and predictors |
| `inference/test_engine_offloading.py` | The engine end to end, compared with the fully loaded model |
| `inference/test_openai_api.py` | The OpenAI-compatible server over HTTP, with a scripted engine |
| `predictor/`, `utils/` | The predictor model and the shared utilities |
| `examples/` | The scripts in `examples/` |
| `helpers/` | Tiny checkpoints, predictors and the tokenizer used by the tests |

## Adding tests

- Mark tests that need a CUDA device with `gpu`, and tests that load a released model with `slow`.
- Compare the output of kernels with a reference within a tolerance. BF16 rounding depends on the GPU and on the
  kernel, so do not compare generated tokens for equality.
