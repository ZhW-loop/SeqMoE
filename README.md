<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/seqmoe-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/seqmoe-logo-light.svg">
    <img alt="SeqMoE" src="assets/seqmoe-logo-light.svg" width="515">
  </picture>
</p>

<h3 align="center">Predictive and Graph-Compatible MoE Offloading Inference</h3>

<p align="center">
  <a href="https://arxiv.org/pdf/2609.12978"><b>Paper</b></a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/BaiwanWang/SeqMoE-Predictor"><b>Predictors</b></a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/datasets/BaiwanWang/SeqMoE-Eval"><b>Dataset &amp; Logs</b></a> &nbsp;|&nbsp;
  <a href="examples/README.md"><b>Examples</b></a>
</p>

## About

**Big Mixture-of-Experts (MoE) Models. Small GPU Memory. Near Full-Load Speed.** SeqMoE keeps
only a fraction of the experts in GPU memory, yet approaches the decoding speed of vLLM with
the whole model loaded ([results](#performance)).

At its core is a new expert caching system for memory-constrained inference. Predictive
memory management raises the expert hit rate, and a graph-compatible runtime removes the
execution bottlenecks of offloading:

- **Prediction**: Mamba-based models forecast expert activations multiple steps and layers
  ahead.
- **Prefetching**: Job sequencing with deadlines loads the most valuable experts in time.
- **Eviction**: A probabilistic Belady policy evicts the experts least likely to be needed
  soon.
- **Runtime**: Compute-transparent, synchronization-free offloading for end-to-end CUDA graphs.

## Installation

Requires Linux, an NVIDIA GPU, CUDA Toolkit 12.8+, Conda, and host memory for the model.

```bash
git clone https://github.com/ZhW-loop/SeqMoE SeqMoE
cd SeqMoE
bash install.sh         # creates the `seqmoe` env with PyTorch, Transformers, vLLM and SeqMoE
conda activate seqmoe
```

## Getting Started

Run all commands below from the repository root, in the `seqmoe` environment.

### Download a Model

```bash
mkdir -p llm_models
hf download Qwen/Qwen3-30B-A3B-Thinking-2507-FP8 --local-dir llm_models/Qwen3-30B-A3B-Thinking-2507-FP8
# or link an existing copy: ln -s /path/to/Qwen3-30B-A3B-Thinking-2507-FP8 llm_models/
```

<details>
<summary><b>Supported Models</b></summary>
<br>

SeqMoE identifies a model by its directory name, so keep the names below.

| Model | Precision | Directory |
|---|---|---|
| [Qwen3-30B-A3B-Thinking-2507-FP8](https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507-FP8) | FP8 | `llm_models/Qwen3-30B-A3B-Thinking-2507-FP8` |
| [Qwen3-30B-A3B-Thinking-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507) | BF16 | `llm_models/Qwen3-30B-A3B-Thinking-2507` |
| [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) | MXFP4 | `llm_models/GPT-OSS-120B` |

For GPT-OSS-120B, skip the duplicate weights in other formats:

```bash
hf download openai/gpt-oss-120b --exclude "original/*" --exclude "metal/*" --local-dir llm_models/GPT-OSS-120B
```

</details>

### Download the Predictors

```bash
mkdir -p checkpoints
# all models' predictors
hf download BaiwanWang/SeqMoE-Predictor --include "*.pt" --local-dir checkpoints
```

### Launch

```bash
conda activate seqmoe
seqmoe            # or: python -m seqmoe
```

An interactive CLI walks you through the setup, with a sensible default for every option.
It has three modes:

- **Chat**: a multi-turn conversation in the terminal.
- **API**: an OpenAI-compatible server for agentic tasks, with streaming and tool calling.
- **Dataset**: a benchmark over a prompt dataset, for reproducing the paper's artifacts.

### Reproduce the Artifacts

```bash
# Download the evaluation prompts to dataset/
hf download BaiwanWang/SeqMoE-Eval --repo-type dataset --include "dataset/*" --local-dir .

# SeqMoE; or run `seqmoe`, select the Dataset mode and keep the other defaults
python benchmarks/e2e/offload.py

# Full-load baseline on vLLM
python benchmarks/e2e/fullload.py
```

#### Performance

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/performance-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/performance-light.svg">
    <img alt="Decoding throughput of SeqMoE and vLLM; the table below lists the numbers" src="assets/performance-light.svg" width="840">
  </picture>
</p>

<div align="center">

| Model | Loaded | `NUM_SLOTS` | Cache (GiB) | Tokens/s | vs. vLLM | Hit rate |
|:--|--:|--:|--:|--:|--:|--:|
| **Qwen3-30B-FP8** | 25% | 1536 | 6.8 | 65 | 54% | 90% |
| | 35% | 2150 | 9.4 | 90 | 75% | 95% |
| | **45%** | 2765 | 12.2 | **110** | **92%** | 98% |
| | vLLM | – | – | 120 | 100% | – |
| **GPT-OSS-120B** | 25% | 1152 | 13.3 | 100 | 57% | 90% |
| | 35% | 1613 | 18.7 | 120 | 69% | 95% |
| | **45%** | 2074 | 24.0 | **140** | **80%** | 97.5% |
| | vLLM | – | – | 175 | 100% | – |

</div>

Throughput (decoding) and hit rates are approximate. The logs of our own runs are in
[`SeqMoE-Eval/log`](https://huggingface.co/datasets/BaiwanWang/SeqMoE-Eval/tree/main/log).

### Python API

```python
from glob import glob
from seqmoe import SeqMoEInfer

engine = SeqMoEInfer(
    model_path="llm_models/Qwen3-30B-A3B-Thinking-2507-FP8",
    predictor_file_list=glob("checkpoints/SeqMoE.Predictor.Qwen3-30B-A3B-Thinking-2507.*.pt"),
    num_slots=2765,             # experts cached on the GPU, out of 6144
    preds_topk=10,              # experts prefetched per layer at each step
    preds_times=6,              # steps forecast for cache eviction
    max_new_tokens=2048,
    max_static_cache_len=4096,  # prompt and reply must fit
)

messages = [{"role": "user", "content": "What is 17 * 23?"}]
_, reply, _, _, stats = engine.single_decode(messages, return_profiling=True)
print(reply)
print(f"{stats['decode_tps']:.2f} tokens/s, expert hit rate {stats['decode_hit_rate']:.2%}")

engine.close()
```

See [examples/](examples/README.md) for streaming, multi-turn chat, the API server and tool
calling.

## Outputs and Logs

Each CLI run logs its configuration, per-request metrics and averages to
`log/inference/inference_<time>.log`.

## License

SeqMoE is licensed under the [Apache License 2.0](LICENSE).

## Citation

If you find SeqMoE useful, please cite our paper and this project:

```bibtex
@article{wang2026seqmoe,
  title   = {SeqMoE: Toward Full-Load Performance via Predictive and Graph-Compatible MoE Offloading},
  author  = {Wang, Zihan and Wang, Yuqi and Gong, Lei and Tang, Cheng and Lou, Wenqi and Wang, Teng and Wang, Chao and Zhou, Xuehai},
  journal = {arXiv preprint arXiv:2609.12978},
  year    = {2026}
}

@software{seqmoe2026github,
  title   = {SeqMoE: Predictive and Graph-Compatible MoE Offloading Inference},
  author  = {Wang, Zihan and Wang, Yuqi and Gong, Lei and Tang, Cheng and Lou, Wenqi and Wang, Teng and Wang, Chao and Zhou, Xuehai},
  url     = {https://github.com/ZhW-loop/SeqMoE},
  year    = {2026}
}
```
