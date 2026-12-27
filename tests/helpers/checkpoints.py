"""Tiny randomly initialized checkpoints in the formats supported by the runtime.

The checkpoints have the tensor names, dtypes and quantization of the released models, so
`SeqMoEInfer` loads them through the same code paths. Their directory names are the keys under which
`register_tiny_models` adds them to `MODEL_CONFIG`.
"""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import GptOssConfig, GptOssForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from seqmoe.predictor.forecasting.model import MambaModel
from seqmoe.utils.model_config import MODEL_CONFIG

from .tokenizer import VOCAB_SIZE, build_tokenizer

NUM_LAYERS = 4
NUM_EXPERTS = 16
TOP_K = 2
HIDDEN_SIZE = 512
MOE_INTERMEDIATE_SIZE = 256
SLIDING_WINDOW = 16
FP8_BLOCK = 128

# Tiny model -> the released model whose runtime settings it uses.
TINY_MODELS = {
    "Qwen3-Tiny": "Qwen3-30B-A3B-Thinking-2507",
    "Qwen3-Tiny-FP8": "Qwen3-30B-A3B-Thinking-2507-FP8",
    "GPT-OSS-Tiny": "GPT-OSS-120B",
}


def register_tiny_models(monkeypatch):
    """Add the tiny models to `MODEL_CONFIG`."""
    for name, base in TINY_MODELS.items():
        config = {
            **MODEL_CONFIG[base],
            "layer_num": NUM_LAYERS, "num_experts": NUM_EXPERTS, "num_select_experts": TOP_K,
        }
        # The tiny tokenizer has a chat template and no Harmony vocabulary.
        config.pop("chat_format", None)
        monkeypatch.setitem(MODEL_CONFIG, name, config)


def _generation_kwargs(tokenizer) -> dict:
    return {"eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
            "bos_token_id": None}


def _common_config(tokenizer) -> dict:
    return dict(
        vocab_size=VOCAB_SIZE, hidden_size=HIDDEN_SIZE, num_hidden_layers=NUM_LAYERS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=128, num_experts_per_tok=TOP_K,
        max_position_embeddings=4096, tie_word_embeddings=False, **_generation_kwargs(tokenizer),
    )


@torch.no_grad()
def _sharpen(model):
    """Enlarge the weights that determine the selections of the model.

    Larger router and output weights spread the logits, so that rounding rarely changes a selection. Larger
    queries make the attention selective, so that the output depends on every position of the KV cache.
    """
    for name, param in model.named_parameters():
        if name.endswith(("mlp.gate.weight", "mlp.router.weight", "lm_head.weight")):
            param.normal_(std=0.2)
        elif name.endswith("q_norm.weight"):        # Qwen3
            param.fill_(2.0)
        elif name.endswith("q_proj.weight") and isinstance(model, GptOssForCausalLM):
            param.normal_(std=0.1)


def _save(model, tokenizer, path: Path):
    model.generation_config.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
    model.to(torch.bfloat16).save_pretrained(path)
    tokenizer.save_pretrained(path)


def _rewrite(path: Path, tensors: dict, quantization_config: dict):
    """Replace the tensors of a saved checkpoint and mark it as quantized."""
    save_file(tensors, path / "model.safetensors", metadata={"format": "pt"})
    config = json.loads((path / "config.json").read_text())
    config["quantization_config"] = quantization_config
    (path / "config.json").write_text(json.dumps(config))


def quantize_block_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight to e4m3 with one scale per 128x128 block.

    Returns:
        The quantized weight and the BF16 scales, with weight ~= quantized * scale.
    """
    N, K = weight.shape
    blocks = weight.float().view(N // FP8_BLOCK, FP8_BLOCK, K // FP8_BLOCK, FP8_BLOCK)
    scale = (blocks.abs().amax(dim=(1, 3)) / 448.0).to(torch.bfloat16)
    quantized = (blocks / scale.float()[:, None, :, None]).view(N, K)
    return quantized.clamp(-448, 448).to(torch.float8_e4m3fn), scale


def dequantize_block_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Invert `quantize_block_fp8`, up to rounding. Returns fp32."""
    full = scale.float().repeat_interleave(FP8_BLOCK, 0).repeat_interleave(FP8_BLOCK, 1)
    return weight.float() * full


def random_mxfp4(num_experts: int, N: int, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return random MXFP4 (blocks, scales) in the checkpoint layout, with values up to 0.05."""
    blocks = torch.randint(0, 256, (num_experts, N, K // 32, 16), dtype=torch.uint8)
    scales = torch.randint(117, 121, (num_experts, N, K // 32), dtype=torch.uint8)
    return blocks, scales


def dequantize_mxfp4(blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Decode checkpoint-layout MXFP4 to an fp32 weight of shape [num_experts, N, K]."""
    table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                          -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    codes = torch.stack([blocks & 0xF, blocks >> 4], dim=-1).flatten(-2)    # low nibble first
    return (table[codes.long()] * torch.exp2(scales.float() - 127)[..., None]).flatten(-2)


def _build_qwen3(path: Path, tokenizer):
    config = Qwen3MoeConfig(
        num_experts=NUM_EXPERTS, moe_intermediate_size=MOE_INTERMEDIATE_SIZE, intermediate_size=512,
        norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[], **_common_config(tokenizer),
    )
    model = Qwen3MoeForCausalLM(config)
    _sharpen(model)
    _save(model, tokenizer, path)


def _build_qwen3_fp8(path: Path, tokenizer):
    _build_qwen3(path, tokenizer)
    tensors = {}
    for name, tensor in load_file(path / "model.safetensors").items():
        if name.endswith("_proj.weight"):
            weight, scale = quantize_block_fp8(tensor)
            tensors[name], tensors[f"{name}_scale_inv"] = weight.contiguous(), scale.contiguous()
        else:
            tensors[name] = tensor
    _rewrite(path, tensors, {
        "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
        "modules_to_not_convert": ["lm_head"] + [
            f"model.layers.{i}.mlp.gate" for i in range(NUM_LAYERS)],
    })


def _build_gpt_oss(path: Path, tokenizer):
    config = GptOssConfig(
        num_local_experts=NUM_EXPERTS, intermediate_size=MOE_INTERMEDIATE_SIZE, attention_bias=True,
        sliding_window=SLIDING_WINDOW,
        layer_types=["sliding_attention", "full_attention"] * (NUM_LAYERS // 2),
        **_common_config(tokenizer),
    )
    model = GptOssForCausalLM(config)
    _sharpen(model)
    _save(model, tokenizer, path)

    tensors = {name: tensor for name, tensor in load_file(path / "model.safetensors").items()
               if ".experts." not in name}
    H, I = HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE
    for layer in range(NUM_LAYERS):
        for proj, N, K in (("gate_up_proj", 2 * I, H), ("down_proj", H, I)):
            prefix = f"model.layers.{layer}.mlp.experts.{proj}"
            tensors[f"{prefix}_blocks"], tensors[f"{prefix}_scales"] = random_mxfp4(NUM_EXPERTS, N, K)
            tensors[f"{prefix}_bias"] = (0.02 * torch.randn(NUM_EXPERTS, N)).to(torch.bfloat16)
    _rewrite(path, tensors, {
        "quant_method": "mxfp4",
        "modules_to_not_convert": ["model.layers.*.self_attn", "model.layers.*.mlp.router",
                                   "model.embed_tokens", "lm_head"],
    })


def build_checkpoint(root: Path, name: str) -> Path:
    """Write the tiny checkpoint `name` under `root` and return its directory."""
    build = {"Qwen3-Tiny": _build_qwen3, "Qwen3-Tiny-FP8": _build_qwen3_fp8,
             "GPT-OSS-Tiny": _build_gpt_oss}[name]
    path = root / name
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        build(path, build_tokenizer())
    return path


def predictor_config(start: int, end: int, num_experts: int = NUM_EXPERTS, **overrides) -> dict:
    """Return the config of a predictor for the layers [start, end)."""
    return {
        "model_name": "tiny", "start_layer_id": start, "end_layer_id": end,
        "model_kwargs": {"io_dim": num_experts * (end - start), "model_dim": 256,
                         "mamba_layer_num": 2, "mamba_version": 2, "d_state": 16,
                         "encoder_norm": True},
        "preprocess_type": "sparseksoftmax", "sparseksoftmax_topkk": 4, "dtype": "float32",
        "ds_gbias": None, **overrides,
    }


def build_predictors(root: Path, num_layers: int = NUM_LAYERS, layers_per_predictor: int = 2) -> list[str]:
    """Write randomly initialized predictors that cover `num_layers` layers."""
    paths = []
    for start in range(0, num_layers, layers_per_predictor):
        config = predictor_config(start, start + layers_per_predictor)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(start)
            state_dict = MambaModel(**config["model_kwargs"]).state_dict()
        path = root / f"predictor.{start}.{start + layers_per_predictor}.pt"
        torch.save({"config": config, "state_dict": state_dict, "train_info": {}}, path)
        paths.append(str(path))
    return paths
