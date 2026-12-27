"""Loading of MXFP4 GPT-OSS experts as plain uint8 parameters.

`register_mxfp4_experts()` replaces the MXFP4 quantizer of transformers, so that `from_pretrained`
builds `Mxfp4SplitKExperts` modules. Their parameters have the names and shapes of the checkpoint
tensors, so nothing is converted at load time. On the CPU, the weights stay backed by the checkpoint
files.

Before the first forward pass, `to_splitk_layout` must transpose each module to the layout of
`mxfp4_splitk_moe_kernel`.
"""

import torch
from torch import nn
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
from transformers.integrations.mxfp4 import Mxfp4GptOssExperts
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts
from transformers.quantizers.auto import AUTO_QUANTIZER_MAPPING
from transformers.quantizers.quantizer_mxfp4 import Mxfp4HfQuantizer

# Number of values along K that share a scale.
_GROUP = 32


class Mxfp4SplitKExperts(Mxfp4GptOssExperts):
    """GPT-OSS experts with MXFP4 weights and the interface of `GptOssExperts`.

    The parameters of each projection, gate_up_proj (N = 2I, K = H) and down_proj (N = H, K = I),
    where H is the hidden and I the intermediate size:

                         As loaded           Split-K layout
        {proj}_blocks    [E, N, K/32, 16]    [E, K/2,  N]    uint8, two values per byte
        {proj}_scales    [E, N, K/32]        [E, K/32, N]    uint8, e8m0
        {proj}_bias      [E, N]              [E, N]          bf16
    """

    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.num_experts = config.num_local_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.alpha = 1.702
        self.limit = getattr(config, "swiglu_limit", 7.0)
        # Slot -> global expert id. Set with offloading, where the scales and biases are indexed by
        # global expert id.
        self.slot_to_expert: torch.Tensor | None = None
        self._is_splitk_layout = False

        E, H, I = self.num_experts, self.hidden_size, self.intermediate_size
        # Not an assert, which PYTHONOPTIMIZE=1 would disable.
        if H % (2 * _GROUP) or I % (2 * _GROUP):
            raise ValueError(f"hidden and intermediate size must be multiples of {2 * _GROUP}, got {H} and {I}")
        for proj, N, K in (("gate_up_proj", 2 * I, H), ("down_proj", H, I)):
            for name, shape, dtype in (
                ("blocks", (E, N, K // _GROUP, _GROUP // 2), torch.uint8),
                ("scales", (E, N, K // _GROUP), torch.uint8),
                ("bias", (E, N), torch.bfloat16),
            ):
                self.register_parameter(
                    f"{proj}_{name}", nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False))

    @torch.no_grad()
    def to_splitk_layout(self, device: torch.device | str):
        """Move the parameters to `device` in the split-K layout. Idempotent."""
        if self._is_splitk_layout:
            return
        for proj in ("gate_up_proj", "down_proj"):
            for name in ("blocks", "scales", "bias"):
                param = getattr(self, f"{proj}_{name}").data.to(device)
                if name == "blocks":
                    param = param.flatten(2)
                if name != "bias":
                    param = param.transpose(1, 2).contiguous()
                self.register_parameter(f"{proj}_{name}", nn.Parameter(param, requires_grad=False))
        self._is_splitk_layout = True

    def forward(self, hidden_states, router_indices=None, routing_weights=None):
        """Run the experts with the implementation selected in the model config."""
        if not self._is_splitk_layout:
            raise RuntimeError("call to_splitk_layout() before running the MXFP4 experts")
        experts_forward = ALL_EXPERTS_FUNCTIONS[self.config._experts_implementation]
        return experts_forward(self, hidden_states, router_indices, routing_weights)


class Mxfp4SplitKQuantizer(Mxfp4HfQuantizer):
    """Replaces `GptOssExperts` with `Mxfp4SplitKExperts` and loads the checkpoint tensors as is."""

    def validate_environment(self, *args, **kwargs):
        if not torch.cuda.is_available():
            raise RuntimeError("the MXFP4 experts kernels need a CUDA device")
        if self.quantization_config.dequantize:
            raise ValueError("Mxfp4Config(dequantize=True) is not supported")

    def param_needs_quantization(self, model, param_name: str, **kwargs) -> bool:
        return False

    def get_weight_conversions(self):
        return []

    def _process_model_before_weight_loading(self, model, **kwargs):
        names = [name for name, module in model.named_modules() if isinstance(module, GptOssExperts)]
        if not names:
            raise ValueError(f"{type(model).__name__} has no GPT-OSS experts to load as MXFP4")
        with torch.device("meta"):
            for name in names:
                model.set_submodule(name, Mxfp4SplitKExperts(model.config))


def register_mxfp4_experts():
    """Load MXFP4 checkpoints with `Mxfp4SplitKQuantizer`. Call this before `from_pretrained`."""
    AUTO_QUANTIZER_MAPPING["mxfp4"] = Mxfp4SplitKQuantizer
