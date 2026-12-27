import math
import torch
import torch.nn as nn
from mamba_ssm import Mamba2, Mamba3
from mamba_ssm.modules.block import Block
from mamba_ssm.ops.triton.layer_norm import RMSNorm
from functools import partial
from mamba_ssm.utils.generation import InferenceParams



class MambaModel(nn.Module):
    """Mamba-based sequence model that predicts the expert activations of the next step.

    The router outputs of a range of layers form one input token per generation step.

    Args:
        io_dim: Size of the input and output, i.e. the number of layers times the number of experts
            per layer.
        model_dim: Hidden size of the model.
        mamba_layer_num: Number of Mamba layers.
        mamba_version: Mamba version. 2 selects Mamba2, any other value Mamba3.
        d_state: Size of the SSM state.
        encoder_norm: Whether to normalize the output of the encoder.
        **kwargs: Ignored.
    """

    def __init__(
        self, 
        io_dim: int, 
        model_dim: int, 
        mamba_layer_num: int = 3, 
        mamba_version: int = 2,
        d_state: int = 128,
        encoder_norm: bool = False,
        # preds_steps: int = 3,
        **kwargs,
    ):
        super().__init__()

        self.io_dim = io_dim
        self.model_dim = model_dim
        self.mamba_layer_num = mamba_layer_num
        self.mamba_version = mamba_version
        # self.preds_steps = preds_steps

        # self.name = f"mamba{self.mamba_version}.{self.io_dim}.{self.model_dim}.{self.mamba_layer_num}.{self.preds_steps}"
        self.name = f"mamba{self.mamba_version}.{self.io_dim}.{self.model_dim}.{self.mamba_layer_num}"

        self.encoder = nn.Linear(self.io_dim, self.model_dim)
        self.encoder_norm = RMSNorm(self.model_dim) if encoder_norm else None

        self.mamba_ = Mamba2 if self.mamba_version == 2 else Mamba3

        self.mamba_layers = nn.ModuleList([
            Block(dim=self.model_dim,
                mixer_cls=partial(self.mamba_, layer_idx=i, d_state=d_state),
                mlp_cls=nn.Identity,
                norm_cls=partial(RMSNorm, eps=1e-5),
                fused_add_norm=True, residual_in_fp32=True)
            for i in range(self.mamba_layer_num)
        ])
        
        self.mamba_norm = RMSNorm(self.model_dim)

        # self.decoder = nn.Linear(self.model_dim, self.preds_steps * self.io_dim)
        self.decoder = nn.Linear(self.model_dim, self.io_dim)

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * self.mamba_layer_num))
        nn.init.normal_(self.decoder.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.decoder.bias)

    def forward(
        self, x: torch.Tensor, 
        seq_idx: torch.Tensor = None,
        cu_seqlens: torch.Tensor = None,
        inference_params: InferenceParams = None
    ) -> torch.Tensor:
        """Predict the scores of the step that follows each input step.

        Args:
            x: Expert activations of shape [batch, seq_len, layer_num, num_experts].
            seq_idx: Sequence index of each token, for packed sequences.
            cu_seqlens: Cumulative sequence lengths, for packed sequences.
            inference_params: States of the Mamba layers, for incremental inference.

        Returns:
            Unnormalized scores with the same shape as `x`.
        """
        bs, seq_len, layer_num, num_experts = x.shape
        x = x.reshape(bs, seq_len, self.io_dim)
        x = self.encoder(x)
        if self.encoder_norm is not None:
            x = self.encoder_norm(x)
        residual = None
        for ml in self.mamba_layers:
            x, residual = ml(
                x, residual,
                seq_idx=seq_idx,
                cu_seqlens=cu_seqlens,
                inference_params=inference_params,
            )
        x = self.mamba_norm(x, residual=residual)
        x = self.decoder(x)
        # x = x.reshape(bs, seq_len, self.preds_steps, layer_num, num_experts)
        x = x.reshape(bs, seq_len, layer_num, num_experts)
        return x



# class MambaModel(nn.Module):
#     def __init__(
#         self, 
#         io_dim: int, 
#         model_dim: int, 
#         mamba_layer_num: int = 3, 
#         mamba_version: int = 2,
#         preds_steps: int = 3,
#     ):
#         super().__init__()

#         self.io_dim = io_dim
#         self.model_dim = model_dim
#         self.mamba_layer_num = mamba_layer_num
#         self.mamba_version = mamba_version
#         self.preds_steps = preds_steps

#         self.name = f"mamba{self.mamba_version}.{self.io_dim}.{self.model_dim}.{self.mamba_layer_num}.{self.preds_steps}"

#         self.encoder = nn.Linear(self.io_dim, self.model_dim)
        
#         self.mamba_ = Mamba2 if self.mamba_version == 2 else Mamba3
        
#         self.mamba_layers = nn.ModuleList([
#             Block(dim=self.model_dim,
#                 mixer_cls=partial(self.mamba_, layer_idx=i),
#                 mlp_cls=nn.Identity,
#                 norm_cls=partial(RMSNorm, eps=1e-5),
#                 fused_add_norm=True, residual_in_fp32=True)
#             for i in range(self.mamba_layer_num)
#         ])
        
#         self.mamba_norm = RMSNorm(self.model_dim)

#         self.decoder = nn.Linear(self.model_dim, self.preds_steps * self.io_dim)

#         self._init_weights()

#     def _init_weights(self):
#         for name, p in self.named_parameters():
#             if name.endswith("out_proj.weight"):
#                 nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * self.mamba_layer_num))
#         nn.init.normal_(self.decoder.weight, mean=0.0, std=0.02)
#         nn.init.zeros_(self.decoder.bias)

#     def forward(
#         self, x: torch.Tensor, 
#         seq_idx: torch.Tensor = None,
#         cu_seqlens: torch.Tensor = None,
#         inference_params: InferenceParams = None
#     ) -> torch.Tensor:
#         bs, seq_len, layer_num, num_experts = x.shape
#         x = x.reshape(bs, seq_len, self.io_dim)
#         x = self.encoder(x)
#         residual = None
#         for ml in self.mamba_layers:
#             x, residual = ml(
#                 x, residual, 
#                 seq_idx=seq_idx,
#                 cu_seqlens=cu_seqlens,
#                 inference_params=inference_params,
#             )
#         x = self.mamba_norm(x, residual=residual)
#         x = self.decoder(x)
#         x = x.reshape(bs, seq_len, self.preds_steps, layer_num, num_experts)
#         return x



# class MambaModel(nn.Module):
#     def __init__(self, 
#                  io_dim: int, 
#                  model_dim: int | None = None, 
#                  mamba_layer_num: int = 3, 
#                  mamba_version: int = 2,
#                  ):
#         super().__init__()

#         self.io_dim = io_dim
#         self.model_dim = max(io_dim // 4, 512) if model_dim is None else model_dim
#         self.mamba_layer_num = mamba_layer_num
#         self.mamba_version = mamba_version

#         self.name = f"mamba{self.mamba_version}.{self.io_dim}.{self.model_dim}.{self.mamba_layer_num}"

#         self.encoder = nn.Linear(io_dim, self.model_dim)
        
#         self.mamba_ = Mamba2 if self.mamba_version == 2 else Mamba3
        
#         self.mamba_layers = nn.ModuleList([
#             Block(dim=self.model_dim,
#                 mixer_cls=partial(self.mamba_, layer_idx=i),
#                 mlp_cls=nn.Identity,
#                 norm_cls=partial(RMSNorm, eps=1e-5),
#                 fused_add_norm=True, residual_in_fp32=True)
#             for i in range(self.mamba_layer_num)
#         ])
        
#         self.mamba_norm = RMSNorm(self.model_dim)

#         self.decoder = nn.Linear(self.model_dim, io_dim)

#         self._init_weights()

#     def _init_weights(self):
#         for name, p in self.named_parameters():
#             if name.endswith("out_proj.weight"):
#                 nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * self.mamba_layer_num))
#         nn.init.normal_(self.decoder.weight, mean=0.0, std=0.02)
#         nn.init.zeros_(self.decoder.bias)

#     def forward(self, x: torch.Tensor, inference_params: InferenceParams = None) -> torch.Tensor:
#         bs, seq_len, layer_num, num_experts = x.shape
#         x = x.reshape(bs, seq_len, self.io_dim)
#         x = self.encoder(x)
#         residual = None
#         for ml in self.mamba_layers:
#             x, residual = ml(x, residual, inference_params=inference_params)
#         x = self.mamba_norm(x, residual=residual)
#         x = self.decoder(x)
#         x = x.reshape(bs, seq_len, layer_num, num_experts)
#         return x


# class MambaModel(nn.Module):
#     def __init__(self, 
#                  io_dim: int, 
#                  model_dim: int | None = None, 
#                  mamba_layer_num: int = 3, 
#                  mamba_version: int = 2,
#                  dtype: torch.dtype = torch.float32):
#         super().__init__()

#         self.io_dim = io_dim
#         self.model_dim = max(io_dim // 4, 512) if model_dim is None else model_dim
#         self.mamba_layer_num = mamba_layer_num
#         self.mamba_version = mamba_version
#         self.dtype = dtype

#         self.name = f"mamba{self.mamba_version}.{self.io_dim}.{self.model_dim}.{self.mamba_layer_num}.{self.dtype}"

#         self.encoder = nn.Linear(io_dim, self.model_dim, dtype=self.dtype)

#         if self.mamba_version == 2:
#             self.mamba_layers = nn.ModuleList([
#                 Mamba2(d_model=self.model_dim, dtype=self.dtype, layer_idx=i) 
#                 for i in range(self.mamba_layer_num)
#             ])
#         elif self.mamba_version == 3:
#             # chunk_size_config = {
#             #     torch.bfloat16: 16,
#             #     torch.float32: 8,
#             # }
#             # self.mamba_layers = nn.ModuleList([
#             #     Mamba3(d_model=self.model_dim, dtype=self.dtype, layer_idx=i, is_mimo=True, mimo_rank=4,
#             #            chunk_size=chunk_size_config[self.dtype])
#             #     for i in range(self.mamba_layer_num)
#             # ])
#             self.mamba_layers = nn.ModuleList([
#                 Mamba3(d_model=self.model_dim, dtype=self.dtype, layer_idx=i, is_mimo=False)
#                 for i in range(self.mamba_layer_num)
#             ])

#         else:
#             raise ValueError(f"mamba_version {self.mamba_version} is not supported")

#         self.decoder = nn.Linear(self.model_dim, io_dim, dtype=self.dtype)

    
#     def forward(self, x: torch.Tensor, inference_params: InferenceParams = None) -> torch.Tensor:
#         bs, seq_len, layer_num, num_experts = x.shape
#         x = x.reshape(bs, seq_len, self.io_dim)
#         x = self.encoder(x)
#         for ml in self.mamba_layers:
#             x = ml(x, inference_params=inference_params)
#         x = self.decoder(x)
#         x = x.reshape(bs, seq_len, layer_num, num_experts)
#         return x



# class MambaModel(nn.Module):
#     def __init__(self, 
#                  io_dim: int, 
#                  model_dim: int | None = None, 
#                  mamba_layer_num: int = 3, 
#                  mamba_version: int = 2,
#                  dtype: torch.dtype = torch.float32):
#         super().__init__()

#         self.io_dim = io_dim
#         self.model_dim = max(io_dim // 4, 512) if model_dim is None else model_dim
#         self.mamba_layer_num = mamba_layer_num
#         self.mamba_version = mamba_version
#         self.dtype = dtype

#         self.name = f"mamba{self.mamba_version}.{self.io_dim}.{self.model_dim}.{self.mamba_layer_num}.{self.dtype}"

#         self.encoder = nn.Linear(io_dim, self.model_dim, dtype=self.dtype)

#         if self.mamba_version == 2:
#             self.mamba_layers = nn.ModuleList([
#                 Mamba2(d_model=self.model_dim, dtype=self.dtype, layer_idx=i) 
#                 for i in range(self.mamba_layer_num)
#             ])
#         elif self.mamba_version == 3:
#             # chunk_size_config = {
#             #     torch.bfloat16: 16,
#             #     torch.float32: 8,
#             # }
#             # self.mamba_layers = nn.ModuleList([
#             #     Mamba3(d_model=self.model_dim, dtype=self.dtype, layer_idx=i, is_mimo=True, mimo_rank=4,
#             #            chunk_size=chunk_size_config[self.dtype])
#             #     for i in range(self.mamba_layer_num)
#             # ])
#             self.mamba_layers = nn.ModuleList([
#                 Mamba3(d_model=self.model_dim, dtype=self.dtype, layer_idx=i, is_mimo=False)
#                 for i in range(self.mamba_layer_num)
#             ])

#         else:
#             raise ValueError(f"mamba_version {self.mamba_version} is not supported")

#         self.decoder = nn.Linear(self.model_dim, io_dim, dtype=self.dtype)

#         self.infer_params = InferenceParams(max_seqlen=32768, max_batch_size=1)

    
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         bs, seq_len, layer_num, num_experts = x.shape
#         x = x.reshape(bs, seq_len, self.io_dim)
#         x = self.encoder(x)
#         for ml in self.mamba_layers:
#             x = ml(x, inference_params=self.infer_params)
#         self.infer_params.seqlen_offset += seq_len
#         x = self.decoder(x)
#         x = x.reshape(bs, seq_len, layer_num, num_experts)
#         return x
    
#     def reset(self) -> None:
#         self.infer_params = InferenceParams(max_seqlen=32768, max_batch_size=1)

