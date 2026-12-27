import gc
import torch
from functools import partial
from typing import Callable, List, Optional, Sequence, Union
from tqdm import tqdm

from ..memory import MemoryManager
from ..hook import Qwen3RouterHook
from transformers import StaticCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
    Qwen3MoeDecoderLayer,
)


def _configure_inductor_for_manual_capture(num_cache_entries: int):
    """Configure torch.compile for functions that are captured into external CUDA graphs."""
    torch._inductor.config.triton.cudagraphs = False
    torch._inductor.config.freezing = False

    torch._dynamo.config.cache_size_limit = max(
        torch._dynamo.config.cache_size_limit, num_cache_entries
    )
    torch._dynamo.config.accumulated_cache_size_limit = max(
        torch._dynamo.config.accumulated_cache_size_limit, 4 * num_cache_entries
    )


class Segment:
    """One part of the decode step.

    Args:
        name: Name of the segment.
        fn: Function that runs the segment, reading and writing the shared static buffers.
        hook_modules: Modules whose hooks belong to the segment.
        layer_idx: Offloaded layer run by the segment, or -1.
    """

    __slots__ = ('name', 'fn', 'hook_modules', 'layer_idx')

    def __init__(
        self,
        name: str,
        fn: Callable[[], None],
        hook_modules: Optional[List[torch.nn.Module]] = None,
        layer_idx: int = -1,
    ):
        self.name = name
        self.fn = fn
        self.hook_modules = hook_modules or []
        self.layer_idx = layer_idx


class Qwen3Buffers:
    """Static buffers that connect the segments of the decode step."""

    def __init__(
        self, 
        batch_size: int,
        layer_num: int,
        config: Qwen3MoeConfig, 
        num_experts: int,
        num_select_experts: int,
        device: str, 
        dtype: torch.dtype, 
        max_static_cache_len: int
    ):
        hidden_size = config.hidden_size
        head_dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads

        # Graph inputs, written before each decode step.
        self.input_ids = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        self.position_ids = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        # Boolean attention mask over the whole static cache (True = visible).
        self.attention_mask = torch.zeros((batch_size, 1, 1, max_static_cache_len), dtype=torch.bool, device=device)
        # Valid KV range [cache_leftpad, cache_seqlens) per row, used by `fa2_static_kv_attention`.
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        self.cache_leftpad = torch.zeros(batch_size, dtype=torch.int32, device=device)

        # Embedding segment -> all attention segments.
        self.cos = torch.zeros((batch_size, 1, head_dim), dtype=dtype, device=device)
        self.sin = torch.zeros((batch_size, 1, head_dim), dtype=dtype, device=device)

        # Layer -> next layer.
        self.hidden = torch.zeros((batch_size, 1, hidden_size), dtype=dtype, device=device)

        # Attention and router -> offloading and experts of the same layer.
        self.residual = torch.zeros((batch_size, 1, hidden_size), dtype=dtype, device=device)
        self.moe_in = torch.zeros((batch_size, hidden_size), dtype=dtype, device=device)
        # One buffer per offloaded layer, because the predictor reads the logits of several layers.
        self.router_logits = [
            torch.zeros((batch_size, num_experts), dtype=dtype, device=device)
            for _ in range(layer_num)
        ]
        self.router_scores = torch.zeros((batch_size, num_select_experts), dtype=dtype, device=device)
        self.router_indices = torch.zeros((batch_size, num_select_experts), dtype=torch.long, device=device)

        # Head segment -> sampling.
        self.logits = torch.zeros((batch_size, 1, config.vocab_size), dtype=dtype, device=device)

    def mark_static_addresses(self):
        """Tell torch.compile that the buffers have fixed addresses."""
        for value in self.__dict__.values():
            if isinstance(value, torch.Tensor):
                torch._dynamo.mark_static_address(value)
            elif isinstance(value, list):
                for tensor in value:
                    torch._dynamo.mark_static_address(tensor)


class Qwen3OFFLOADCUDAGRAPH:
    """Qwen3-MoE inference with expert offloading and a CUDA-graph-captured decode step.

    The decode step consists of segments: the embedding, one segment per layer, and the head (final
    norm and lm_head). An offloaded layer runs the attention and the router, then the offloading
    steps (`proc_post_gate_offloading`), then the experts. All parts except the offloading steps can
    be compiled with `torch.compile`; the experts are not compiled by default.

    All segments are captured into a single graph, so decoding a token takes one replay. Decode
    steps differ in which predictors refresh their cache scores, and each distinct combination has
    its own graph.

    The prefill is not captured. It runs eagerly at the shape of the prompt.

    Args:
        model: The model, with its experts already managed by `memory_manager`.
        memory_manager: Owner of the offloading state.
        batch_size: Number of sequences decoded together.
        max_static_cache_len: Capacity of the static KV cache in tokens.
        decode_experts_implementation: Experts implementation of the decode step.
        prefill_experts_implementation: Experts implementation of the prefill.
        decode_attention_implementation: Attention implementation of the decode step. Defaults to
            the one the model was loaded with.
        prefill_attention_implementation: Attention implementation of the prefill. Defaults to the
            one the model was loaded with.
        num_warmup_steps: Number of times each distinct decode step runs before capture.
        use_torch_compile: Whether to compile the segments.
        compile_experts_segment: Whether to compile the experts too.
    """

    buffers_cls = Qwen3Buffers
    router_hook_cls = Qwen3RouterHook

    def __init__(
        self,
        model: Qwen3MoeForCausalLM,
        memory_manager: MemoryManager,
        batch_size: int = 1,
        max_static_cache_len: int = 8192,
        decode_experts_implementation: str = 'batched_mm',
        prefill_experts_implementation: Optional[str] = None,
        decode_attention_implementation: Optional[str] = None,
        prefill_attention_implementation: Optional[str] = None,
        num_warmup_steps: int = 3,
        use_torch_compile: bool = True,
        compile_experts_segment: bool = False,
    ):
        self.model = model
        self.memory_manager = memory_manager
        self.max_static_cache_len = max_static_cache_len
        self.decode_experts_implementation = decode_experts_implementation
        self.prefill_experts_implementation = prefill_experts_implementation
        self.num_warmup_steps = num_warmup_steps
        self.use_torch_compile = use_torch_compile
        self.compile_experts_segment = compile_experts_segment


        self.config: Qwen3MoeConfig = model.config
        # Default to the implementation the model was loaded with.
        self.decode_attention_implementation = decode_attention_implementation \
            or self.config._attn_implementation
        self.prefill_attention_implementation = prefill_attention_implementation \
            or self.config._attn_implementation
        self.layers: torch.nn.ModuleList[Qwen3MoeDecoderLayer] = model.model.layers
        self.dtype = model.dtype
        self.head_dim = getattr(self.config, 'head_dim', None) \
            or self.config.hidden_size // self.config.num_attention_heads

        self.router_hook = self.router_hook_cls(self.memory_manager)
        self.device = self.memory_manager.device
        self.start_layer_idx = self.memory_manager.start_layer_idx
        self.end_layer_idx = self.memory_manager.end_layer_idx
        self.layer_num = self.memory_manager.layer_num        
        self.num_experts = self.memory_manager.num_experts
        self.num_select_experts = self.memory_manager.num_select_experts
        assert self.layer_num == len(self.layers)
        
        self.batch_size = None
        self.buffers: Optional[Qwen3Buffers] = None
        self.static_cache: Optional[StaticCache] = None
        # Extra attention arguments of each phase, see `_attn_kwargs`.
        self.prefill_attn_kwargs: dict = {}
        self.decode_attn_kwargs: dict = {}
        self.segments: List[Segment] = []
        self.graph_pool = None
        # Graphs of the decode step, indexed by step % rollout_interval, see `capture`.
        self.per_decode_graphs: List[torch.cuda.CUDAGraph] = []
        # Index of the forward pass within the request, 0 for the prefill.
        self.step = 0
        # RoPE position of the next token of each sequence, set by `prefill`.
        self.next_position_ids: Optional[torch.Tensor] = None

        self._build(batch_size)

    def _build(self, batch_size: int):
        """Allocate all buffers for the given batch size and capture the decode step."""
        self.per_decode_graphs = []
        self.segments = []
        self.buffers = None
        self.static_cache = None
        self.graph_pool = None
        gc.collect()
        torch.cuda.empty_cache()

        self.batch_size = batch_size

        self.buffers = self.buffers_cls(
            self.batch_size, self.layer_num,
            self.config, self.num_experts, self.num_select_experts,
            self.device, self.dtype, self.max_static_cache_len
        )
        self.prefill_attn_kwargs = self._attn_kwargs(self.prefill_attention_implementation)
        self.decode_attn_kwargs = self._attn_kwargs(self.decode_attention_implementation)
        if self.use_torch_compile:
            # Two cache entries per layer, with headroom for another capture.
            _configure_inductor_for_manual_capture(2 * len(self.layers) + 16)
            self.buffers.mark_static_addresses()

        # The initialization also marks the K/V tensors as having static addresses.
        self.static_cache = StaticCache(config=self._cache_config(), max_cache_len=self.max_static_cache_len)
        self.static_cache.early_initialization(
            batch_size=self.batch_size,
            num_heads=self.config.num_key_value_heads,
            head_dim=self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )

        self.segments = self._build_segments()

        self.capture()

    # ── Model structure ───────────────────────────────────────────────────────

    def _cache_config(self):
        """Return the config from which the static KV cache is built."""
        return self.config

    def _router(self, layer_idx: int) -> torch.nn.Module:
        """Return the router of a layer."""
        return self.layers[layer_idx].mlp.gate

    def _prefill_mask(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Return the attention mask of the prefill, or None if the attention needs none."""
        mask_function = create_causal_mask if self.config.sliding_window is None \
            else create_sliding_window_causal_mask
        return mask_function(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=self.static_cache,
            position_ids=position_ids,
        )

    # ── Offloading ────────────────────────────────────────────────────────────

    def proc_post_gate_offloading(
        self,
        module: torch.nn.Module,
        router_logits: torch.Tensor,
        router_scores: torch.Tensor,
        router_indices: torch.Tensor
    ):
        """Run the offloading steps, mapping `router_indices` to slot ids in place."""
        self.router_hook.post_forward(
            module, (router_logits, router_scores, router_indices)
        )

    # ── Segments ──────────────────────────────────────────────────────────────

    def _router_logits_buf(self, layer_idx: int) -> torch.Tensor:
        """Return the router logits buffer of the model layer `layer_idx`."""
        return self.buffers.router_logits[layer_idx - self.start_layer_idx]

    def _is_offloaded_layer(self, layer_idx: int) -> bool:
        """Return whether the experts of the layer are offloaded."""
        if not (self.start_layer_idx <= layer_idx < self.end_layer_idx):
            return False
        return True

    def _compiled(self, fn: Callable) -> Callable:
        """Compile a segment for static shapes, without the CUDA graphs of torch.compile."""
        if not self.use_torch_compile:
            return fn
        return torch.compile(fn, mode='max-autotune-no-cudagraphs', dynamic=False, fullgraph=False)

    def _build_segments(self) -> List[Segment]:
        """Create the segments of the decode step in execution order."""
        embed_fn = self._compiled(self._embed_fn)
        attn_router_fn = self._compiled(self._attn_router_fn)
        layer_fn = self._compiled(self._layer_fn)
        head_fn = self._compiled(self._head_fn)
        # The experts are a single custom kernel call, so they are not compiled by default.
        experts_fn = self._compiled(self._experts_fn) if self.compile_experts_segment \
            else self._experts_fn

        segments = [Segment('embed', embed_fn)]
        for layer_idx in range(len(self.layers)):
            if self._is_offloaded_layer(layer_idx):
                segments.append(Segment(
                    f'offloaded_layer.{layer_idx}',
                    partial(self._offloaded_layer_fn, attn_router_fn, experts_fn, layer_idx),
                    layer_idx=layer_idx,
                ))
            else:
                segments.append(Segment(f'layer.{layer_idx}', partial(layer_fn, layer_idx)))
        segments.append(Segment('head', head_fn))
        return segments

    def _embed_fn(self):
        """Run the token and rotary embeddings."""
        buf = self.buffers
        inputs_embeds = self.model.model.embed_tokens(buf.input_ids)
        cos, sin = self.model.model.rotary_emb(inputs_embeds, buf.position_ids)
        buf.hidden.copy_(inputs_embeds)
        buf.cos.copy_(cos)
        buf.sin.copy_(sin)
    
    # For reference: `Qwen3MoeDecoderLayer.forward`, which the methods below split into parts.
    '''
        def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states
    '''
    
    def _attn_router_fn(self, layer_idx: int):
        """Run the first half of the decoder layer, up to and including the router."""
        layer = self.layers[layer_idx]
        layer: Qwen3MoeDecoderLayer
        
        buf = self.buffers

        hidden_states = buf.hidden
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
        hidden_states, _ = layer.self_attn(
            hidden_states=hidden_states,
            position_embeddings=(buf.cos, buf.sin),
            attention_mask=buf.attention_mask,
            past_key_values=self.static_cache,
            **self.decode_attn_kwargs,
        )
        hidden_states = residual + hidden_states

        buf.residual.copy_(hidden_states)
        hidden_states = layer.post_attention_layernorm(hidden_states)
        buf.moe_in.copy_(hidden_states.view(-1, self.config.hidden_size))

        router_logits, router_scores, router_indices = self._router(layer_idx)(buf.moe_in)
        self._router_logits_buf(layer_idx).copy_(router_logits)
        buf.router_scores.copy_(router_scores)
        buf.router_indices.copy_(router_indices)

    def _offload_fn(self, layer_idx: int):
        """Run the offloading steps on the static buffers."""
        buf = self.buffers
        self.proc_post_gate_offloading(
            self._router(layer_idx),
            self._router_logits_buf(layer_idx),
            buf.router_scores,
            buf.router_indices,
        )

    def _experts_fn(self, layer_idx: int):
        """Run the experts of the layer, which index the slot pool with `router_indices`."""
        layer = self.layers[layer_idx]
        layer: Qwen3MoeDecoderLayer
        
        buf = self.buffers

        expert_out = layer.mlp.experts(buf.moe_in, buf.router_indices, buf.router_scores)
        torch.add(buf.residual, expert_out.view(self.batch_size, 1, self.config.hidden_size), out=buf.hidden)

    def _offloaded_layer_fn(self, attn_router_fn: Callable, experts_fn: Callable, layer_idx: int):
        """Run one offloaded layer: attention and router, offloading, experts."""
        attn_router_fn(layer_idx)
        self._offload_fn(layer_idx)
        experts_fn(layer_idx)

    def _layer_fn(self, layer_idx: int):
        """Run a whole decoder layer that is not offloaded."""
        buf = self.buffers
        hidden_states = self.layers[layer_idx](
            buf.hidden,
            attention_mask=buf.attention_mask,
            position_ids=buf.position_ids,
            past_key_values=self.static_cache,
            use_cache=True,
            position_embeddings=(buf.cos, buf.sin),
            **self.decode_attn_kwargs,
        )
        buf.hidden.copy_(hidden_states)

    def _head_fn(self):
        """Run the final norm and the lm_head."""
        buf = self.buffers
        hidden_states = self.model.model.norm(buf.hidden)
        buf.logits.copy_(self.model.lm_head(hidden_states))

    # ── Capture ───────────────────────────────────────────────────────────────

    def _run_segments(self, step: int, progress: Optional[tqdm] = None):
        """Run every segment once, as in decode step `step`."""
        with self.memory_manager.predictor_container.capture_mode(step):
            for segment in self.segments:
                segment.fn()
                if progress is not None:
                    progress.update()

    @torch.no_grad()
    def capture(self):
        """Compile, warm up and capture the decode step into CUDA graphs."""
        self._set_experts_implementation(self.decode_experts_implementation)
        self._set_attention_implementation(self.decode_attention_implementation)

        # Stop the prefetch worker during capture. MemoryManager.reset() restarts it.
        self.memory_manager.prefetch_worker.stop()

        buf = self.buffers
        # Placeholder inputs. Position 0 is visible, because an empty mask would produce NaNs.
        buf.router_indices.zero_()
        buf.attention_mask.zero_()
        buf.attention_mask[..., 0] = True
        buf.cache_seqlens.fill_(1)
        buf.cache_leftpad.zero_()
        buf.input_ids.zero_()
        buf.position_ids.zero_()

        torch.cuda.synchronize(self.device)

        # The sets of rollouts in one interval of decode steps, and one step for each distinct set.
        container = self.memory_manager.predictor_container
        interval = container.rollout_interval
        rollouts = [container.rollout_predictors(step) for step in range(interval, 2 * interval)]
        distinct = {r: interval + i for i, r in enumerate(rollouts)}

        # Compile every segment on the default stream before the warmup.
        if self.use_torch_compile:
            with tqdm(desc='Compiling Decode Segments', total=len(self.segments)) as progress:
                self._run_segments(interval, progress)
            torch.cuda.synchronize(self.device)

        # Warm up on a side stream, as capture does, so one-time allocations happen before capture.
        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side_stream):
            for step in distinct.values():
                for _ in range(self.num_warmup_steps):
                    self._run_segments(step)
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        torch.cuda.synchronize(self.device)

        # Capture the whole decode step once per distinct set of rollouts. The graphs share a memory
        # pool, because they never run concurrently and exchange data only through static buffers.
        self.graph_pool = torch.cuda.graph_pool_handle()
        graphs = {}
        with tqdm(desc='Capturing Decode CUDA Graphs', total=len(distinct) * len(self.segments)) as progress:
            for r, step in distinct.items():
                graphs[r] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[r], pool=self.graph_pool, capture_error_mode='thread_local'):
                    self._run_segments(step, progress)
        self.per_decode_graphs = [graphs[r] for r in rollouts]
        torch.cuda.synchronize(self.device)

        # Reset the cache length, which the warmup has advanced.
        self.static_cache.reset()
        buf.attention_mask.zero_()

        # Discard the offloading state left by the warmup and restart the prefetch worker.
        self.memory_manager.reset(self.batch_size, check_errors=False)

    def _set_experts_implementation(self, implementation: str):
        if self.config._experts_implementation != implementation:
            self.model.set_experts_implementation(implementation)

    def _set_attention_implementation(self, implementation: str):
        if self.config._attn_implementation != implementation:
            self.model.set_attn_implementation(implementation)

    def _attn_kwargs(self, implementation: str) -> dict:
        """Return the extra arguments that an attention implementation requires."""
        if implementation != 'fa2_static_kv_attention':
            return {}
        return dict(
            cache_seqlens=self.buffers.cache_seqlens,
            cache_leftpad=self.buffers.cache_leftpad,
        )

    # ── Generation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Run the prompt eagerly and fill the static KV cache. Batches must be left-padded.

        Returns:
            The logits of the last position, of shape [batch, vocab].
        """
        self._set_experts_implementation(self.prefill_experts_implementation)
        self._set_attention_implementation(self.prefill_attention_implementation)

        # Transformers' convention for left padding: tokens are numbered from 0, padding gets 1.
        position_ids = attention_mask.long().cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)

        self.static_cache.reset()

        # Valid KV range per row, used by `fa2_static_kv_attention`.
        prompt_len = input_ids.shape[1]
        self.buffers.cache_leftpad.copy_(prompt_len - attention_mask.sum(dim=-1))
        self.buffers.cache_seqlens.fill_(prompt_len)

        inputs_embeds = self.model.model.embed_tokens(input_ids)
        causal_mask = self._prefill_mask(inputs_embeds, attention_mask, position_ids)
        position_embeddings = self.model.model.rotary_emb(inputs_embeds, position_ids)

        hidden_states = inputs_embeds
        for layer_idx in range(len(self.layers)):
            if self._is_offloaded_layer(layer_idx):
                hidden_states = self._prefill_offloaded_layer(
                    layer_idx, hidden_states, causal_mask, position_ids, position_embeddings
                )
            else:
                hidden_states = self.layers[layer_idx](
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_values=self.static_cache,
                    use_cache=True,
                    position_embeddings=position_embeddings,
                    **self.prefill_attn_kwargs,
                )

        # Only the logits of the last position are needed for sampling.
        hidden_states = self.model.model.norm(hidden_states[:, -1:, :])
        logits = self.model.lm_head(hidden_states)

        # Initialize the decode mask with the padding of the prompt.
        self.buffers.attention_mask.zero_()
        self.buffers.attention_mask[:, 0, 0, :prompt_len] = attention_mask.bool()
        # The generated tokens continue the numbering of each sequence.
        self.next_position_ids = attention_mask.long().sum(dim=-1, keepdim=True)
        self.step = 0

        return logits[:, -1, :]

    def _prefill_offloaded_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        causal_mask: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        position_embeddings: tuple,
    ) -> torch.Tensor:
        """Run one offloaded layer eagerly at the shape of the prompt."""
        layer = self.layers[layer_idx]

        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
        hidden_states, _ = layer.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask,
            past_key_values=self.static_cache,
            **self.prefill_attn_kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = layer.post_attention_layernorm(hidden_states)

        batch_size, seq_len, hidden_size = hidden_states.shape
        moe_in = hidden_states.view(-1, hidden_size)
        router = self._router(layer_idx)
        router_logits, router_scores, router_indices = router(moe_in)
        # Make the active experts resident and map `router_indices` to slot ids.
        self.proc_post_gate_offloading(router, router_logits, router_scores, router_indices)
        expert_out = layer.mlp.experts(moe_in, router_indices, router_scores)

        return residual + expert_out.view(batch_size, seq_len, hidden_size)

    @torch.no_grad()
    def decode_step(self, token: torch.Tensor, cache_position: int) -> torch.Tensor:
        """Feed one token per sequence by replaying the graph of the current decode step.

        Args:
            token: The token to feed for each sequence.
            cache_position: KV cache slot of the token, shared by the batch. RoPE positions are
                tracked per sequence.

        Returns:
            The logits of the next token, of shape [batch, vocab]. They are a view of a static
            buffer that the next call overwrites.
        """
        buf = self.buffers
        buf.input_ids.copy_(token.view(self.batch_size, 1))
        buf.position_ids.copy_(self.next_position_ids)
        buf.attention_mask[..., cache_position] = True
        # The K/V of this token is written at `cache_position` before the attention reads the cache.
        buf.cache_seqlens.fill_(cache_position + 1)

        self.step += 1
        self.per_decode_graphs[self.step % len(self.per_decode_graphs)].replay()

        self.next_position_ids += 1
        return buf.logits[:, -1, :]

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 128,
        do_sample: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        pad_token_id: Optional[int] = None,
        stopping_criteria: Optional[Sequence[Callable]] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Generate with the captured decode graphs, by greedy decoding or sampling.

        Args:
            input_ids: Left-padded prompts of shape [batch, prompt_len].
            attention_mask: Mask of the prompts, 0 for padding. Defaults to all ones.
            max_new_tokens: Maximum number of generated tokens.
            do_sample: Whether to sample. This and the following options default to the model's
                generation config.
            temperature: Sampling temperature.
            top_k: Number of most likely tokens to sample from, 0 to disable.
            top_p: Probability mass of the tokens to sample from.
            eos_token_id: Token ids that end a sequence.
            pad_token_id: Token id that pads finished sequences.
            stopping_criteria: Callables invoked with the sequences so far after every token. Their
                return value is ignored.
            **kwargs: Ignored.

        Returns:
            The sequences, prompt included, as returned by `model.generate`.
        """
        assert input_ids.shape[0] == self.batch_size, (
            f'input batch {input_ids.shape[0]} does not match the captured batch size '
            f'{self.batch_size}; call `reset(batch_size)` first'
        )
        prompt_len = input_ids.shape[1]
        assert prompt_len + max_new_tokens <= self.max_static_cache_len, (
            f'prompt ({prompt_len}) + max_new_tokens ({max_new_tokens}) exceeds '
            f'max_static_cache_len ({self.max_static_cache_len})'
        )

        generation_config = self.model.generation_config
        do_sample = generation_config.do_sample if do_sample is None else do_sample
        temperature = generation_config.temperature if temperature is None else temperature
        top_k = generation_config.top_k if top_k is None else top_k
        top_p = generation_config.top_p if top_p is None else top_p
        if eos_token_id is None:
            eos_token_id = generation_config.eos_token_id
        if pad_token_id is None:
            pad_token_id = generation_config.pad_token_id
        eos_token_ids = None
        if eos_token_id is not None:
            eos_token_id = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)
            eos_token_ids = torch.tensor(eos_token_id, dtype=torch.long)
            if pad_token_id is None: pad_token_id = eos_token_id[0]

        input_ids = input_ids.to(self.device)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        attention_mask = attention_mask.to(self.device)

        # Host-side state: the sequences so far, and which of them have ended.
        sequence = torch.empty((self.batch_size, prompt_len + max_new_tokens), dtype=torch.long)
        sequence[:, :prompt_len] = input_ids
        length = prompt_len
        finished = torch.zeros(self.batch_size, dtype=torch.bool)
        # Pinned memory, so that copying a token to it does not block the host.
        host_token = torch.empty(self.batch_size, dtype=torch.long, pin_memory=True)
        stream = torch.cuda.current_stream(self.device)

        next_token_logits = self.prefill(input_ids, attention_mask)

        # Each decode step is queued before the host waits for its input token, so the device does
        # not idle between steps. The end of a reply is therefore detected one step late, and the
        # extra step is discarded. The first token is the exception: it marks the end of the
        # prefill, so the host waits for it before queuing the next step.
        for step in range(max_new_tokens):
            next_token = self._sample(next_token_logits, do_sample, temperature, top_k, top_p)
            if finished.any():
                next_token = next_token.masked_fill(finished.to(self.device).unsqueeze(-1), pad_token_id)
            host_token.copy_(next_token.view(-1), non_blocking=True)
            token_copied = stream.record_event()

            has_next = step < max_new_tokens - 1
            if has_next and step > 0:
                next_token_logits = self.decode_step(next_token, prompt_len + step)

            token_copied.synchronize()
            sequence[:, length] = host_token
            length += 1
            if eos_token_ids is not None:
                finished |= torch.isin(host_token, eos_token_ids)

            if stopping_criteria is not None:
                for criterion in stopping_criteria:
                    criterion(sequence[:, :length], None)

            if finished.all(): break
            if has_next and step == 0:
                next_token_logits = self.decode_step(next_token, prompt_len + step)

        return sequence[:, :length].to(self.device)

    def _sample(
        self,
        logits: torch.Tensor,
        do_sample: bool,
        temperature: float,
        top_k: Optional[int],
        top_p: Optional[float],
    ) -> torch.Tensor:
        """Choose the next token of each sequence.

        Temperature, top-k and top-p are applied in the same order as in `model.generate`.

        Args:
            logits: Logits of shape [batch, vocab].

        Returns:
            Token ids of shape [batch, 1].
        """
        if not do_sample:
            return logits.argmax(dim=-1, keepdim=True)

        logits = logits.float()
        if temperature is not None and temperature != 1.0:
            logits = logits / temperature

        if top_k:
            top_k = min(top_k, logits.shape[-1])
            kth_value = logits.topk(top_k, dim=-1).values[..., -1, None]
            logits = logits.masked_fill(logits < kth_value, float('-inf'))

        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_indices = logits.sort(dim=-1, descending=False)
            cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
            # Keep the smallest set of tokens with a total probability of at least top_p.
            sorted_remove = cumulative_probs <= (1 - top_p)
            remove = sorted_remove.scatter(1, sorted_indices, sorted_remove)
            logits = logits.masked_fill(remove, float('-inf'))

        # Equivalent to torch.multinomial(probs, 1), without its validation of `probs`.
        probs = logits.softmax(dim=-1)
        noise = torch.empty_like(probs).exponential_(1)
        return (probs / noise).argmax(dim=-1, keepdim=True)


    def reset(self, batch_size: int):
        """Prepare for a new request, capturing again if the batch size has changed."""
        if self.batch_size != batch_size:
            self._build(batch_size)

    def close(self):
        """Release the graphs, the buffers and all references to the model."""
        self.per_decode_graphs = []
        for segment in self.segments:
            segment.fn = None
            segment.hook_modules = []
        self.segments = []
        self.graph_pool = None
        self.buffers = None
        self.static_cache = None
        self.next_position_ids = None
        self.router_hook = None
        self.layers = None
        self.model = None
        self.memory_manager = None
        self.batch_size = None
        gc.collect()
        torch.cuda.empty_cache()
