from contextlib import contextmanager
import torch
from seqmoe.predictor.forecasting.model import MambaModel
from mamba_ssm.utils.generation import InferenceParams
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm
import torch.nn.functional as F
from seqmoe.utils.model_config import MODEL_CONFIG
from seqmoe.inference.kernel.register_fused_topk_softmax import (
    sparse_k_softmax as fused_sparse_k_softmax, softmax_topk as fused_softmax_topk,
)


def load_predictor_checkpoints(
    predictor_file_list: List[str], layer_num: int, num_experts: int
) -> List[Dict]:
    """Load predictor checkpoints, ordered by the layers they cover.

    Args:
        predictor_file_list: Paths of the checkpoints, in any order.
        layer_num: Number of layers the predictors must cover together.
        num_experts: Number of experts per layer.

    Raises:
        ValueError: If a checkpoint is malformed or does not fit the model, or if the
            checkpoints do not cover `layer_num` layers in contiguous, equal-sized ranges.
    """
    if not predictor_file_list:
        raise ValueError("no predictor checkpoint given")

    ckpts = []
    for path in predictor_file_list:
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(ckpt, dict) or "config" not in ckpt or "state_dict" not in ckpt:
            raise ValueError(f"{path}: predictor checkpoint must contain 'config' and 'state_dict'")
        config = ckpt["config"]
        start, end = config["start_layer_id"], config["end_layer_id"]
        io_dim, expected = config["model_kwargs"]["io_dim"], num_experts * (end - start)
        if io_dim != expected:
            raise ValueError(
                f"{path}: io_dim is {io_dim}, expected {expected} "
                f"({num_experts} experts x layers {start}-{end})"
            )
        ckpts.append(ckpt)

    ckpts.sort(key=lambda ckpt: ckpt["config"]["start_layer_id"])
    configs = [ckpt["config"] for ckpt in ckpts]

    for key in ("preprocess_type", "sparseksoftmax_topkk"):
        values = [config[key] for config in configs]
        if len(set(values)) > 1:
            raise ValueError(f"predictors must share the same {key}, got {values}")

    ranges = [(config["start_layer_id"], config["end_layer_id"]) for config in configs]
    if any(prev[1] != cur[0] for prev, cur in zip(ranges, ranges[1:])):
        raise ValueError(f"predictor layer ranges must be contiguous, got {ranges}")
    if len({end - start for start, end in ranges}) > 1:
        raise ValueError(f"predictor layer ranges must have the same size, got {ranges}")
    if ranges[-1][1] - ranges[0][0] != layer_num:
        raise ValueError(f"predictors must cover {layer_num} layers, got {ranges}")

    return ckpts


class PredictorContainer:
    """Runs the predictors that forecast the expert activations.

    Each predictor covers a contiguous range of layers and is triggered on the last one. From the
    router logits of these layers, it predicts the experts of the next decode step, which drive the
    prefetching. A rollout then forecasts further steps, which yield the cache scores that drive
    the eviction.

    Args:
        model_name: Key of the model in `MODEL_CONFIG`.
        layer_num: Number of layers covered by all predictors together.
        num_experts: Number of experts per layer.
        predictor_file_list: Paths of the predictor checkpoints.
        preds_topk: Number of predicted experts per layer to prefetch.
        preds_times: Number of decode steps to forecast for the cache scores.
        num_ranks: Number of ranked experts per layer kept for the recall statistics.
        device: Device to run on.
        stream: Stream to run on. Defaults to a new stream.
        max_seqlen: Maximum sequence length of the predictor states.
        max_batch_size: Maximum batch size of the predictor states.
        cache_decay: Weight ratio of consecutive forecast steps in the cache scores.
        dtype: Precision to run in.
        is_interval_rollout: Whether each predictor refreshes its cache scores once every
            `ROLLOUT_INTERVAL` decode steps instead of at every step.
    """

    # Number of decode steps between two rollouts of a predictor with interval rollouts. The setup
    # wizard and the README state this number too.
    ROLLOUT_INTERVAL = 4

    def __init__(
        self,
        model_name: str,
        layer_num: int,
        num_experts: int,
        predictor_file_list: List[str],
        preds_topk: int,
        preds_times: int,
        num_ranks: int,

        device: str = "cuda:0",
        stream: Optional[torch.cuda.Stream] = None,
        max_seqlen: int = 32768,
        max_batch_size: int = 16,

        cache_decay: float = 0.5,

        dtype: torch.dtype = torch.bfloat16,

        is_interval_rollout: bool = True,
    ):

        self.layer_num = layer_num
        self.num_experts = num_experts

        ckpts = load_predictor_checkpoints(predictor_file_list, layer_num, num_experts)
        configs = [ckpt["config"] for ckpt in ckpts]

        self.preds_topk = preds_topk
        self.preds_times = preds_times
        self.num_ranks = num_ranks

        # Decay factor lambda of the probabilistic Belady policy: forecast step j has the weight
        # lambda ** j.
        assert 0.0 < cache_decay < 1.0, f"cache_decay must be in (0, 1), got {cache_decay}"
        self.cache_decay = cache_decay

        self.device = device

        # Stream the predictors run on, see `predict` and `join_preds_output`.
        self.stream = stream if stream is not None else torch.cuda.Stream(self.device)

        self.max_seqlen = max_seqlen
        self.max_batch_size = max_batch_size

        self.num_predictors = len(ckpts)

        # With preds_times == 1, the scores need no rollout and are refreshed at every step.
        self.rollout_interval = self.ROLLOUT_INTERVAL if is_interval_rollout and preds_times > 1 else 1
        # Index of the forward pass within the request, 0 for the prefill. Graph replays do not
        # advance it.
        self.step = 0

        # Name of the running model, which may be a quantized variant of the one the predictors were
        # trained for.
        self.model_name = model_name
        self.model_config = MODEL_CONFIG[self.model_name]

        self.preprocess_type: str = configs[0]["preprocess_type"]
        self.sparseksoftmax_topkk: int = configs[0]["sparseksoftmax_topkk"]
        # Precision to run in, independent of the precision of the checkpoints.
        self.dtype = dtype

        # Gate biases of the layers covered by each predictor, (1, 1, num_layer, num_expert).
        if self.model_name.startswith('DeepSeek-V4-'):
            self.ds_gbias_list = [
                config["ds_gbias"].to(device=self.device, dtype=torch.float32)[None, None]
                for config in configs
            ]

        # Layer ranges relative to the first covered layer.
        self.layer_bias = configs[0]["start_layer_id"]
        self.preds_range = [
            (config["start_layer_id"] - self.layer_bias, config["end_layer_id"] - self.layer_bias)
            for config in configs
        ]

        self.trigger_layers = {}
        for i in range(self.num_predictors):
            _, end_layer_id = self.preds_range[i]
            self.trigger_layers[end_layer_id - 1] = i

        self.predictor_list = []
        for ckpt in tqdm(ckpts, desc="loading predictors", total=self.num_predictors):
            predictor = MambaModel(**ckpt["config"]["model_kwargs"])
            predictor.load_state_dict(ckpt["state_dict"])
            predictor = predictor.to(dtype=self.dtype, device=self.device).eval()
            self.predictor_list.append(predictor)

        self.infer_params_list = [
            InferenceParams(max_seqlen=self.max_seqlen, max_batch_size=self.max_batch_size)
            for _ in range(self.num_predictors)
        ]

        # Scratch states for the autoregressive rollout.
        self.scratch_params_list = [
            InferenceParams(max_seqlen=self.max_seqlen, max_batch_size=self.max_batch_size)
            for _ in range(self.num_predictors)
        ]

        self.router_logits_list: List[torch.Tensor] = []

        self.batch_size = 1


        self.preds_num_layer = self.preds_range[0][1] - self.preds_range[0][0]
        # Output buffers with fixed device addresses, shared by all predictors.
        self.prefetch_confidence = torch.zeros(
            (self.preds_num_layer, self.preds_topk),
            dtype=torch.float32, device=self.device
        )

        self.prefetch_indices = torch.zeros(
            (self.preds_num_layer, self.preds_topk),
            dtype=torch.int64, device=self.device
        )

        self.ranked_indices = torch.zeros(
            (self.preds_num_layer, self.num_ranks),
            dtype=torch.int64, device=self.device
        )

        self.cache_scores = torch.zeros(
            (self.preds_num_layer, self.num_experts),
            dtype=torch.float32, device=self.device
        )

        self._state_batch_size = self.batch_size

        self._allocate_states(self._state_batch_size)

    def add_router_logits(self, logits: torch.Tensor):
        """Record the router logits of the next layer."""
        if len(self.router_logits_list) == self.layer_num:
            self.router_logits_list.clear()
    
        self.router_logits_list.append(logits.view(self.batch_size, -1, 1, self.num_experts))

    def check_trigger(self, layer_idx: int)-> Tuple[bool, int]:
        """Return whether the layer triggers a predictor, and the predictor's index or -1."""
        predictor_idx = self.trigger_layers.get(layer_idx, None)
        return (True, predictor_idx) if predictor_idx is not None else (False, -1)

    def rollout_predictors(self, step: int) -> Tuple[int, ...]:
        """Return the predictors that refresh their cache scores in forward pass `step`.

        All predictors do so in the prefill. Afterwards, each does so once every `rollout_interval`
        steps, spread evenly over the interval.
        """
        if step == 0:
            return tuple(range(self.num_predictors))
        phase = step % self.rollout_interval
        return tuple(
            i for i in range(self.num_predictors)
            if i * self.rollout_interval // self.num_predictors == phase
        )

    def zscore(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize the last dimension to zero mean and unit variance."""
        return (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-6)
    
    def sparse_k_softmax(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """Apply softmax to the top-k values of the last dimension and set the rest to zero."""
        # topk_values, topk_indices = torch.topk(x, k, dim=-1)
        # masked_x = torch.full_like(x, float("-inf"), device=x.device)
        # masked_x.scatter_(-1, topk_indices, topk_values)
        # x = torch.softmax(masked_x, dim=-1)
        # return x
        return fused_sparse_k_softmax(x, k)

    def preprocess(self, x: torch.Tensor, predictor_idx: int, is_router_logits: bool = True) -> torch.Tensor:
        """Convert router logits, or the output of a predictor, to the input of a predictor."""

        x = x.to(self.device).to(torch.float32)

        # The softplus and gate bias correction applies only to router logits.
        is_ds = is_router_logits and self.model_name.startswith('DeepSeek-V4-')

        if is_ds:
            x = F.softplus(x).sqrt() + self.ds_gbias_list[predictor_idx]

        if self.preprocess_type == "softmax":
            if is_ds: x /= 0.25
            x = torch.softmax(x, dim=-1)
        
        elif self.preprocess_type == 'zscore':
            x = self.zscore(x)
        
        elif self.preprocess_type == 'sparseksoftmax':
            k = self.model_config['num_select_experts'] + self.sparseksoftmax_topkk
            x = self.sparse_k_softmax(x, k)
            
        else:
            raise ValueError(f"Unknown preprocess_type: {self.preprocess_type}")
        
        return x.to(self.dtype)
    
    
    def _predict_body(self, predictor_idx: int, router_logits: torch.Tensor, is_rollout: bool) -> None:
        """Run one prediction and write the results into the output buffers.

        The first predicted step drives the prefetching. With `is_rollout`, `preds_times - 1`
        further steps are rolled out on scratch states to refresh the cache scores.

        All shapes are static and nothing synchronizes with the host, so the prediction can be
        captured into a CUDA graph.
        """
        predictor = self.predictor_list[predictor_idx]
        infer_params = self.infer_params_list[predictor_idx]

        x = self.preprocess(router_logits, predictor_idx)

        # Consume the router logits and advance the predictor state. The prefill has seqlen > 1.
        out = predictor(x, inference_params=infer_params)
        # Keep only the last position: (batch, num_layer, num_expert).
        out = out[:, -1]

        # Scores of the next step, averaged over the batch.
        prefetch_scores = out.mean(dim=0, dtype=torch.float32)  # (num_layer, num_expert)
        # Rank the experts of each layer, with their softmax probability as the confidence. The
        # first preds_topk are prefetched, the first num_ranks go to the recall statistics.
        # prefetch_confidence, prefetch_indices = torch.softmax(
        #     prefetch_scores, dim=-1
        # ).topk(self.preds_topk, dim=-1)  # both (num_layer, preds_topk)
        top_confidence, top_indices = fused_softmax_topk(
            prefetch_scores, max(self.preds_topk, self.num_ranks)
        )  # both (num_layer, max(preds_topk, num_ranks))

        # These copies stay on the device and do not synchronize with the host.
        self.prefetch_confidence.copy_(top_confidence[:, :self.preds_topk])
        self.prefetch_indices.copy_(top_indices[:, :self.preds_topk])
        self.ranked_indices.copy_(top_indices[:, :self.num_ranks])
        if not is_rollout:
            return

        if self.preds_times > 1:
            batch = out.shape[0]

            # Start the rollout from the current predictor state.
            scratch_params = self.scratch_params_list[predictor_idx]
            for layer_idx, (conv_state, ssm_state) in infer_params.key_value_memory_dict.items():
                scratch_conv, scratch_ssm = scratch_params.key_value_memory_dict[layer_idx]
                scratch_conv.copy_(conv_state)
                scratch_ssm.copy_(ssm_state)
            # A positive offset selects Mamba's single-token step.
            scratch_params.seqlen_offset = infer_params.seqlen_offset + x.shape[1]

            # Autoregressive rollout, one step at a time. The probabilistic Belady policy combines
            # the predicted probabilities P_j of the steps j = 0, 1, ... into the score of expert q
            # in layer p, averaged over the batch b:
            #   score[p, q] = sum_j(lambda^j * mean_b(P_j[b, p, q])) / sum_j(lambda^j)
            acc = None
            weight = 1.0
            weight_sum = 0.0
            nxt = out.unsqueeze(1)  # next input, (batch, 1, num_layer, num_expert)
            for _ in range(self.preds_times - 1):
                rolled = self.preprocess(nxt, predictor_idx, is_router_logits=False)
                o = predictor(rolled, inference_params=scratch_params)[:, -1]
                scratch_params.seqlen_offset += 1
                step_probs = torch.softmax(o.to(torch.float32), dim=-1).sum(dim=0) * weight
                acc = step_probs if acc is None else acc + step_probs
                weight_sum += weight
                weight *= self.cache_decay
                nxt = o.unsqueeze(1)

            cache_scores = acc / (batch * weight_sum)
        else:
            cache_scores = torch.softmax(prefetch_scores, dim=-1)

        self.cache_scores.copy_(cache_scores)

    def _allocate_states(self, batch_size: int) -> None:
        """Allocate the states and the scratch states of all predictors."""
        
        for predictor_idx, predictor in enumerate(self.predictor_list):
            infer_params = self.infer_params_list[predictor_idx]
            scratch_params = self.scratch_params_list[predictor_idx]
            infer_params.key_value_memory_dict.clear()
            scratch_params.key_value_memory_dict.clear()
            for layer_idx, block in enumerate(predictor.mamba_layers):
                infer_params.key_value_memory_dict[layer_idx] = \
                    block.mixer.allocate_inference_cache(batch_size, self.max_seqlen)
                scratch_params.key_value_memory_dict[layer_idx] = \
                    block.mixer.allocate_inference_cache(batch_size, self.max_seqlen)

    def _zero_states(self):
        """Clear the states and the scratch states of all predictors."""
        for params in (*self.infer_params_list, *self.scratch_params_list):
            params.seqlen_offset = 0
            for conv_state, ssm_state in params.key_value_memory_dict.values():
                conv_state.zero_()
                ssm_state.zero_()

    @torch.inference_mode()
    def predict(self, predictor_idx: int) -> bool:
        """Launch a prediction on the prediction stream, after the work on the current stream.

        The results are read with `join_preds_output`.

        Returns:
            Whether the prediction refreshes the cache scores, see `rollout_predictors`.
        """
        start_layer_id, end_layer_id = self.preds_range[predictor_idx]
        router_logits_chunk = self.router_logits_list[start_layer_id: end_layer_id]
        seqlen = router_logits_chunk[0].shape[1]
        infer_params = self.infer_params_list[predictor_idx]
        is_rollout = predictor_idx in self.rollout_predictors(self.step)

        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            self._predict_body(predictor_idx, torch.cat(router_logits_chunk, dim=-2), is_rollout)

        infer_params.seqlen_offset += seqlen
        if predictor_idx == self.num_predictors - 1:    # last prediction of the forward pass
            self.step += 1
        return is_rollout

    def join_preds_output(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Make the current stream wait for the prediction and return the output buffers.

        Returns:
            A tuple of device tensors with one row per layer covered by the predictor:

            prefetch_confidence: float32 (preds_num_layer, preds_topk).
            prefetch_indices: int64 (preds_num_layer, preds_topk), expert indices.
            cache_scores: float32 (preds_num_layer, num_experts), valid only if `predict` returned
                True.
            ranked_indices: int64 (preds_num_layer, num_ranks), expert indices, best first.
        """
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        return self.prefetch_confidence, self.prefetch_indices, self.cache_scores, self.ranked_indices

    @contextmanager
    def capture_mode(self, step: int):
        """Make the forward pass in this context behave like decode step `step`.

        The step selects the rollouts. A positive `seqlen_offset` makes Mamba run its single-token
        step, as in decoding. Both values are restored on exit.
        """
        saved = [params.seqlen_offset for params in self.infer_params_list]
        saved_step, self.step = self.step, step
        for params in self.infer_params_list:
            params.seqlen_offset = max(params.seqlen_offset, 1)
        try:
            yield
        finally:
            for params, offset in zip(self.infer_params_list, saved):
                params.seqlen_offset = offset
            self.step = saved_step

    def get_preds_range(self, layer_idx: int) -> Tuple[int, int]:
        """Return the layer range [start, end) of the predictor that covers the layer."""
        for r in self.preds_range:
            if layer_idx >= r[0] and layer_idx < r[1]:
                return r
        return (-1, -1)

    def reset(self, batch_size: int = 1):
        """Clear the predictor states for a new request."""

        self.batch_size = batch_size

        if self._state_batch_size != batch_size:
            self._state_batch_size = batch_size
            self._allocate_states(self._state_batch_size)

        self._zero_states()
        self.step = 0

        self.router_logits_list.clear()
