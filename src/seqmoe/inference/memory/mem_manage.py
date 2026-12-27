import torch
from .tensor_layout import ParamsInfo

from .host_expert_container import HostExpertContainer, RefExpertContainer
from .device_expert_cache import DeviceExpertCache, DeviceCacheOps, ResidentExpertParams
from .predictor_container import PredictorContainer
from .prefetch_worker import PrefetchWorker
from .miss_loader import MissLoader
from ..kernel.register_mxfp4_experts import Mxfp4SplitKExperts
from transformers.modeling_utils import PreTrainedModel
from ...utils.module_utils import (
    get_target_sub_modules, get_module_parameters, update_module_parameters
)
from ...utils.model_config import MODEL_CONFIG
from typing import Dict, Callable, Optional, List
from tqdm import tqdm

class MemoryManager:
    """Owns the offloading state of a model and connects its components.

    The constructor moves the expert weights to a host memory pool and points the parameters of the
    experts modules to the slot pool of the device expert cache. It also creates the predictors, the
    prefetch worker, the miss loader and the offloading kernels.

    Args:
        model_name: Key of the model in `MODEL_CONFIG`.
        model: The model, loaded on the CPU. Its experts modules are modified in place.
        num_slots: Capacity of the device expert cache, in experts.
        predictor_file_list: Predictor checkpoints, which together must cover every offloaded layer.
        preds_topk: Number of experts per layer to prefetch at each prediction.
        preds_times: Number of decode steps to forecast for the cache scores.
        device: Device of the expert cache.
        stream: Compute stream. Defaults to the current stream of the device.
        start_layer_idx: First offloaded layer. Defaults to 0.
        end_layer_idx: End of the offloaded layers, exclusive. Defaults to the number of layers.
        is_prefetch: Whether to prefetch the predicted experts.
        predictor_dtype: Precision the predictors run in.
        is_interval_rollout: Whether to refresh the cache scores at intervals instead of at every
            decode step.
    """

    # The predictor recall is reported for the top-k to the top-(k + RECALL_EXTRA_TOPK) predictions,
    # where k is the number of experts the router selects per token.
    RECALL_EXTRA_TOPK = 8

    def __init__(
        self, 
        model_name: str,
        model: PreTrainedModel,
        num_slots: int,
        
        predictor_file_list: List[str],
        preds_topk: int,
        preds_times: int,
        
        device: str = 'cuda:0',
        stream: Optional[torch.cuda.Stream] = None,
        start_layer_idx = None,
        end_layer_idx = None,
        is_prefetch: bool = True,
        predictor_dtype: torch.dtype = torch.bfloat16,
        is_interval_rollout: bool = True,

    ):
        self.model_name = model_name
        self.num_slots = num_slots
        self.device = device
        self.stream = stream if stream is not None else torch.cuda.current_stream(self.device)
        
        self.predictor_file_list = predictor_file_list
        self.preds_topk = preds_topk
        self.preds_times = preds_times
        self.is_prefetch = is_prefetch
        
        self.model_config = MODEL_CONFIG[self.model_name]
        
        self.start_layer_idx = start_layer_idx if start_layer_idx is not None else 0
        self.end_layer_idx = end_layer_idx if end_layer_idx is not None else self.model_config['layer_num']

        self.layer_num = self.end_layer_idx - self.start_layer_idx
        self.num_experts = self.model_config['num_experts']  
        self.num_select_experts = self.model_config['num_select_experts']
        self.recall_topks = range(
            self.num_select_experts,
            min(self.num_select_experts + self.RECALL_EXTRA_TOPK, self.num_experts) + 1,
        )
        
        target_3d_experts_module: torch.nn.Module = self.model_config['_3d_experts_module']
        target_router_module: torch.nn.Module = self.model_config['router_module']
        
        _3d_experts_modules: Dict[str, torch.nn.Module] = get_target_sub_modules(model, prefix_name=self.model_name, target_sub_module=target_3d_experts_module)
        router_modules: Dict[str, torch.nn.Module] = get_target_sub_modules(model, prefix_name=self.model_name, target_sub_module=target_router_module)
        
        idx_parser: Callable = self.model_config['idx_parser']
        
        first_3d_experts_module = list(_3d_experts_modules.values())[0]
        self._to_kernel_layout(first_3d_experts_module)
        first_3d_experts_params = get_module_parameters(first_3d_experts_module)

        skip_offload_params = self.model_config['skip_offload_params']
        missing = [name for name in skip_offload_params if name not in first_3d_experts_params]
        if missing: raise ValueError(f'skip_offload_params not found: {missing}')
        offload_3d_experts_params = {
            name: p for name, p in first_3d_experts_params.items() if name not in skip_offload_params
        }
        offload_dtypes = {p.dtype for p in offload_3d_experts_params.values()}
        if len(offload_dtypes) != 1: raise ValueError(f'offloaded expert params have mixed dtypes: {offload_dtypes}')
        
        self._3d_experts_params_info = ParamsInfo(offload_3d_experts_params)
        self.expert_params_info = ParamsInfo({f'{name}.single': p[0, ...] for name, p in offload_3d_experts_params.items()})
        
        self.host_expert_container = HostExpertContainer(
            self.layer_num, self.num_experts, self._3d_experts_params_info, self.expert_params_info
        )
        
        self.ref_expert_container = RefExpertContainer(
            self.layer_num, self.num_experts, self._3d_experts_params_info, self.expert_params_info, self.device
        )
        
        self.device_expert_cache = DeviceExpertCache(
            self.layer_num, self.num_experts, self.num_slots, self._3d_experts_params_info, self.expert_params_info, self.device
        )

        self.ref_expert_container.set_3d_experts_ref(
            self.device_expert_cache.device_expert_pool, self.num_slots
        )

        self.resident_expert_params = ResidentExpertParams(
            self.layer_num, self.num_experts, self.num_slots,
            {name: first_3d_experts_params[name] for name in skip_offload_params},
            self.device,
            slot_copy=self.model_config['resident_params_slot_copy'],
        )

        for name, module in tqdm(_3d_experts_modules.items(), desc='Offloading to Host and Update Ref Experts', total=len(_3d_experts_modules)):
            layer_idx, expert_idx = idx_parser(name)
            assert expert_idx is None
            if layer_idx < self.start_layer_idx or layer_idx >= self.end_layer_idx: continue
            layer_idx = layer_idx - self.start_layer_idx
            self._to_kernel_layout(module)
            params = get_module_parameters(module)
            self.host_expert_container.add_3d_experts(layer_idx, params)
            self.resident_expert_params.add_3d_experts(layer_idx, params)
            update_module_parameters(module, {
                **self.ref_expert_container.get_3d_experts_ref(layer_idx),
                **self.resident_expert_params.get_module_views(),
            })
            if not self.resident_expert_params.slot_copy:
                module.slot_to_expert = self.device_expert_cache.lookup_s2e
            module._layer_idx = layer_idx
            module.num_experts = self.num_slots
        
        for name, module in router_modules.items():
            layer_idx, expert_idx = idx_parser(name)
            assert expert_idx is None
            if layer_idx < self.start_layer_idx or layer_idx >= self.end_layer_idx: continue
            layer_idx = layer_idx - self.start_layer_idx
            module._layer_idx = layer_idx
        

        # The predictors run on their own stream, overlapping the offloading steps.
        self.prediction_stream = torch.cuda.Stream(self.device)
        self.predictor_container = PredictorContainer(
            self.model_name,
            self.layer_num, self.num_experts,
            self.predictor_file_list, self.preds_topk, self.preds_times,
            max(self.recall_topks),
            self.device,
            self.prediction_stream,
            dtype=predictor_dtype,
            is_interval_rollout=is_interval_rollout,
        )

        self.prefetch_worker = PrefetchWorker(
            layer_num=self.layer_num,
            num_experts=self.num_experts,
            num_slots=self.num_slots,
            preds_topk=self.preds_topk,
            # Indexed by global expert id, layer_idx * num_experts + expert_idx.
            host_expert_addrs=[
                addr_list
                for layer_addrs in self.host_expert_container.host_single_expert_addr
                for addr_list in layer_addrs
            ],
            device_slot_addrs=self.device_expert_cache.device_single_expert_addr,
            device=self.device,
        )

        # Global clock in device memory, advanced by the offloading kernels:
        #   step_idx     number of forward passes so far; the prefill is step 1
        #   current_pos  step_idx * layer_num + layer_idx
        self.step_idx = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.current_pos = torch.zeros((1,), dtype=torch.int32, device=self.device)

        self.miss_loader = MissLoader(
            host_expert_container=self.host_expert_container,
            device_expert_cache=self.device_expert_cache,
            num_experts=self.num_experts,
            layer_num=self.layer_num,
            device=self.device,
        )

        self.device_cache_ops = DeviceCacheOps(
            cache=self.device_expert_cache,
            prefetch_worker=self.prefetch_worker,
            miss_buffer=self.miss_loader.missed_expert_slot_n,
            step_idx=self.step_idx,
            current_pos=self.current_pos,
            recall_topks=self.recall_topks,
            device=self.device,
            resident=self.resident_expert_params,
        )

    def _to_kernel_layout(self, module: torch.nn.Module):
        """Convert an experts module to the weight layout of its kernel, if it needs another one.

        This is called layer by layer, so at most one converted layer exists outside the host pool.
        """
        if isinstance(module, Mxfp4SplitKExperts):
            module.to_splitk_layout(self.device)

    def check_errors(self):
        """Raise any error recorded by the prefetch worker or the kernels.

        Synchronizes the device.
        """
        self.prefetch_worker.raise_if_failed()
        self.device_expert_cache.check_errors()

    def reset(self, batch_size: int, check_errors: bool = True, soft: bool = False):
        """Reset the offloading state for a new request and restart the prefetch worker.

        Args:
            batch_size: Batch size of the request.
            check_errors: Whether to raise the errors recorded so far instead of discarding them.
            soft: Whether to keep the experts in the device cache. Must not be used after an
                interrupted run.
        """
        self.prefetch_worker.stop()
        # Wait for the queued device work before clearing its state.
        torch.cuda.synchronize(self.device)
        if check_errors:
            self.check_errors()
        self.prefetch_worker.reset()
        self.host_expert_container.reset()
        self.ref_expert_container.reset()
        self.device_expert_cache.reset(soft=soft)
        self.predictor_container.reset(batch_size)
        self.miss_loader.reset()
        self.device_cache_ops.reset()
        self.step_idx.zero_()
        self.current_pos.zero_()
        if self.is_prefetch:
            self.prefetch_worker.start()

    def close(self):
        """Stop the prefetch worker."""
        self.prefetch_worker.stop()
