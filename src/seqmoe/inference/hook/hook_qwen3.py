import torch
from .hook import ModelHook
from ..memory import MemoryManager


class Qwen3RouterHook(ModelHook):
    """Router hook of Qwen3-MoE that makes the selected experts resident on the device."""

    def __init__(self, memory_manager: MemoryManager):
        self.memory_manager = memory_manager

    def pre_forward(self, module, *args, **kwargs):
        return super().pre_forward(module, *args, **kwargs)

    def post_forward(self, module, output):
        """Run the offloading steps between the router and the experts.

        All steps are queued on the current stream, except the predictor, which runs on its own
        stream. Nothing synchronizes with the host, so the hook can be captured into a CUDA graph.

        Returns:
            The router output, with `router_indices` mapped in place from expert ids to slot ids.
        """

        router_logits, router_scores, router_indices = output
        router_logits: torch.Tensor
        router_indices: torch.Tensor
        layer_idx = module._layer_idx



        # Step 0: on the last layer of a predictor's layer range, launch the predictor. It overlaps
        # steps 2-6 and is joined in step 7.
        predictor_container = self.memory_manager.predictor_container
        predictor_container.add_router_logits(router_logits)
        is_trigger, predictor_idx = predictor_container.check_trigger(layer_idx)

        if is_trigger:
            is_rollout = predictor_container.predict(predictor_idx)
            l, r = predictor_container.get_preds_range(layer_idx)



        # Step 1: collect the offloading components.
        ops = self.memory_manager.device_cache_ops
        cache = self.memory_manager.device_expert_cache
        miss_loader = self.memory_manager.miss_loader
        num_experts = self.memory_manager.num_experts
        is_prefetch = self.memory_manager.is_prefetch



        # Steps 2-6, one kernel:
        #   Step 2: advance the global clock, gen_pos = step_idx * layer_num + layer_idx.
        #   Step 3: settle the prefetches finished by the worker (only with prefetching).
        #   Step 4: look up the active experts; hold the hits and record the misses.
        #   Step 5: release prefetched experts that the router did not select (only with
        #           prefetching).
        #   Step 6: allocate a slot for every miss.
        ops.before_load(layer_idx, router_indices, is_prefetch)



        # Step 6, continued: load the misses on the current stream. The kernel reads the number of
        # misses from device memory; the argument is only their upper bound.
        miss_loader.load(miss_loader.num_experts)



        # Step 7: on a trigger layer, join the predictor and use its output.
        if is_trigger:
            prefetch_confidence, prefetch_indices, cache_scores, ranked_indices = \
                predictor_container.join_preds_output()
            # Compared with the router's selection in step 4 of the next forward pass.
            ops.record_preds(l, r, ranked_indices)

        # Update the eviction priorities if the predictor refreshed its cache scores.
        if is_trigger and is_rollout:
            cache.experts_priority[l * num_experts:r * num_experts].view(
                r - l, num_experts).copy_(cache_scores)

        # Prefetch the predicted experts.
        if is_trigger and is_prefetch:
            ops.prefetch(layer_idx, l, r, prefetch_indices, prefetch_confidence)



        # Steps 8-9, one kernel:
        #   Step 8: release the active experts, except those predicted for the next step.
        #   Step 9: map router_indices from expert ids to slot ids.
        ops.after_load(layer_idx, is_trigger, router_indices)

        return router_logits, router_scores, router_indices
