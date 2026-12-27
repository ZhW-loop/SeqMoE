import os
import threading
import torch
from pathlib import Path
from .tensor_layout import ParamsInfo, AddressInfo
from typing import Dict, List, Optional, Sequence
from enum import IntEnum


class SLOT_STATE(IntEnum):
    """States of a slot in the device expert cache."""

    UNUSED = 0  # unbound, empty
    USED = 1    # bound, evictable
    FETCH = 2   # unbound, transfer in flight, not evictable
    COMPUTE = 3 # bound, held for computation, not evictable

SLOT_STATE_UNUSED = int(SLOT_STATE.UNUSED)
SLOT_STATE_USED = int(SLOT_STATE.USED)
SLOT_STATE_FETCH = int(SLOT_STATE.FETCH)
SLOT_STATE_COMPUTE = int(SLOT_STATE.COMPUTE)


class DeviceExpertCache:
    """Pool of expert slots on the device, with its lookup tables.

    Between two resets, the tables are modified only by work queued on the compute stream (see
    `DeviceCacheOps`).
    """

    # Sticky error flags, set by the kernels and read once per request.
    ERR_ALLOC_EXHAUSTED = 0     # no free slot for a miss or a prefetch
    ERR_UNBOUND_EXPERT = 1      # a routed expert is not in any slot
    N_ERR = 2

    def __init__(
        self,
        layer_num: int,
        num_experts: int,
        num_slots: int,
        _3d_experts_params_info: ParamsInfo,
        expert_params_info: ParamsInfo,
        device: str = 'cuda:0'
    ):
        self.layer_num = layer_num
        self.num_experts = num_experts
        self.num_slots = num_slots

        assert self.num_slots > self.num_experts and self.num_slots < self.layer_num * self.num_experts

        self._3d_experts_params_info = _3d_experts_params_info
        self.expert_params_info = expert_params_info

        self.nparams = len(self._3d_experts_params_info)
        self.dtype = self._3d_experts_params_info.dtype
        self.device = device

        self.device_expert_pool = torch.zeros(
            (self.num_slots * self.expert_params_info.numel),
            dtype=self.dtype,
            device=self.device
        )

        self.device_single_expert_addr = [
            self._get_single_expert_addr(slot_idx)
            for slot_idx in range(self.num_slots)
        ]

        # Global expert id (layer_idx * num_experts + expert_idx) -> slot, -1 if unbound.
        self.lookup_e2s = torch.full(
            (self.layer_num * self.num_experts,), -1, dtype=torch.int32, device=self.device
        )

        # Slot -> global expert id, -1 if unbound.
        self.lookup_s2e = torch.full(
            (self.num_slots,), -1, dtype=torch.int32, device=self.device
        )

        # SLOT_STATE of each slot.
        self.slots_state = torch.full(
            (self.num_slots,), SLOT_STATE_UNUSED, dtype=torch.int32, device=self.device
        )

        # Priority of each expert. The expert with the lowest one is evicted first.
        self.experts_priority = torch.zeros(
            (self.layer_num * self.num_experts,), dtype=torch.float32, device=self.device
        )

        self.err = torch.zeros((self.N_ERR,), dtype=torch.int32, device=self.device)

    def get_single_expert_addr(self, slot_idx: int) -> List[AddressInfo]:
        """Return the address of each parameter in a slot."""
        return self.device_single_expert_addr[slot_idx]

    def _get_single_expert_addr(self, slot_idx: int) -> List[AddressInfo]:
        addr_list = []
        base = 0
        for i in range(self.nparams):
            numel = self.expert_params_info[i].numel
            addr_list.append(AddressInfo(
                self.device_expert_pool,
                base + slot_idx * numel,
                numel,
            ))
            base += numel * self.num_slots
        return addr_list

    def reset(self, soft: bool = False):
        """Reset the cache. Requires an idle device.

        With `soft`, the cached experts and their priorities are kept: only the FETCH slots are
        freed and the COMPUTE slots released.
        """
        if soft:
            state = self.slots_state
            state.masked_fill_(state == SLOT_STATE_FETCH, SLOT_STATE_UNUSED)
            state.masked_fill_(state == SLOT_STATE_COMPUTE, SLOT_STATE_USED)
            self.err.zero_()
            return
        self.lookup_e2s.fill_(-1)
        self.lookup_s2e.fill_(-1)
        self.slots_state.fill_(SLOT_STATE_UNUSED)
        self.experts_priority.zero_()
        self.err.zero_()

    def check_errors(self):
        """Raise an error if a kernel has recorded one. Synchronizes the device."""
        flags = self.err.tolist()
        if flags[self.ERR_ALLOC_EXHAUSTED]:
            raise RuntimeError(
                'device expert cache: a miss or a prefetch found no slot to take -- every slot '
                'was in FETCH or COMPUTE'
            )
        if flags[self.ERR_UNBOUND_EXPERT]:
            raise RuntimeError(
                'device expert cache: the router selected an expert that no slot holds'
            )


class ResidentExpertParams:
    """Expert parameters that stay on the device instead of being offloaded.

    They are listed in `skip_offload_params` of `MODEL_CONFIG`, e.g. the scales of block-FP8
    checkpoints. Each parameter has up to two tables:

        master  [layer_num * num_experts, *shape]   values by global expert id
        slots   [num_slots, *shape]                 values by slot, for the bound experts

    With `slot_copy`, the experts module reads the slot table by slot id, like the weights, and
    step 9 copies the rows of the active experts from the master into their slots. Without it, there
    is no slot table: the experts module reads the master and maps slot ids to global expert ids
    with `DeviceExpertCache.lookup_s2e`.
    """

    def __init__(
        self,
        layer_num: int,
        num_experts: int,
        num_slots: int,
        params: Dict[str, torch.Tensor],
        device: str = 'cuda:0',
        slot_copy: bool = True,
    ):
        """Allocate the tables.

        Args:
            layer_num: Number of offloaded layers.
            num_experts: Number of experts per layer.
            num_slots: Number of slots in the device expert cache.
            params: The resident parameters of one experts module by name, each of shape
                [num_experts, *shape]. Only their shapes and dtypes are used.
            device: Device of the tables.
            slot_copy: Whether to maintain a slot table.
        """
        self.layer_num = layer_num
        self.num_experts = num_experts
        self.num_slots = num_slots
        self.slot_copy = slot_copy
        self.names = list(params)
        self.masters: List[torch.Tensor] = []
        self.slot_pools: List[torch.Tensor] = []
        for name, param in params.items():
            # Not an assert, which PYTHONOPTIMIZE=1 would disable.
            if param.dim() < 1 or param.shape[0] != num_experts:
                raise ValueError(
                    f'resident expert param {name} is {tuple(param.shape)}, expected '
                    f'[{num_experts}, ...]'
                )
            shape = tuple(param.shape[1:])
            self.masters.append(torch.zeros(
                (layer_num * num_experts, *shape), dtype=param.dtype, device=device))
            if self.slot_copy:
                self.slot_pools.append(torch.zeros(
                    (num_slots, *shape), dtype=param.dtype, device=device))

    def __len__(self):
        return len(self.names)

    def add_3d_experts(self, layer_idx: int, params: Dict[str, torch.Tensor]):
        """Copy the resident parameters of one layer into the master tables."""
        lo = layer_idx * self.num_experts
        for name, master in zip(self.names, self.masters):
            src = params[name].data
            if src.shape != (self.num_experts, *master.shape[1:]) or src.dtype != master.dtype:
                raise ValueError(
                    f'layer {layer_idx}: {name} is {tuple(src.shape)} {src.dtype}, expected '
                    f'{(self.num_experts, *master.shape[1:])} {master.dtype}'
                )
            master[lo:lo + self.num_experts].copy_(src)

    def get_module_views(self) -> Dict[str, torch.Tensor]:
        """Return, by parameter name, new views of the tables that the experts modules read."""
        tables = self.slot_pools if self.slot_copy else self.masters
        return {name: table.view(table.shape) for name, table in zip(self.names, tables)}

    def banks(self) -> List[tuple]:
        """Return the (master, slots) tables that step 9 has to copy. Empty without `slot_copy`."""
        return list(zip(self.masters, self.slot_pools))


class DeviceCacheOps:
    """Offloading steps of the router hook, grouped into three kernels (device_expert_cache.cu).

    Each call launches one kernel on the current stream without synchronizing with the host, so it
    can be captured into a CUDA graph.

        before_load
            Step 2  advance_clock      advance the global clock and publish gen_pos
            Step 3  settle_prefetch    bind the experts whose prefetch has finished
            Step 4  lookup             look up the active experts: hold the hits, list the misses
            Step 5  unpin_locked       release the predicted experts that were not selected
            Step 6  alloc_miss         bind a slot for each miss and set pause_for_miss
        prefetch
            Step 7  prefetch_kernel    hold the predicted experts or queue tasks to fetch them
        after_load
            Step 8  unpin_active       release the active experts and clear pause_for_miss
            Step 9  map_slots          map the router indices to slot ids and copy the resident
                                       parameters of the active experts

    Between before_load and the other two calls, `MissLoader.load` fills the slots bound in step 6.
    """

    # Layout of hit_stats: hits and lookups of the distinct active experts, by phase.
    STAT_PREFILL_HITS = 0
    STAT_PREFILL_LOOKUPS = 1
    STAT_DECODE_HITS = 2
    STAT_DECODE_LOOKUPS = 3
    N_STATS = 4

    # Compiled extension, shared by all instances.
    _NATIVE_LOCK = threading.Lock()
    _NATIVE_MODULE = None

    @classmethod
    def load_native_device_cache_ops(cls):
        """JIT-compile device_expert_cache.cu, cached in TORCH_EXTENSIONS_DIR.

        Set SEQMOE_EXT_VERBOSE=1 to print the build log.
        """
        with cls._NATIVE_LOCK:
            if cls._NATIVE_MODULE is None:
                from torch.utils.cpp_extension import load
                cls._NATIVE_MODULE = load(
                    name='seqmoe_device_expert_cache',
                    sources=[str(Path(__file__).with_name('device_expert_cache.cu'))],
                    extra_cflags=['-O3', '-std=c++17'],
                    extra_cuda_cflags=['-O3', '-std=c++17'],
                    with_cuda=True,
                    verbose=bool(os.environ.get('SEQMOE_EXT_VERBOSE')),
                )
        return cls._NATIVE_MODULE

    def __init__(
        self,
        cache: DeviceExpertCache,
        prefetch_worker,
        miss_buffer: torch.Tensor,
        step_idx: torch.Tensor,
        current_pos: torch.Tensor,
        recall_topks: Sequence[int],
        device: str = 'cuda:0',
        resident: Optional[ResidentExpertParams] = None,
    ):
        """Connect the kernels to the tables and buffers they work on.

        Args:
            cache: The device expert cache.
            prefetch_worker: The `PrefetchWorker` that executes the prefetch tasks.
            miss_buffer: The request buffer of the miss loader, `MissLoader.missed_expert_slot_n`.
            step_idx: Global clock, the number of forward passes so far.
            current_pos: Global clock, the current position in layers.
            recall_topks: The values of K for which the top-K predictor recall is reported.
            device: Device the kernels run on.
            resident: The expert parameters that are not offloaded, if any.
        """
        native = self.load_native_device_cache_ops()
        self._check_layout(native, prefetch_worker)

        self.cache = cache
        self.layer_num = cache.layer_num
        self.num_experts = cache.num_experts
        self.num_slots = cache.num_slots
        self.preds_topk = prefetch_worker.prefetch_locked.shape[1]

        torch_device = torch.device(device)
        self.device_index = (
            torch.cuda.current_device() if torch_device.index is None else torch_device.index
        )

        # Active experts of the current layer, written by step 4.
        self.active = torch.zeros((self.num_experts,), dtype=torch.int32, device=device)

        # Hit statistics, accumulated by step 4.
        self.hit_stats = torch.zeros((self.N_STATS,), dtype=torch.int64, device=device)

        # Predictor recall: the experts predicted for the next step of each layer, best first, and
        # how often the expert at each rank was active. Accumulated by step 4 during decoding only.
        self.recall_topks = list(recall_topks)
        self.num_ranks = max(self.recall_topks)
        self.ranked_preds = torch.full(
            (self.layer_num, self.num_ranks), -1, dtype=torch.int32, device=device
        )
        self.rank_hits = torch.zeros((self.num_ranks,), dtype=torch.int64, device=device)

        self._impl = native.DeviceCacheOps(
            tensors={
                'e2s': cache.lookup_e2s,
                's2e': cache.lookup_s2e,
                'slot_state': cache.slots_state,
                'priority': cache.experts_priority,
                'err': cache.err,
                'step_idx': step_idx,
                'current_pos': current_pos,
                'active': self.active,
                'hit_stats': self.hit_stats,
                'ranked_preds': self.ranked_preds,
                'rank_hits': self.rank_hits,
                'miss': miss_buffer,
                'prefetch_locked': prefetch_worker.prefetch_locked,
                'ticket_of_slot': prefetch_worker.ticket_of_slot,
                'next_ticket': prefetch_worker.next_ticket,
                'pending_gid': prefetch_worker.pending_gid,
                'pending_pos': prefetch_worker.pending_pos,
            },
            mapped=prefetch_worker.mapped_device_ptrs(),
            layer_num=self.layer_num,
            num_experts=self.num_experts,
            num_slots=self.num_slots,
            preds_topk=self.preds_topk,
            num_ranks=self.num_ranks,
            device_index=self.device_index,
            resident=resident.banks() if resident is not None else [],
        )

    @staticmethod
    def _check_layout(native, prefetch_worker):
        """Check that the constants compiled into the kernels match the Python ones."""
        expected = {
            'SLOT_STATE_UNUSED': SLOT_STATE_UNUSED,
            'SLOT_STATE_USED': SLOT_STATE_USED,
            'SLOT_STATE_FETCH': SLOT_STATE_FETCH,
            'SLOT_STATE_COMPUTE': SLOT_STATE_COMPUTE,
            'ERR_ALLOC_EXHAUSTED': DeviceExpertCache.ERR_ALLOC_EXHAUSTED,
            'ERR_UNBOUND_EXPERT': DeviceExpertCache.ERR_UNBOUND_EXPERT,
            'N_ERR': DeviceExpertCache.N_ERR,
            'STAT_PREFILL_HITS': DeviceCacheOps.STAT_PREFILL_HITS,
            'STAT_PREFILL_LOOKUPS': DeviceCacheOps.STAT_PREFILL_LOOKUPS,
            'STAT_DECODE_HITS': DeviceCacheOps.STAT_DECODE_HITS,
            'STAT_DECODE_LOOKUPS': DeviceCacheOps.STAT_DECODE_LOOKUPS,
            'N_STATS': DeviceCacheOps.N_STATS,
            'TASK_WORDS': prefetch_worker.TASK_WORDS,
            'TASK_GID': prefetch_worker.TASK_GID,
            'TASK_GEN_POS': prefetch_worker.TASK_GEN_POS,
            'TASK_CONF': prefetch_worker.TASK_CONF,
            'TASK_TICKET': prefetch_worker.TASK_TICKET,
        }
        for name, value in expected.items():
            if getattr(native, name) != value:
                raise RuntimeError(
                    f'device_expert_cache.cu has {name}={getattr(native, name)}, '
                    f'python has {value}'
                )

    def before_load(self, layer_idx: int, router_indices: torch.Tensor, is_prefetch: bool):
        """Run steps 2-6, up to the load of the misses.

        Without `is_prefetch`, steps 3 and 5 are skipped.
        """
        self._impl.before_load(layer_idx, router_indices, is_prefetch)

    def prefetch(self, layer_idx: int, lo: int, hi: int,
                 prefetch_indices: torch.Tensor, prefetch_confidence: torch.Tensor):
        """Run step 7: prefetch the experts predicted for the layers [lo, hi)."""
        self._impl.prefetch(layer_idx, lo, hi, prefetch_indices, prefetch_confidence)

    def record_preds(self, lo: int, hi: int, ranked_indices: torch.Tensor):
        """Store the ranked predictions of the layers [lo, hi) for the recall of their next step.

        This must run after step 4 of layer hi - 1, which still reads the previous predictions.
        """
        self.ranked_preds[lo:hi].copy_(ranked_indices)

    def after_load(self, layer_idx: int, is_trigger: bool, router_indices: torch.Tensor):
        """Run steps 8-9, after the load of the misses and the prefetch."""
        self._impl.after_load(layer_idx, is_trigger, router_indices)

    def hit_rates(self) -> dict:
        """Return the micro-averaged hit rates of prefill and decode since the last reset.

        A rate is None if there were no lookups. Synchronizes the device.
        """
        s = self.hit_stats.tolist()
        def rate(hits: int, lookups: int):
            return hits / lookups if lookups > 0 else None
        return {
            'prefill': rate(s[self.STAT_PREFILL_HITS], s[self.STAT_PREFILL_LOOKUPS]),
            'decode': rate(s[self.STAT_DECODE_HITS], s[self.STAT_DECODE_LOOKUPS]),
        }

    def decode_recall(self) -> Optional[Dict[int, float]]:
        """Return the micro-averaged recall of the predictors in decoding since the last reset.

        The top-K recall is the share of the active experts that were among the K experts ranked
        highest by the predictor. Synchronizes the device.

        Returns:
            A dict from K to the top-K recall, or None if there were no lookups.
        """
        lookups = int(self.hit_stats[self.STAT_DECODE_LOOKUPS])
        if lookups == 0:
            return None
        hits = self.rank_hits.cumsum(0).tolist()
        return {k: hits[k - 1] / lookups for k in self.recall_topks}

    def reset(self):
        """Clear the statistics for a new request."""
        self.active.zero_()
        self.hit_stats.zero_()
        self.ranked_preds.fill_(-1)
        self.rank_hits.zero_()
