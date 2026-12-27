import os
import threading
import torch
from pathlib import Path
from .tensor_layout import AddressInfo
from typing import List, Optional


class PrefetchWorker:
    """Prefetches experts on a background C++ thread that does not take the GIL.

    The worker (prefetch_worker.cpp) exchanges data with the kernels in device_expert_cache.cu
    through buffers in pinned host memory that is mapped into the device address space:

        gen_pos                       int32          GPU -> CPU   current position
        pause_for_miss                int32          GPU -> CPU   set while a demand load runs
        generated_prefetch_tasks      int32 [S, 4]   GPU -> CPU   one task record per slot
        generated_prefetch_tasks_seq  int32          GPU -> CPU   doorbell of the task records
        finished_prefetch_tasks       int32 [S]      CPU -> GPU   `ticket << 1 | dropped` per slot

    S is the number of slots. Each task carries a ticket, which is written last. A completion is
    accepted only if it carries the current ticket of its slot.

    The state of the protocol on the device side is also allocated here:

        prefetch_locked   the experts held by the last prefetch plan of each layer
        ticket_of_slot    the ticket each FETCH slot waits for
        next_ticket       the last ticket handed out
        pending_gid       the expert each FETCH slot is receiving
        pending_pos       the position at which that expert is needed
    """

    # Parameters of the prefetch scheduling (Algorithm 1): the initial value of B_avg, the average
    # number of expert transfers per layer, and the rate of the moving average that updates it.
    DEFAULT_BUDGET_INIT = 2.
    DEFAULT_BUDGET_EMA_ALPHA = 0.1

    # Interval at which an idle worker polls the doorbell.
    DEFAULT_POLL_US = 20.
    # Maximum time to wait for a demand load.
    DEFAULT_PAUSE_TIMEOUT_US = 2000.

    # Layout of a task record in int32 words. It must match the native code.
    TASK_WORDS = 4
    TASK_GID = 0          # global expert id, layer_idx * num_experts + expert_idx
    TASK_GEN_POS = 1      # deadline: (step_idx + 1) * layer_num + layer_idx
    TASK_CONF = 2         # predictor confidence, float32 bit-cast
    TASK_TICKET = 3       # written last

    # Each buffer starts on its own 64-byte cache line.
    CACHE_LINE_WORDS = 16

    # Compiled extension, shared by all instances.
    _NATIVE_LOCK = threading.Lock()
    _NATIVE_MODULE = None

    @classmethod
    def load_native_prefetch_worker(cls):
        """JIT-compile prefetch_worker.cpp, cached in TORCH_EXTENSIONS_DIR.

        Set SEQMOE_EXT_VERBOSE=1 to print the build log.
        """
        with cls._NATIVE_LOCK:
            if cls._NATIVE_MODULE is None:
                from torch.utils.cpp_extension import load
                cls._NATIVE_MODULE = load(
                    name='seqmoe_prefetch_worker',
                    sources=[str(Path(__file__).with_name('prefetch_worker.cpp'))],
                    extra_cflags=['-O3', '-std=c++17'],
                    with_cuda=True,
                    verbose=bool(os.environ.get('SEQMOE_EXT_VERBOSE')),
                )
        return cls._NATIVE_MODULE

    def __init__(
        self,
        layer_num: int,
        num_experts: int,
        num_slots: int,
        preds_topk: int,
        host_expert_addrs: List[List[AddressInfo]],
        device_slot_addrs: List[List[AddressInfo]],
        device: str = 'cuda:0',
        poll_us: float = DEFAULT_POLL_US,
        pause_timeout_us: float = DEFAULT_PAUSE_TIMEOUT_US,
        budget_init: float = DEFAULT_BUDGET_INIT,
        budget_ema_alpha: float = DEFAULT_BUDGET_EMA_ALPHA,
    ):
        """Allocate the shared buffers and create the worker, which `start` launches.

        Args:
            layer_num: Number of offloaded layers.
            num_experts: Number of experts per layer.
            num_slots: Number of slots in the device expert cache.
            preds_topk: Number of predicted experts per layer.
            host_expert_addrs: Host addresses of the parameters of each expert, by global id.
            device_slot_addrs: Device addresses of the parameters of each slot.
            device: Device of the slots.
            poll_us: Interval at which an idle worker polls for tasks, in microseconds.
            pause_timeout_us: Maximum time to wait for a demand load, in microseconds.
            budget_init: Initial estimate of the number of transfers per layer.
            budget_ema_alpha: Rate of the moving average that updates the estimate.
        """
        self.layer_num = layer_num
        self.num_experts = num_experts
        self.num_slots = num_slots
        self.preds_topk = preds_topk
        self.device = device
        self.poll_us = poll_us
        self.pause_timeout_us = pause_timeout_us
        self.budget_init = budget_init
        self.budget_ema_alpha = budget_ema_alpha

        torch_device = torch.device(device)
        assert torch_device.type == 'cuda', f'prefetch worker needs a cuda device, got {device}'
        device_index = torch_device.index
        if device_index is None:
            device_index = torch.cuda.current_device()

        # Memory region shared by the worker and the kernels.
        cache_line = self.CACHE_LINE_WORDS
        line = lambda words: -(-words // cache_line) * cache_line
        off_gen_pos = 0
        off_pause = cache_line
        off_seq = 2 * cache_line
        off_tasks = 3 * cache_line
        off_finished = line(off_tasks + num_slots * self.TASK_WORDS)
        n_words = line(off_finished + num_slots)

        self._region = torch.zeros((n_words,), dtype=torch.int32, device='cpu', pin_memory=True)

        self.region_device_ptr = self.get_region_device_ptr()

        self.gen_pos = self._region[off_gen_pos:off_gen_pos + 1]
        self.pause_for_miss = self._region[off_pause:off_pause + 1]
        self.generated_prefetch_tasks_seq = self._region[off_seq:off_seq + 1]
        self.generated_prefetch_tasks = \
            self._region[off_tasks:off_tasks + num_slots * self.TASK_WORDS].view(num_slots, self.TASK_WORDS)
        self.finished_prefetch_tasks = self._region[off_finished:off_finished + num_slots]

        # Device-side state of the protocol.
        self.prefetch_locked = torch.full(
            (layer_num, preds_topk), -1, dtype=torch.int32, device=device
        )
        self.ticket_of_slot = torch.zeros((num_slots,), dtype=torch.int32, device=device)
        self.next_ticket = torch.zeros((1,), dtype=torch.int32, device=device)
        self.pending_gid = torch.full((num_slots,), -1, dtype=torch.int32, device=device)
        self.pending_pos = torch.zeros((num_slots,), dtype=torch.int32, device=device)

        # Copy stream of the worker thread. The reference keeps the native handle valid.
        self.prefetch_stream = torch.cuda.Stream(self.device)
        assert self.prefetch_stream.device_index == device_index, (
            f'prefetch stream is on cuda:{self.prefetch_stream.device_index}, '
            f'worker on cuda:{device_index}'
        )

        native = self.load_native_prefetch_worker()
        for name in ('TASK_WORDS', 'TASK_GID', 'TASK_GEN_POS', 'TASK_CONF', 'TASK_TICKET'):
            if getattr(native, name) != getattr(self, name):
                raise RuntimeError(
                    f'prefetch_worker.cpp has {name}={getattr(native, name)}, '
                    f'python has {getattr(self, name)}'
                )

        self._impl = native.PrefetchWorkerNative(
            layer_num=layer_num,
            num_experts=num_experts,
            num_slots=num_slots,
            device_index=device_index,
            stream_handle=self.prefetch_stream.cuda_stream,
            poll_us=poll_us,
            pause_timeout_us=pause_timeout_us,
            budget_init=budget_init,
            budget_ema_alpha=budget_ema_alpha,
        )
        self._impl.bind_region(**self.mapped_host_ptrs())
        self._impl.bind_addresses(host_expert_addrs, device_slot_addrs)

    def get_region_device_ptr(self) -> int:
        """Return the device-visible address of the shared region, used by the kernels.

        With unified virtual addressing, pinned memory has the same address on the host and on the
        device. If the region is not mapped yet, `pinned_mapped` registers it first.
        """
        pinned_device_pointer = \
            self.load_native_prefetch_worker().pinned_device_pointer

        host_ptr = self._region.data_ptr()
        device_ptr = pinned_device_pointer(host_ptr)
        if device_ptr == host_ptr:
            return device_ptr

        self.pinned_mapped()
        device_ptr = pinned_device_pointer(host_ptr)
        assert device_ptr != 0, \
            'the prefetch region is not device-addressable even after cudaHostRegister'
        assert device_ptr == host_ptr, (
            f'the prefetch region is mapped at {device_ptr:#x} but lives at '
            f'{host_ptr:#x}; the worker and the kernels assume one address for both'
        )
        return device_ptr

    def pinned_mapped(self) -> bool:
        """Page-lock the region and map it into the device address space."""
        region = self._region
        cudart = torch.cuda.cudart()
        # The flags are cudaHostRegisterPortable | cudaHostRegisterMapped.
        status = cudart.cudaHostRegister(
            region.data_ptr(), region.numel() * region.element_size(), 0x01 | 0x02,
        )
        assert status == 0, (
            f'cudaHostRegister failed: {cudart.cudaGetErrorString(status)}'
        )
        return True

    def _buffers(self) -> dict:
        return {
            'gen_pos': self.gen_pos,
            'pause_for_miss': self.pause_for_miss,
            'tasks_seq': self.generated_prefetch_tasks_seq,
            'tasks': self.generated_prefetch_tasks,
            'finished': self.finished_prefetch_tasks,
        }

    def mapped_host_ptrs(self) -> dict:
        """Return the host addresses of the shared buffers, used by the worker thread."""
        return {name: view.data_ptr() for name, view in self._buffers().items()}

    def mapped_device_ptrs(self) -> dict:
        """Return the device addresses of the shared buffers, used by the kernels."""
        base = self._region.data_ptr()
        return {
            name: self.region_device_ptr + (view.data_ptr() - base)
            for name, view in self._buffers().items()
        }

    def start(self):
        """Start the worker thread."""
        self._impl.start()

    def stop(self, timeout: Optional[float] = 5.0):
        """Stop the worker thread, waiting at most `timeout` seconds, or forever if None."""
        self._impl.stop(-1. if timeout is None else float(timeout))

    def reset(self):
        """Clear both sides of the protocol. Requires a stopped worker and an idle device."""
        self._impl.reset()
        self._region.zero_()
        self.prefetch_locked.fill_(-1)
        self.ticket_of_slot.zero_()
        self.next_ticket.zero_()
        self.pending_gid.fill_(-1)
        self.pending_pos.zero_()

    def stats(self) -> dict:
        """Return the counters of the worker since the last reset."""
        return self._impl.stats()

    def raise_if_failed(self):
        """Raise the first error of the worker thread, if any."""
        self._impl.raise_if_failed()
