"""Demand loading of missed experts, as a single kernel on the compute stream.

The stream orders the slot allocation, the transfer and the experts computation, so the host never
waits for a load. The kernel reads the requests of a layer (the missed experts and their slots) from
a device buffer, so its launch arguments are fixed.

This module resolves and validates the copy layout. The kernel is in `miss_loader.cu`.
"""

import os
import threading
from pathlib import Path
from typing import List, Optional, Tuple

import torch

from .device_expert_cache import DeviceExpertCache
from .host_expert_container import HostExpertContainer


# Number of thread blocks per parameter bank.
DEFAULT_BLOCKS_PER_BANK = int(os.environ.get('SEQMOE_MISS_BLOCKS', '16'))


class MissLoader:
    """Copies missed experts from the host pool into their device slots."""

    # Compiled extension, shared by all instances.
    _NATIVE_LOCK = threading.Lock()
    _NATIVE_MODULE = None

    @classmethod
    def load_native_miss_loader(cls):
        """JIT-compile miss_loader.cu, cached in TORCH_EXTENSIONS_DIR.

        Set SEQMOE_EXT_VERBOSE=1 to print the build log.
        """
        with cls._NATIVE_LOCK:
            if cls._NATIVE_MODULE is None:
                from torch.utils.cpp_extension import load
                cls._NATIVE_MODULE = load(
                    name='seqmoe_miss_loader',
                    sources=[str(Path(__file__).with_name('miss_loader.cu'))],
                    extra_cflags=['-O3', '-std=c++17'],
                    extra_cuda_cflags=['-O3', '-std=c++17'],
                    with_cuda=True,
                    verbose=bool(os.environ.get('SEQMOE_EXT_VERBOSE')),
                )
        return cls._NATIVE_MODULE

    def __init__(
        self,
        host_expert_container: HostExpertContainer,
        device_expert_cache: DeviceExpertCache,
        num_experts: int,
        layer_num: int,
        device: str = 'cuda:0',
        blocks_per_bank: Optional[int] = None,
    ):
        self.host = host_expert_container
        self.cache = device_expert_cache
        self.num_experts = num_experts
        self.layer_num = layer_num
        self.device = device
        self.blocks_per_bank = (
            DEFAULT_BLOCKS_PER_BANK if blocks_per_bank is None else blocks_per_bank
        )

        torch_device = torch.device(device)
        assert torch_device.type == 'cuda', f'miss loader needs a cuda device, got {device}'
        self.device_index = (
            torch.cuda.current_device() if torch_device.index is None else torch_device.index
        )

        # Request buffer: num_experts global expert ids, num_experts slot ids and the count.
        self.missed_expert_slot_n = torch.full(
            (2 * self.num_experts + 1,), -1, dtype=torch.int32, device=self.device
        )

        self.banks = self._resolve_banks()
        self.bytes_per_request = sum(bank[2] for bank in self.banks)
        # Copy in units of 16 bytes if everything is aligned, otherwise in units of 4 bytes.
        self.vectorised = all(
            value % 16 == 0 for bank in self.banks for value in bank
        )

        self._impl = self.load_native_miss_loader().MissLoad(
            banks=self.banks,
            ids_ptr=self.missed_expert_slot_n.data_ptr(),
            # Capacity of the request buffer and offset of its slot ids.
            num_experts=self.num_experts,
            blocks_per_bank=self.blocks_per_bank,
            device_index=self.device_index,
            vectorised=self.vectorised,
        )

    def _resolve_banks(self) -> List[Tuple[int, int, int, int, int]]:
        """Derive the copy layout from the address lists of the host pool and the device cache.

        Returns:
            One bank per parameter, as (src, dst, nbytes, src_stride, dst_stride) in bytes.
        """
        host_0 = self.host.get_single_expert_addr(0, 0)
        host_1 = self.host.get_single_expert_addr(0, 1)
        dev_0 = self.cache.get_single_expert_addr(0)
        dev_1 = self.cache.get_single_expert_addr(1)
        assert len(host_0) == len(host_1) == len(dev_0) == len(dev_1), (
            f'host and device disagree on the parameter count: '
            f'{len(host_0)} vs {len(dev_0)}'
        )

        host_base_ptr = self.host.host_expert_pool_device_ptr
        n_src = self.layer_num * self.num_experts
        n_dst = self.cache.num_slots

        banks = []
        for i, (ha, hb, da, db) in enumerate(zip(host_0, host_1, dev_0, dev_1)):
            host_item = ha.ptr.element_size()
            dev_item = da.ptr.element_size()
            nbytes = ha.length * host_item
            assert da.length * dev_item == nbytes, (
                f'param {i}: a host entry is {nbytes} B, a device entry '
                f'{da.length * dev_item} B'
            )
            src_stride = (hb.offset - ha.offset) * host_item
            dst_stride = (db.offset - da.offset) * dev_item
            src_base = ha.offset * host_item
            dst_base = da.offset * dev_item

            # Check that the last entry ends within its pool.
            src_end = src_base + (n_src - 1) * src_stride + nbytes
            dst_end = dst_base + (n_dst - 1) * dst_stride + nbytes
            src_bytes = ha.ptr.numel() * host_item
            dst_bytes = da.ptr.numel() * dev_item
            assert src_stride > 0 and dst_stride > 0, (
                f'param {i}: non-positive stride (host {src_stride}, device {dst_stride})'
            )
            assert src_end <= src_bytes, (
                f'param {i}: the host plan runs to {src_end} B but the pool is '
                f'{src_bytes} B (base {src_base}, stride {src_stride}, {n_src} entries)'
            )
            assert dst_end <= dst_bytes, (
                f'param {i}: the device plan runs to {dst_end} B but the pool is '
                f'{dst_bytes} B (base {dst_base}, stride {dst_stride}, {n_dst} slots)'
            )

            banks.append((
                host_base_ptr + src_base,
                self.cache.device_expert_pool.data_ptr() + dst_base,
                nbytes,
                src_stride,
                dst_stride,
            ))
        return banks

    def load(self, n_missed: int):
        """Queue the loads requested in `missed_expert_slot_n` on the current stream.

        The requests must already be in the buffer, or queued before on the same stream.

        Args:
            n_missed: Upper bound on the number of requests, only checked against the capacity of
                the buffer. The kernel reads the actual number from the buffer.
        """
        assert n_missed <= self.num_experts, \
            f'{n_missed} misses, but the buffer holds {self.num_experts}'

        self._impl.launch()

    def reset(self):
        self.missed_expert_slot_n.fill_(-1)
