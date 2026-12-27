import os
import threading
import torch
from pathlib import Path
from .tensor_layout import ParamsInfo, AddressInfo
from typing import List, Dict


class HostExpertContainer:
    """Pinned host memory pool that holds the weights of all offloaded experts.

    The pool is parameter-major: the values of one parameter are contiguous over all experts, in
    the order of their global ids, layer_idx * num_experts + expert_idx.
    """

    # Compiled extension, shared by all instances.
    _NATIVE_LOCK = threading.Lock()
    _NATIVE_MODULE = None

    @classmethod
    def load_native_expert_container(cls):
        """JIT-compile host_expert_container.cpp, cached in TORCH_EXTENSIONS_DIR.

        Set SEQMOE_EXT_VERBOSE=1 to print the build log.
        """
        with cls._NATIVE_LOCK:
            if cls._NATIVE_MODULE is None:
                from torch.utils.cpp_extension import load
                cls._NATIVE_MODULE = load(
                    name='seqmoe_host_expert_container',
                    sources=[str(Path(__file__).with_name('host_expert_container.cpp'))],
                    extra_cflags=['-O3', '-std=c++17'],
                    with_cuda=True,
                    verbose=bool(os.environ.get('SEQMOE_EXT_VERBOSE')),
                )
        return cls._NATIVE_MODULE

    def __init__(
        self, 
        layer_num: int, 
        num_experts: int, 
        _3d_experts_params_info: ParamsInfo, 
        expert_params_info: ParamsInfo
    ):
        self.layer_num = layer_num
        self.num_experts = num_experts
        self._3d_experts_params_info = _3d_experts_params_info
        self.expert_params_info = expert_params_info

        assert len(self._3d_experts_params_info) == len(self.expert_params_info)
        self.nparams = len(self._3d_experts_params_info)
        self.dtype = self._3d_experts_params_info.dtype
        
        for i in range(len(self._3d_experts_params_info)):
            info_3d, info_e = self._3d_experts_params_info[i], self.expert_params_info[i]
            assert info_3d.dtype == info_e.dtype and self.num_experts * info_e.numel == info_3d.numel
            assert tuple(info_3d.shape) == (self.num_experts, *info_e.shape)

        self.host_expert_pool = torch.zeros(
            (self.layer_num * self._3d_experts_params_info.numel), 
            dtype=self.dtype, 
            device='cpu', 
            pin_memory=True
        )
        
        self.host_expert_pool_device_ptr = self.get_host_pool_device_ptr()

        self.host_3d_experts_addr = [
            self._get_3d_experts_addr(layer_idx)
            for layer_idx in range(self.layer_num)
        ]
        
        self.host_single_expert_addr = [
            [
                self._get_single_expert_addr(layer_idx, expert_idx)
                for expert_idx in range(self.num_experts)
            ]
            for layer_idx in range(self.layer_num)
        ]
    
    def get_3d_experts_addr(self, layer_idx: int) -> List[AddressInfo]:
        """Return the address of each parameter for all experts of a layer."""
        return self.host_3d_experts_addr[layer_idx]
    
    def get_single_expert_addr(self, layer_idx: int, expert_idx: int) -> List[AddressInfo]:
        """Return the address of each parameter for a single expert."""
        return self.host_single_expert_addr[layer_idx][expert_idx]
    
    def _get_3d_experts_addr(self, layer_idx: int) -> List[AddressInfo]:
        addr_list = []
        base = 0
        for i in range(self.nparams):
            numel = self._3d_experts_params_info[i].numel
            addr_list.append(AddressInfo(
                self.host_expert_pool, 
                base + numel * layer_idx, 
                numel,
            ))
            base += numel * self.layer_num
        return addr_list
    
    def _get_single_expert_addr(self, layer_idx: int, expert_idx: int) -> List[AddressInfo]:
        addr_list = []
        base = 0
        _expert_id = layer_idx * self.num_experts + expert_idx
        for i in range(self.nparams):
            numel = self.expert_params_info[i].numel
            addr_list.append(AddressInfo(
                self.host_expert_pool,
                base + _expert_id * numel,
                numel,
            ))
            base += numel * self.layer_num * self.num_experts
        return addr_list
    
    def get_host_pool_device_ptr(self) -> int:
        """Return the device-visible address of the host pool, used by the miss loader.

        With unified virtual addressing, pinned memory has the same address on the host and on the
        device. If the pool is not mapped yet, `pinned_mapped` registers it first.
        """
        pinned_device_pointer = \
            self.load_native_expert_container().pinned_device_pointer

        host_ptr = self.host_expert_pool.data_ptr()
        device_ptr = pinned_device_pointer(host_ptr)
        if device_ptr == host_ptr:
            return device_ptr

        self.pinned_mapped()
        device_ptr = pinned_device_pointer(host_ptr)
        assert device_ptr != 0, \
            'the host expert pool is not device-addressable even after cudaHostRegister'
        assert device_ptr == host_ptr, (
            f'the host expert pool is mapped at {device_ptr:#x} but lives at '
            f'{host_ptr:#x}; the load kernel assumes one address for both'
        )
        return device_ptr

    def pinned_mapped(self) -> bool:
        """Page-lock the pool and map it into the device address space."""
        pool = self.host_expert_pool
        cudart = torch.cuda.cudart()
        # The flags are cudaHostRegisterPortable | cudaHostRegisterMapped.
        status = cudart.cudaHostRegister(
            pool.data_ptr(), pool.numel() * pool.element_size(), 0x01 | 0x02,
        )
        assert status == 0, (
            f'cudaHostRegister failed: {cudart.cudaGetErrorString(status)}'
        )
        return True

    def add_3d_experts(self, layer_idx: int, params: Dict[str, torch.nn.Parameter]):
        """Copy the expert parameters of one layer into the pool."""
        addr_list = self.get_3d_experts_addr(layer_idx)
        for i, addr in enumerate(addr_list):
            info = self._3d_experts_params_info[i]
            src = params[info.name].data
            assert src.shape == info.shape and src.dtype == info.dtype
            addr.get().copy_(AddressInfo(src.view(-1)).get())
    
    def reset(self):
        pass

            
class RefExpertContainer:
    """Parameter handles of the experts modules, which are views of the device slot pool.

    All layers share the same pool, so their experts modules index it by slot id.
    """

    def __init__(
        self, 
        layer_num: int, 
        num_experts: int, 
        _3d_experts_params_info: ParamsInfo, 
        expert_params_info: ParamsInfo, 
        device: str = 'cuda:0'
    ):
        self.layer_num = layer_num
        self.num_experts = num_experts
        self._3d_experts_params_info = _3d_experts_params_info
        self.expert_params_info = expert_params_info
        
        self.nparams = len(self._3d_experts_params_info)
        self.dtype = self._3d_experts_params_info.dtype
        self.device = device
        
        self.ref_expert_handles: List[List[torch.Tensor]] = [
            [torch.empty(0, dtype=self.dtype, device=self.device)
            for _ in range(self.nparams)] for _ in range(self.layer_num)
        ]
        
    def get_3d_experts_ref(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        """Return the handles of a layer by parameter name."""
        ref = {}
        for i in range(self.nparams):
            name = self._3d_experts_params_info[i].name
            ref[name] = self.ref_expert_handles[layer_idx][i]
        return ref
    
    def set_3d_experts_ref(self, device_expert_pool: torch.Tensor, num_slots: int):
        """Point the handles of every layer to the device slot pool."""
        assert device_expert_pool.device == torch.device(self.device)
        assert device_expert_pool.dtype == self.dtype
        assert device_expert_pool.dim() == 1 and device_expert_pool.is_contiguous()
        assert device_expert_pool.shape[0] == self.expert_params_info.numel * num_slots
        
        self.num_slots = num_slots
        base = 0
        for i in range(self.nparams):
            info = self.expert_params_info[i]
            numel = info.numel
            block = device_expert_pool[base : base + numel * num_slots]
            view = block.view(num_slots, *info.shape)      # e.g. (num_slots, 2I, H) or (num_slots, H, I)
            for layer_idx in range(self.layer_num):
                self.ref_expert_handles[layer_idx][i].set_(view)
            base += info.numel * num_slots

    def reset(self):
        pass
