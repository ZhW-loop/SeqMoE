import torch
from typing import Dict, List


class TensorInfo:
    """Name, shape, dtype and size of a tensor."""

    def __init__(self, name: str, shape: torch.Size, dtype: torch.dtype):
        self.name = name
        self.shape = shape
        self.dtype = dtype
        self.numel = self.shape.numel()
        self.nbytes = self.numel * self.dtype.itemsize

    def __eq__(self, other):
        if not isinstance(other, TensorInfo): assert False
        return (
            self.name == other.name
            and self.shape == other.shape
            and self.dtype == other.dtype
            and self.numel == other.numel
            and self.nbytes == other.nbytes
        )

def get_params_info(params: Dict[str, torch.nn.Parameter | torch.Tensor]) -> List[TensorInfo]:
    """Describe each parameter of `params`, in order."""
    
    info_list = []
    for name, param in params.items():
        info_list.append(TensorInfo(name=name, shape=param.shape, dtype=param.dtype))
    return info_list


class ParamsInfo:
    """Layout of a group of parameters that share one dtype, with their total size."""

    def __init__(self, params: Dict[str, torch.nn.Parameter | torch.Tensor] | List[torch.nn.Parameter | torch.Tensor]):
        self.tensor_info_list = get_params_info(params)
        self.dtype = self.tensor_info_list[0].dtype
        self.numel = sum([item.numel for item in self.tensor_info_list])
        self.nbytes = sum([item.nbytes for item in self.tensor_info_list])
    
    def __eq__(self, other):
        if not isinstance(other, ParamsInfo): assert False
        return (
            self.tensor_info_list == other.tensor_info_list
            and self.dtype == other.dtype
            and self.numel == other.numel
            and self.nbytes == other.nbytes
        )
        
    def __len__(self):
        return len(self.tensor_info_list)

    def __getitem__(self, idx: int) -> TensorInfo:
        return self.tensor_info_list[idx]


class AddressInfo:
    """A range of elements in a 1-D tensor.

    `offset` and `length` are counted in elements and default to the whole tensor.
    """

    def __init__(self, ptr: torch.Tensor, offset: int = None, length: int = None) -> None:
        # assert ptr.dim() == 1
        self.ptr = ptr
        self.offset = offset if offset is not None else 0
        self.length = length if length is not None else ptr.shape[0] - self.offset
        # assert 0 <= self.offset and self.offset + self.length <= ptr.shape[0], \
        #     f"[{self.offset}, {self.offset + self.length}) out of range {ptr.shape[0]}"

    def get(self) -> torch.Tensor:
        """Return a view of the range."""
        p = self.ptr[self.offset : self.offset + self.length]
        # assert p.is_contiguous()
        return p
