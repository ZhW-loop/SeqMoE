import torch

from seqmoe.inference.memory.tensor_layout import AddressInfo, ParamsInfo


def params(dtype=torch.bfloat16):
    return {"w1": torch.zeros(4, 6, dtype=dtype), "w2": torch.zeros(3, dtype=dtype)}


def test_params_info():
    info = ParamsInfo(params())

    assert len(info) == 2
    assert (info.numel, info.nbytes, info.dtype) == (27, 54, torch.bfloat16)
    assert (info[0].name, tuple(info[0].shape), info[0].nbytes) == ("w1", (4, 6), 48)
    assert info == ParamsInfo(params())
    assert info != ParamsInfo(params(torch.float32))


def test_address_info():
    pool = torch.arange(10)

    assert AddressInfo(pool).get().tolist() == list(range(10))
    assert AddressInfo(pool, 7).get().tolist() == [7, 8, 9]
    AddressInfo(pool, 2, 3).get().fill_(-1)     # a view, so writes go to the pool
    assert pool.tolist() == [0, 1, -1, -1, -1, 5, 6, 7, 8, 9]
