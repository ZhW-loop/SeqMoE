"""A small offloading setup without a model: host pool, device cache, loaders and kernels."""
import pytest
import torch

LAYERS, EXPERTS, SLOTS, PREDS_TOPK = 4, 8, 12, 2


class OffloadingSetup:
    """The components that `MemoryManager` connects, driven layer by layer with chosen experts.

    The weights of an expert are filled with its global id + 1, so the content of a slot identifies the
    expert it holds. The prefetch worker is created but not started.
    """

    def __init__(self, layers=LAYERS, experts=EXPERTS, slots=SLOTS, preds_topk=PREDS_TOPK, shapes=((4, 8), (8,)),
                 resident=None):
        from seqmoe.inference.memory import (
            DeviceCacheOps, DeviceExpertCache, HostExpertContainer, MissLoader, PrefetchWorker, ResidentExpertParams)
        from seqmoe.inference.memory.tensor_layout import ParamsInfo

        self.layers, self.experts, self.slots, self.preds_topk = layers, experts, slots, preds_topk
        self.shapes = shapes
        experts_info = ParamsInfo(self.layer_params(0))
        expert_info = ParamsInfo({name: p[0] for name, p in self.layer_params(0).items()})

        self.host = HostExpertContainer(layers, experts, experts_info, expert_info)
        for layer in range(layers):
            self.host.add_3d_experts(layer, self.layer_params(layer))
        self.cache = DeviceExpertCache(layers, experts, slots, experts_info, expert_info)
        self.worker = PrefetchWorker(
            layers, experts, slots, preds_topk,
            host_expert_addrs=[a for layer in self.host.host_single_expert_addr for a in layer],
            device_slot_addrs=self.cache.device_single_expert_addr,
        )
        self.miss_loader = MissLoader(self.host, self.cache, experts, layers)
        self.resident = None
        if resident is not None:
            self.resident = ResidentExpertParams(layers, experts, slots, {"scale": resident[:experts]})
            for layer in range(layers):
                self.resident.add_3d_experts(layer, {"scale": resident[layer * experts:(layer + 1) * experts]})
        self.step_idx = torch.zeros(1, dtype=torch.int64, device="cuda")
        self.current_pos = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.ops = DeviceCacheOps(
            self.cache, self.worker, self.miss_loader.missed_expert_slot_n, self.step_idx, self.current_pos,
            recall_topks=range(2, 5), resident=self.resident)

    def layer_params(self, layer: int) -> dict:
        ids = torch.arange(self.experts) + layer * self.experts + 1
        return {
            f"w{i}": ids.view(-1, *[1] * len(shape)).expand(-1, *shape).float().contiguous()
            for i, shape in enumerate(self.shapes)
        }

    def run_layer(self, layer: int, active: list[int], predictions: list[list[int]] | None = None,
                  is_prefetch: bool = True) -> list[int]:
        """Run the offloading steps of one layer.

        Args:
            layer: The layer. Layer 0 starts a new forward pass.
            active: The experts selected by the router.
            predictions: The experts predicted for every layer, which makes this a trigger layer.
            is_prefetch: Whether the prefetching steps run.

        Returns:
            The slots of the active experts.
        """
        indices = torch.tensor(active, dtype=torch.int64, device="cuda")
        self.ops.before_load(layer, indices, is_prefetch)
        self.miss_loader.load(self.experts)
        if predictions is not None:
            preds = torch.tensor(predictions, dtype=torch.int64, device="cuda")
            confidence = torch.linspace(0.9, 0.1, preds.numel(), device="cuda").view(preds.shape).contiguous()
            self.ops.prefetch(layer, 0, self.layers, preds, confidence)
        self.ops.after_load(layer, predictions is not None, indices)
        return indices.tolist()

    def gid(self, layer: int, expert: int) -> int:
        return layer * self.experts + expert

    def slot_of(self, layer: int, expert: int) -> int:
        return self.cache.lookup_e2s[self.gid(layer, expert)].item()

    def state(self, slot: int) -> int:
        return self.cache.slots_state[slot].item()

    def content(self, slot: int) -> set[int]:
        """Return the global ids of the experts whose weights the slot contains."""
        values = torch.cat([a.get() for a in self.cache.get_single_expert_addr(slot)])
        return {int(v) - 1 for v in values.unique().tolist()}


@pytest.fixture
def make_setup():
    """Return the constructor of `OffloadingSetup` and stop the prefetch workers at the end."""
    setups = []

    def make(**kwargs) -> OffloadingSetup:
        setups.append(OffloadingSetup(**kwargs))
        return setups[-1]

    yield make
    for setup in setups:
        setup.worker.stop()


@pytest.fixture
def setup(make_setup) -> OffloadingSetup:
    return make_setup()
