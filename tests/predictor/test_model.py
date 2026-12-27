import pytest
import torch
from mamba_ssm.utils.generation import InferenceParams

from seqmoe.predictor.forecasting.model import MambaModel

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("seed")]

LAYERS, EXPERTS = 2, 8


@pytest.fixture(params=[False, True], ids=["plain", "encoder_norm"])
def model(request) -> MambaModel:
    model = MambaModel(io_dim=LAYERS * EXPERTS, model_dim=256, mamba_layer_num=2, d_state=16,
                       encoder_norm=request.param)
    return model.cuda().eval()


@torch.no_grad()
def test_prediction_is_causal(model):
    x = torch.rand(2, 12, LAYERS, EXPERTS, device="cuda")
    changed = x.clone()
    changed[:, 8:] = 0
    out, changed_out = model(x), model(changed)

    assert out.shape == x.shape
    torch.testing.assert_close(out[:, :8], changed_out[:, :8])
    assert not torch.allclose(out[:, 8:], changed_out[:, 8:])


@torch.no_grad()
def test_stepwise_inference_matches_one_pass(model):
    x = torch.rand(1, 12, LAYERS, EXPERTS, device="cuda")
    params = InferenceParams(max_seqlen=16, max_batch_size=1)
    outputs = [model(x[:, :8], inference_params=params)]
    params.seqlen_offset = 8
    for i in range(8, 12):
        outputs.append(model(x[:, i:i + 1], inference_params=params))
        params.seqlen_offset += 1

    torch.testing.assert_close(torch.cat(outputs, dim=1), model(x), atol=1e-4, rtol=1e-3)
