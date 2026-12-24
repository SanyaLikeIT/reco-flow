"""Exercise real mixed-precision CUDA training and portable checkpoint loading."""

import numpy as np
import pytest
import torch

from recoflow.artifacts import load_model, save_model
from recoflow.models.sequential import NeuralRecommender, SequentialTransformer, seed_everything

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="Real CUDA device and CUDA PyTorch required"
    ),
]


@pytest.mark.parametrize("objective", ["causal", "masked"])
def test_cuda_amp_optimizer_and_checkpoint_round_trip(objective, tmp_path):
    seed_everything(42)
    parameters = {
        "n_items": 8,
        "item_domains": [0, 1, 1, 1, 1, 2, 2, 2, 2],
        "objective": objective,
        "max_length": 6,
        "dimension": 8,
        "heads": 2,
        "layers": 1,
        "dropout": 0.0,
    }
    model = NeuralRecommender(SequentialTransformer(**parameters), "cuda")
    optimizer = torch.optim.AdamW(model.network.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    tokens = torch.tensor([[1, 2, 9 if objective == "masked" else 3, 0, 0, 0]], device="cuda")
    before = model.network.item_embedding.weight.detach().clone()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = model.network(
            tokens, (torch.tensor([0], device="cuda"), torch.tensor([2], device="cuda"))
        )
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([4], device="cuda"))
    assert logits.is_cuda and logits.dtype == torch.float16 and torch.isfinite(loss)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.network.parameters()
        if parameter.grad is not None
    )
    scaler.step(optimizer)
    scaler.update()
    assert not torch.equal(before, model.network.item_embedding.weight)
    save_model(model, tmp_path, {"model": objective, "parameters": parameters})
    gpu = load_model(tmp_path, device="cuda")
    cpu = load_model(tmp_path)
    assert gpu.network.item_embedding.weight.device.type == "cuda"
    assert cpu.network.item_embedding.weight.device.type == "cpu"
    np.testing.assert_allclose(gpu.scores([1, 2]), cpu.scores([1, 2]), rtol=3e-4, atol=3e-4)
