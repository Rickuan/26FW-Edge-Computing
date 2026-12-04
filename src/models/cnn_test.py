"""Unit tests for src/models/cnn.py (Variant A CNNs and BN folding)."""

from __future__ import annotations

import pytest
import torch

from src.models.cnn import (
    CONTRACT_TENSOR_SPECS,
    PolyCNN,
    ReluCNN,
    SquareAct,
    fold_batchnorm,
)


def test_square_activation_exact() -> None:
    act = SquareAct()
    x = torch.tensor([-2.0, -0.5, 0.0, 1.5])
    assert torch.allclose(act(x), torch.tensor([4.0, 0.25, 0.0, 2.25]))


@pytest.mark.parametrize("model_cls", [ReluCNN, PolyCNN])
@pytest.mark.parametrize("use_bn", [True, False])
def test_forward_output_shape(model_cls: type, use_bn: bool) -> None:
    model = model_cls(use_bn=use_bn)
    x = torch.randn(8, 1, 28, 28)
    out = model(x)
    assert out.shape == (8, 26)


@pytest.mark.parametrize("model_cls", [ReluCNN, PolyCNN])
def test_fold_batchnorm_matches_eval_logits(model_cls: type) -> None:
    torch.manual_seed(42)
    model = model_cls(use_bn=True)
    model.train()

    # Populate non-trivial running_mean, running_var, weight, and bias
    for _ in range(5):
        _ = model(torch.randn(16, 1, 28, 28) * 0.5 + 0.2)
    with torch.no_grad():
        model.bn1.weight.uniform_(0.5, 1.5)
        model.bn1.bias.uniform_(-0.3, 0.3)
        model.bn2.weight.uniform_(0.5, 1.5)
        model.bn2.bias.uniform_(-0.3, 0.3)

    model.eval()
    folded = fold_batchnorm(model)

    x_test = torch.rand(12, 1, 28, 28) * 2.0 - 1.0
    with torch.no_grad():
        raw_logits = model(x_test)
        folded_logits = folded(x_test)

    max_diff = (raw_logits - folded_logits).abs().max().item()
    assert max_diff < 1e-5, f"BN folding mismatch: max_diff={max_diff}"
    assert not folded.use_bn


@pytest.mark.parametrize("model_cls", [ReluCNN, PolyCNN])
def test_folded_state_dict_matches_contract_keys(model_cls: type) -> None:
    model = model_cls(use_bn=True)
    folded = fold_batchnorm(model)
    sd = folded.state_dict()

    assert set(sd.keys()) == set(CONTRACT_TENSOR_SPECS.keys())
    for key, expected_shape in CONTRACT_TENSOR_SPECS.items():
        assert tuple(sd[key].shape) == expected_shape
        assert sd[key].dtype == torch.float32


def test_fold_batchnorm_preserves_model_without_bn() -> None:
    torch.manual_seed(7)
    model = PolyCNN(use_bn=False).eval()
    folded = fold_batchnorm(model)
    x = torch.rand(4, 1, 28, 28) * 2.0 - 1.0
    with torch.no_grad():
        assert torch.allclose(model(x), folded(x), atol=1e-6)
