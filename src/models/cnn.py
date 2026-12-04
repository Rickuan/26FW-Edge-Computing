"""Variant A CNN models (ReLU baseline and x^2 polynomial) with BN folding.

Conforms to BLUEPRINTv2.md Section 3.1:
  conv1: Conv2d(1, 4, kernel_size=7, stride=3, padding=0, bias=True) -> (4, 8, 8) -> flatten 256
  act1 : ReLU (ReluCNN) or x^2 (PolyCNN)
  fc1  : Linear(256, 64, bias=True)
  act2 : ReLU (ReluCNN) or x^2 (PolyCNN)
  fc2  : Linear(64, 26, bias=True)
"""

from __future__ import annotations

import torch
from torch import nn

CONTRACT_TENSOR_SPECS: dict[str, tuple[int, ...]] = {
    "conv1.weight": (4, 1, 7, 7),
    "conv1.bias": (4,),
    "fc1.weight": (64, 256),
    "fc1.bias": (64,),
    "fc2.weight": (26, 64),
    "fc2.bias": (26,),
}


class SquareAct(nn.Module):
    """Polynomial square activation f(x) = x^2 for CKKS-friendly inference."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x


class _BaseLetterCNN(nn.Module):
    """Shared Variant A architecture with optional training-time BatchNorm."""

    def __init__(self, activation_cls: type[nn.Module], use_bn: bool = True) -> None:
        super().__init__()
        self.use_bn = use_bn
        self.conv1 = nn.Conv2d(1, 4, kernel_size=7, stride=3, padding=0, bias=True)
        self.bn1 = nn.BatchNorm2d(4) if use_bn else nn.Identity()
        self.act1 = activation_cls()
        self.fc1 = nn.Linear(256, 64, bias=True)
        self.bn2 = nn.BatchNorm1d(64) if use_bn else nn.Identity()
        self.act2 = activation_cls()
        self.fc2 = nn.Linear(64, 26, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.bn2(x)
        x = self.act2(x)
        return self.fc2(x)


class ReluCNN(_BaseLetterCNN):
    """Plaintext baseline CNN with ReLU activations (M1)."""

    def __init__(self, use_bn: bool = True) -> None:
        super().__init__(activation_cls=nn.ReLU, use_bn=use_bn)


class PolyCNN(_BaseLetterCNN):
    """CKKS-friendly CNN with x^2 polynomial activations (M2 / M4)."""

    def __init__(self, use_bn: bool = True) -> None:
        super().__init__(activation_cls=SquareAct, use_bn=use_bn)


def _fold_conv_bn(
    conv: nn.Conv2d,
    bn: nn.BatchNorm2d,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold BatchNorm2d parameters into Conv2d weight and bias."""
    assert conv.bias is not None
    assert bn.running_mean is not None and bn.running_var is not None
    std = torch.sqrt(bn.running_var + bn.eps)
    scale = bn.weight / std
    folded_w = conv.weight * scale.view(-1, 1, 1, 1)
    folded_b = (conv.bias - bn.running_mean) * scale + bn.bias
    return folded_w.detach().clone(), folded_b.detach().clone()


def _fold_linear_bn(
    linear: nn.Linear,
    bn: nn.BatchNorm1d,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold BatchNorm1d parameters into Linear weight and bias."""
    assert linear.bias is not None
    assert bn.running_mean is not None and bn.running_var is not None
    std = torch.sqrt(bn.running_var + bn.eps)
    scale = bn.weight / std
    folded_w = linear.weight * scale.view(-1, 1)
    folded_b = (linear.bias - bn.running_mean) * scale + bn.bias
    return folded_w.detach().clone(), folded_b.detach().clone()


@torch.no_grad()
def fold_batchnorm(model: _BaseLetterCNN) -> _BaseLetterCNN:
    """Return an eval-mode model with use_bn=False and folded Conv/Linear weights."""
    was_training = model.training
    model.eval()

    folded = type(model)(use_bn=False)
    device = next(model.parameters()).device
    folded.to(device=device, dtype=torch.float32)

    if model.use_bn:
        assert isinstance(model.bn1, nn.BatchNorm2d)
        assert isinstance(model.bn2, nn.BatchNorm1d)
        c_w, c_b = _fold_conv_bn(model.conv1, model.bn1)
        f_w, f_b = _fold_linear_bn(model.fc1, model.bn2)
        folded.conv1.weight.copy_(c_w)
        folded.conv1.bias.copy_(c_b)
        folded.fc1.weight.copy_(f_w)
        folded.fc1.bias.copy_(f_b)
    else:
        folded.conv1.weight.copy_(model.conv1.weight)
        folded.conv1.bias.copy_(model.conv1.bias)
        folded.fc1.weight.copy_(model.fc1.weight)
        folded.fc1.bias.copy_(model.fc1.bias)

    folded.fc2.weight.copy_(model.fc2.weight)
    folded.fc2.bias.copy_(model.fc2.bias)
    folded.eval()

    if was_training:
        model.train()
    return folded
