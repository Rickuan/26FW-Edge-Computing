"""Unit tests for src/cloud/dataset.py."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.cloud.dataset import (
    DEFAULT_SUBSET_PATH,
    NUM_CLASSES,
    build_emnist_transform,
    export_test_subset,
    fix_emnist_orientation,
    label_to_char,
    load_test_subset,
    normalize_to_neg_one_one,
    render_ascii_image,
    shift_letter_label,
)


class _DummyDataset(Dataset):
    """Synthetic dataset mimicking transformed EMNIST samples."""

    def __init__(self, size: int = 200) -> None:
        self.size = size
        gen = torch.Generator().manual_seed(123)
        self.images = torch.rand((size, 1, 28, 28), generator=gen) * 2.0 - 1.0
        self.labels = torch.randint(0, NUM_CLASSES, (size,), generator=gen)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.images[index], int(self.labels[index].item())


def test_fix_emnist_orientation_transposes_hw() -> None:
    x = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
    y = fix_emnist_orientation(x)
    assert y.shape == (1, 3, 2)
    assert torch.equal(y, x.transpose(-2, -1))


def test_normalize_to_neg_one_one() -> None:
    x = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
    y = normalize_to_neg_one_one(x)
    assert torch.allclose(y, torch.tensor([-1.0, 0.0, 1.0]))


def test_shift_letter_label_and_char_mapping() -> None:
    assert shift_letter_label(1) == 0
    assert shift_letter_label(26) == 25
    assert label_to_char(0) == "A"
    assert label_to_char(25) == "Z"
    with pytest.raises(ValueError):
        label_to_char(26)


def test_build_emnist_transform_on_pil_image() -> None:
    pil_img = Image.new("L", (28, 28), color=0)
    pil_img.putpixel((5, 2), 255)  # x=5, y=2 -> tensor[0, 2, 5] -> transposed[0, 5, 2]
    t = build_emnist_transform()(pil_img)
    assert t.shape == (1, 28, 28)
    assert t.dtype == torch.float32
    assert t.min().item() == pytest.approx(-1.0)
    assert t.max().item() == pytest.approx(1.0)
    assert t[0, 5, 2].item() == pytest.approx(1.0)
    assert t[0, 2, 5].item() == pytest.approx(-1.0)


def test_export_and_load_test_subset_is_deterministic(tmp_path: Path) -> None:
    ds = _DummyDataset(size=200)
    out1 = tmp_path / "subset1.pt"
    out2 = tmp_path / "subset2.pt"

    p1 = export_test_subset(ds, output_path=out1, num_samples=100, seed=42)
    p2 = export_test_subset(ds, output_path=out2, num_samples=100, seed=42)
    loaded = load_test_subset(out1)

    assert p1["images"].shape == (100, 1, 28, 28)
    assert p1["images"].dtype == torch.float32
    assert p1["labels"].shape == (100,)
    assert p1["labels"].dtype == torch.long
    assert p1["seed"] == 42
    assert len(p1["indices"]) == 100
    assert len(set(p1["indices"])) == 100

    assert p1["indices"] == p2["indices"]
    assert torch.equal(p1["images"], p2["images"])
    assert torch.equal(p1["labels"], p2["labels"])
    assert torch.equal(loaded["images"], p1["images"])
    assert torch.equal(loaded["labels"], p1["labels"])


def test_export_test_subset_rejects_invalid_size(tmp_path: Path) -> None:
    ds = _DummyDataset(size=10)
    with pytest.raises(ValueError):
        export_test_subset(ds, output_path=tmp_path / "bad.pt", num_samples=11)
    with pytest.raises(ValueError):
        export_test_subset(ds, output_path=tmp_path / "bad.pt", num_samples=0)


def test_render_ascii_image_dimensions() -> None:
    img = torch.zeros((1, 28, 28), dtype=torch.float32)
    ascii_art = render_ascii_image(img)
    lines = ascii_art.splitlines()
    assert len(lines) == 28
    assert all(len(line) == 28 for line in lines)


@pytest.mark.skipif(
    not DEFAULT_SUBSET_PATH.exists(),
    reason="data/test_subset_100.pt not generated yet",
)
def test_exported_shared_subset_contract() -> None:
    payload = load_test_subset(DEFAULT_SUBSET_PATH)
    images = payload["images"]
    labels = payload["labels"]
    assert images.shape == (100, 1, 28, 28)
    assert images.dtype == torch.float32
    assert images.min().item() >= -1.0 - 1e-6
    assert images.max().item() <= 1.0 + 1e-6
    assert labels.shape == (100,)
    assert labels.min().item() >= 0
    assert labels.max().item() <= 25
    assert payload["seed"] == 42
