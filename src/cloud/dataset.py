"""EMNIST Letters data pipeline and fixed test subset exporter (Member A).

Conforms to BLUEPRINTv2.md Section 3.1:
- Dataset: torchvision.datasets.EMNIST(split="letters")
- Labels: 1..26 shifted by -1 to 0..25
- Orientation: transposed from EMNIST raw column-major layout to upright images
- Normalization: single-channel 1x28x28 float32 linearly scaled to [-1.0, 1.0]
- Shared test subset: fixed seed=42, 100 samples saved to data/test_subset_100.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

NUM_CLASSES = 26
DEFAULT_SEED = 42
DEFAULT_SUBSET_SIZE = 100
DEFAULT_DATA_DIR = Path("data")
DEFAULT_SUBSET_PATH = DEFAULT_DATA_DIR / "test_subset_100.pt"


def fix_emnist_orientation(tensor: torch.Tensor) -> torch.Tensor:
    """Fix EMNIST raw transposed layout so letters appear upright."""
    return tensor.transpose(-2, -1).contiguous()


def normalize_to_neg_one_one(tensor: torch.Tensor) -> torch.Tensor:
    """Linearly map pixel values from [0.0, 1.0] to [-1.0, 1.0]."""
    return tensor * 2.0 - 1.0


def shift_letter_label(label: int) -> int:
    """Shift EMNIST letters label from 1..26 to 0..25."""
    return int(label) - 1


def label_to_char(label: int) -> str:
    """Convert 0..25 class index to uppercase ASCII letter A..Z."""
    if not 0 <= label < NUM_CLASSES:
        raise ValueError(f"Label out of range [0, 25]: {label}")
    return chr(ord("A") + label)


def build_emnist_transform() -> transforms.Compose:
    """Build standard preprocessing transform for EMNIST Letters."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            fix_emnist_orientation,
            normalize_to_neg_one_one,
        ]
    )


def get_emnist_datasets(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    download: bool = True,
) -> tuple[Dataset, Dataset]:
    """Load EMNIST Letters train and test datasets with unified preprocessing."""
    root = Path(data_dir)
    transform = build_emnist_transform()
    train_ds = datasets.EMNIST(
        root=str(root),
        split="letters",
        train=True,
        download=download,
        transform=transform,
        target_transform=shift_letter_label,
    )
    test_ds = datasets.EMNIST(
        root=str(root),
        split="letters",
        train=False,
        download=download,
        transform=transform,
        target_transform=shift_letter_label,
    )
    return train_ds, test_ds


def get_emnist_dataloaders(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    batch_size: int = 128,
    num_workers: int = 0,
    download: bool = True,
    seed: int = DEFAULT_SEED,
) -> tuple[DataLoader, DataLoader]:
    """Create train and test DataLoaders for EMNIST Letters."""
    train_ds, test_ds = get_emnist_datasets(data_dir=data_dir, download=download)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, test_loader


def export_test_subset(
    test_dataset: Dataset,
    output_path: str | Path = DEFAULT_SUBSET_PATH,
    num_samples: int = DEFAULT_SUBSET_SIZE,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Sample a deterministic test subset and save it as a .pt dictionary."""
    total = len(test_dataset)
    if num_samples <= 0 or num_samples > total:
        raise ValueError(f"num_samples must be in [1, {total}], got {num_samples}")

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(total, generator=generator)[:num_samples].tolist()

    images_list = []
    labels_list = []
    for idx in indices:
        img, lbl = test_dataset[idx]
        images_list.append(img.to(dtype=torch.float32))
        labels_list.append(int(lbl))

    payload: dict[str, Any] = {
        "images": torch.stack(images_list, dim=0),
        "labels": torch.tensor(labels_list, dtype=torch.long),
        "indices": indices,
        "seed": seed,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    return payload


def load_test_subset(
    subset_path: str | Path = DEFAULT_SUBSET_PATH,
) -> dict[str, Any]:
    """Load the shared test subset .pt dictionary."""
    return torch.load(Path(subset_path), map_location="cpu", weights_only=True)


def render_ascii_image(image: torch.Tensor) -> str:
    """Render a 1x28x28 or 28x28 image in [-1, 1] as ASCII art for visual check."""
    img2d = image.squeeze(0) if image.ndim == 3 else image
    if img2d.ndim != 2:
        raise ValueError(f"Expected 2D or 3D image tensor, got shape {tuple(image.shape)}")
    ramp = " .:-=+*#%@"
    norm = ((img2d.clamp(-1.0, 1.0) + 1.0) * 0.5).tolist()
    lines = []
    for row in norm:
        chars = [ramp[min(int(val * len(ramp)), len(ramp) - 1)] for val in row]
        lines.append("".join(chars))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare EMNIST Letters dataset and export shared test subset."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_SUBSET_PATH)
    parser.add_argument("--num-samples", type=int, default=DEFAULT_SUBSET_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--preview", type=int, default=5)
    args = parser.parse_args()

    _, test_ds = get_emnist_datasets(data_dir=args.data_dir, download=True)
    payload = export_test_subset(
        test_dataset=test_ds,
        output_path=args.output,
        num_samples=args.num_samples,
        seed=args.seed,
    )
    images = payload["images"]
    labels = payload["labels"]
    print(
        f"Saved {len(labels)} samples to {args.output} | "
        f"shape={tuple(images.shape)} dtype={images.dtype} "
        f"range=[{images.min().item():.4f}, {images.max().item():.4f}] "
        f"labels=[{labels.min().item()}, {labels.max().item()}]"
    )
    for i in range(min(args.preview, len(labels))):
        lbl = int(labels[i].item())
        print(f"\n--- Sample #{i} (index={payload['indices'][i]}, label={lbl} -> '{label_to_char(lbl)}') ---")
        print(render_ascii_image(images[i]))


if __name__ == "__main__":
    main()
