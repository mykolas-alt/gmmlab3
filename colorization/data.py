from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from skimage.color import rgb2lab
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import STL10
from torchvision.transforms import Compose, Resize, ToTensor


def normalize_l(l_channel: np.ndarray) -> np.ndarray:
    return (l_channel / 50.0) - 1.0


def denormalize_l(l_channel: np.ndarray) -> np.ndarray:
    return (l_channel + 1.0) * 50.0


def normalize_ab(ab_channels: np.ndarray) -> np.ndarray:
    return ab_channels / 128.0


def denormalize_ab(ab_channels: np.ndarray) -> np.ndarray:
    return ab_channels * 128.0


class STL10LabDataset(Dataset):
    def __init__(self, root: str, split: str, image_size: int = 96) -> None:
        if split not in {"train", "test"}:
            raise ValueError("split must be either 'train' or 'test'")
        self.dataset = STL10(
            root=root,
            split=split,
            download=True,
            transform=Compose([Resize((image_size, image_size)), ToTensor()]),
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_tensor, _ = self.dataset[index]
        rgb_np = rgb_tensor.permute(1, 2, 0).numpy().astype(np.float32)
        lab = rgb2lab(rgb_np).astype(np.float32)

        l = normalize_l(lab[:, :, 0])[None, :, :]
        ab = normalize_ab(lab[:, :, 1:3]).transpose(2, 0, 1)
        return torch.from_numpy(l), torch.from_numpy(ab)


@dataclass
class LoaderConfig:
    root: str = "./data"
    image_size: int = 96
    batch_size: int = 64
    num_workers: int = 2


def create_dataloaders(config: LoaderConfig) -> tuple[DataLoader, DataLoader]:
    train_dataset = STL10LabDataset(config.root, split="train", image_size=config.image_size)
    test_dataset = STL10LabDataset(config.root, split="test", image_size=config.image_size)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader

