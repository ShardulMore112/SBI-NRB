from __future__ import annotations

import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def loaders(data_dir: str, batch_size: int, workers: int, val_per_class: int, seed: int):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)])
    train = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform)
    test = datasets.CIFAR10(data_dir, train=False, download=True, transform=transform)
    rng, labels = np.random.default_rng(seed), np.asarray(train.targets)
    train_idx, val_idx = [], []
    for label in range(10):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        val_idx.extend(indices[:val_per_class])
        train_idx.extend(indices[val_per_class:])
    kwargs = {"batch_size": batch_size, "num_workers": workers, "pin_memory": True}
    return (DataLoader(Subset(train, train_idx), shuffle=True, **kwargs), DataLoader(Subset(train, val_idx), shuffle=False, **kwargs), DataLoader(test, shuffle=False, **kwargs), test.classes)
