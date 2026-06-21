"""
data_utils.py — Dataset loading + non-IID partitioning for HA-SplitFed
Supports CIFAR-10, MNIST, SVHN with Dirichlet non-IID splits.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ── Per-dataset transforms ────────────────────────────────────────────────────

_CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR10_STD  = (0.2470, 0.2435, 0.2616)

def get_transform(dataset: str, train: bool = True):
    if dataset == "mnist":
        return transforms.Compose([
            transforms.Resize(32),                        # normalize to 32×32
            transforms.Grayscale(num_output_channels=3),  # 1ch → 3ch for unified stem
            transforms.ToTensor(),
            transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
        ])
    elif dataset == "cifar10":
        if train:
            return transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD)
            ])
        else:
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD)
            ])
    elif dataset == "svhn":
        return transforms.Compose([
            transforms.Resize(32),
            transforms.ToTensor(),
            transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
        ])
    raise ValueError(f"Unknown dataset: {dataset}")


# ── Raw dataset loader ────────────────────────────────────────────────────────

def load_raw_dataset(dataset: str, train: bool, data_dir: str):
    t = get_transform(dataset, train=train)
    if dataset == "mnist":
        return datasets.MNIST(data_dir, train=train, download=True, transform=t)
    elif dataset == "cifar10":
        return datasets.CIFAR10(data_dir, train=train, download=True, transform=t)
    elif dataset == "svhn":
        split = "train" if train else "test"
        return datasets.SVHN(data_dir, split=split, download=True, transform=t)
    raise ValueError(f"Unknown dataset: {dataset}")


# ── Non-IID Dirichlet partition ───────────────────────────────────────────────

def dirichlet_partition(dataset, num_clients: int,
                        alpha: float = 0.5, seed: int = 42) -> list:
    """
    Partition dataset indices using Dirichlet distribution.
    Lower alpha → more non-IID. alpha=100 ≈ IID.
    Returns list of index lists, one per client.
    """
    np.random.seed(seed)

    # Get targets regardless of dataset type
    if hasattr(dataset, "targets"):
        targets = np.array(dataset.targets)
    elif hasattr(dataset, "labels"):
        targets = np.array(dataset.labels)
    else:
        raise AttributeError("Dataset has no targets or labels attribute")

    num_classes = int(targets.max()) + 1
    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idx = np.where(targets == c)[0]
        np.random.shuffle(idx)
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        proportions = (proportions * len(idx)).astype(int)
        proportions[-1] = len(idx) - proportions[:-1].sum()  # fix rounding
        splits = np.split(idx, np.cumsum(proportions[:-1]))
        for i, s in enumerate(splits):
            client_indices[i].extend(s.tolist())

    return client_indices


# ── DataLoader builders ───────────────────────────────────────────────────────

def get_client_loader(dataset_name: str, client_id: int,
                      num_clients: int, alpha: float = 0.5,
                      batch_size: int = 32, data_dir: str = "./data") -> DataLoader:
    """
    Build a non-IID DataLoader for one client.
    Each client gets a different class distribution via Dirichlet.
    """
    ds = load_raw_dataset(dataset_name, train=True, data_dir=data_dir)
    all_indices = dirichlet_partition(ds, num_clients, alpha)
    subset = Subset(ds, all_indices[client_id])
    return DataLoader(subset, batch_size=batch_size,
                      shuffle=True, num_workers=0, pin_memory=False)


def get_test_loader(dataset_name: str, batch_size: int = 64,
                    data_dir: str = "./data") -> DataLoader:
    ds = load_raw_dataset(dataset_name, train=False, data_dir=data_dir)
    return DataLoader(ds, batch_size=batch_size,
                      shuffle=False, num_workers=0)
