from __future__ import annotations

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


DATASET_ROOT = 'data'
IMAGE_SIZE = 224
BATCH_SIZE = 128


def build_transforms():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def load_split_datasets():
    train_dataset = datasets.FashionMNIST(root=DATASET_ROOT, train=True, download=True, transform=build_transforms())
    test_dataset = datasets.FashionMNIST(root=DATASET_ROOT, train=False, download=True, transform=build_transforms())
    targets = np.array(train_dataset.targets)
    train_idx, val_idx = train_test_split(np.arange(len(train_dataset)), test_size=5000, stratify=targets, random_state=42)
    train_subset = Subset(train_dataset, train_idx)
    val_subset = Subset(train_dataset, val_idx)
    return train_subset, val_subset, test_dataset


def make_loaders():
    train_set, val_set, test_set = load_split_datasets()
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    train_loader, val_loader, test_loader = make_loaders()
    print(f'train_batches={len(train_loader)} val_batches={len(val_loader)} test_batches={len(test_loader)}')
