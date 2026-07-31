import os
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np


_CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def default_num_workers() -> int:
    """
    انتخاب هوشمند num_workers:
    - Windows: برای جلوگیری از خطای multiprocessing بهتر است 0
    - Linux/Colab: 2 یا بیشتر (اینجا 2 گذاشتیم)
    """
    if os.name == "nt":  # Windows
        return 0
    return 2


def get_dataloaders(
    batch_size: int = 128,
    data_dir: str = "./data",
    num_workers: int | None = None,
):
    if num_workers is None:
        num_workers = default_num_workers()

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train
    )
    testset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test
    )

    pin = torch.cuda.is_available()

    trainloader = DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=(num_workers > 0),
    )
    testloader = DataLoader(
        testset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=(num_workers > 0),
    )

    return trainloader, testloader


def get_ranking_subset(
    samples_per_class: int = 50,
    batch_size: int | None = None,
    seed: int = 42,
    data_dir: str = "./data",
    num_workers: int | None = None,
):
    """
    زیرمجموعه کوچک برای Ranking:
    از هر کلاس samples_per_class نمونه انتخاب می‌شود.
    batch_size پیش‌فرض = کل subset (یک batch) تا سریع باشد.
    """
    if num_workers is None:
        num_workers = default_num_workers()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
    ])

    full_trainset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )

    rng = np.random.default_rng(seed)
    labels = np.array(full_trainset.targets)

    indices = []
    for class_id in range(10):
        class_indices = np.where(labels == class_id)[0]
        selected = rng.choice(class_indices, samples_per_class, replace=False)
        indices.extend(selected.tolist())

    subset = Subset(full_trainset, indices)

    if batch_size is None:
        batch_size = len(indices)

    pin = torch.cuda.is_available()

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=(num_workers > 0),
    )
    return loader
