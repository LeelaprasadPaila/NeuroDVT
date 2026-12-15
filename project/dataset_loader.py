from pathlib import Path
from typing import Tuple
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

BASE_DIR = Path(__file__).resolve().parent

DATASET_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    "svhn": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
}

CIFAR10_CLASSES = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck",
]


def get_dataloaders(
    dataset_name: str = "cifar10",
    batch_size: int = 64,
    image_size: int = 32,
    num_workers: int = 2,
    data_dir: str | Path | None = None,
) -> Tuple[DataLoader, DataLoader, int]:
    """Return train and validation DataLoaders and class count for the dataset."""
    dataset_key = dataset_name.lower()
    if dataset_key not in DATASET_STATS:
        raise ValueError(f"Dataset '{dataset_name}' not supported. Choose from: {list(DATASET_STATS.keys())}")

    mean, std = DATASET_STATS[dataset_key]
    root = str(Path(data_dir) if data_dir else BASE_DIR / "data")

    transform_train = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomCrop(image_size, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    transform_test = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    if dataset_key == "cifar10":
        train_dataset = datasets.CIFAR10(root=root, train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR10(root=root, train=False, download=True, transform=transform_test)
        num_classes = 10
    elif dataset_key == "cifar100":
        train_dataset = datasets.CIFAR100(root=root, train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR100(root=root, train=False, download=True, transform=transform_test)
        num_classes = 100
    else:
        train_dataset = datasets.SVHN(root=root, split="train", download=True, transform=transform_train)
        test_dataset = datasets.SVHN(root=root, split="test", download=True, transform=transform_test)
        num_classes = 10

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    return train_loader, test_loader, num_classes
