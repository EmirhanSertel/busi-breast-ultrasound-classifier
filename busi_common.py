import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms


LABEL_TO_INDEX = {"benign": 0, "malignant": 1, "normal": 2}
INDEX_TO_LABEL = {value: key for key, value in LABEL_TO_INDEX.items()}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def default_data_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "emirkansertespit" / "Dataset_BUSI_with_GT"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def collect_images(data_dir: Path) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for label_name, label_index in LABEL_TO_INDEX.items():
        class_dir = data_dir / label_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")

        for image_path in sorted(class_dir.glob("*.png")):
            if "_mask" not in image_path.name:
                samples.append((image_path, label_index))

    if not samples:
        raise RuntimeError(f"No BUSI images found under: {data_dir}")
    return samples


def make_split(samples: list[tuple[Path, int]], seed: int, val_size: float):
    labels = [label for _, label in samples]
    return train_test_split(
        samples,
        test_size=val_size,
        stratify=labels,
        random_state=seed,
    )


def train_transforms(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomResizedCrop(image_size, scale=(0.78, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transforms(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class BUSIDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        return self.transform(image), label


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--model-path", type=Path, default=Path("models/busi_resnet18_best.pth"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.2)
    return parser
