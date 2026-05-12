import argparse
from collections import Counter

import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import models

from busi_common import (
    BUSIDataset,
    INDEX_TO_LABEL,
    add_common_args,
    collect_images,
    eval_transforms,
    make_split,
)


def build_model() -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(model.fc.in_features, 3),
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained BUSI classifier.")
    add_common_args(parser)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = collect_images(args.data_dir)
    _, val_samples = make_split(samples, args.seed, args.val_size)

    model = build_model().to(device)
    checkpoint = torch.load(args.model_path, map_location=device)
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state)
    model.eval()

    loader = DataLoader(
        BUSIDataset(val_samples, eval_transforms(args.image_size)),
        batch_size=args.batch_size,
        shuffle=False,
    )
    y_true = []
    y_pred = []
    with torch.no_grad():
        for images, labels in loader:
            preds = model(images.to(device)).argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())

    correct = sum(int(actual == pred) for actual, pred in zip(y_true, y_pred))
    accuracy = correct / len(y_true)
    names = [INDEX_TO_LABEL[index] for index in range(3)]
    counts = Counter(y_true)

    print(f"Device: {device}")
    print(f"Model: {args.model_path}")
    print(f"Validation accuracy: {accuracy * 100:.2f}% ({correct}/{len(y_true)})")
    print("Class counts:", {INDEX_TO_LABEL[key]: value for key, value in sorted(counts.items())})
    print("Confusion matrix rows=true cols=pred:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1, 2]))
    print(classification_report(y_true, y_pred, target_names=names, digits=4))


if __name__ == "__main__":
    main()
