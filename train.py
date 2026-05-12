import argparse
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models

from busi_common import (
    BUSIDataset,
    INDEX_TO_LABEL,
    add_common_args,
    collect_images,
    eval_transforms,
    make_split,
    seed_everything,
    train_transforms,
)


def build_model() -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(model.fc.in_features, 3),
    )
    return model


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    total = 0
    correct = 0
    class_total = Counter()
    class_correct = Counter()
    loss_total = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)

            total += labels.numel()
            correct += (preds == labels).sum().item()
            loss_total += loss.item() * labels.size(0)
            for label, pred in zip(labels.cpu().tolist(), preds.cpu().tolist()):
                class_total[label] += 1
                if label == pred:
                    class_correct[label] += 1

    accuracy = correct / total
    class_accuracy = {
        INDEX_TO_LABEL[label]: class_correct[label] / class_total[label]
        for label in sorted(class_total)
    }
    return loss_total / total, accuracy, class_accuracy


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a ResNet18 classifier on BUSI ultrasound images.")
    add_common_args(parser)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = collect_images(args.data_dir)
    train_samples, val_samples = make_split(samples, args.seed, args.val_size)
    train_counts = Counter(label for _, label in train_samples)
    class_weights = torch.tensor(
        [len(train_samples) / (3 * train_counts[index]) for index in range(3)],
        dtype=torch.float32,
        device=device,
    )
    sample_weights = [1.0 / train_counts[label] for _, label in train_samples]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        BUSIDataset(train_samples, train_transforms(args.image_size)),
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        BUSIDataset(val_samples, eval_transforms(args.image_size)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.04)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    best_epoch = 0
    args.model_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Dataset: {args.data_dir}")
    print(f"Images: total={len(samples)} train={len(train_samples)} val={len(val_samples)}")
    print("Train class counts:", {INDEX_TO_LABEL[key]: value for key, value in sorted(train_counts.items())})

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_total = 0
        train_correct = 0
        train_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            preds = outputs.argmax(dim=1)
            train_total += labels.numel()
            train_correct += (preds == labels).sum().item()
            train_loss += loss.item() * labels.size(0)

        scheduler.step()
        val_loss, val_acc, class_acc = evaluate(model, val_loader, device)
        train_acc = train_correct / train_total

        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss / train_total:.4f} train_acc={train_acc * 100:.2f}% "
            f"val_loss={val_loss:.4f} val_acc={val_acc * 100:.2f}% "
            f"class_acc={{{', '.join(f'{k}:{v * 100:.1f}%' for k, v in class_acc.items())}}}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "val_accuracy": best_acc,
                    "epoch": epoch,
                    "image_size": args.image_size,
                    "seed": args.seed,
                    "val_size": args.val_size,
                    "data_dir": str(args.data_dir),
                },
                args.model_path,
            )
            print(f"Saved new best model to {args.model_path} ({best_acc * 100:.2f}%)")

    print(f"Best validation accuracy: {best_acc * 100:.2f}% at epoch {best_epoch}")


if __name__ == "__main__":
    main()
