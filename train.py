"""Train and evaluate a folder-driven disaster image classifier.

Classes are discovered from the dataset's subfolders, so you can train on any
set of categories (e.g. flood, earthquake, cyclone, wildfire, tsunami, ...) by
creating one folder per category with images inside it.

Example:
  python ml/train.py --data-dir data/disasters --epochs 15 --pretrained

The script selects the checkpoint by validation macro recall (not accuracy
alone) and reports held-out test metrics only for data it actually evaluated.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from dataset_index import DATASET_SLUG, Sample, discover_classes, scan_dataset, stratified_split
from model import ARCHITECTURE, IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE, build_model

ImageFile.LOAD_TRUNCATED_IMAGES = False


class DisasterImageDataset(Dataset):
    def __init__(self, samples: list[Sample], class_to_index: dict[str, int], transform: transforms.Compose):
        self.samples = samples
        self.class_to_index = class_to_index
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample.path) as opened:
            image = opened.convert("RGB")
        return self.transform(image), self.class_to_index[sample.label]


def make_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    training = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=8),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    evaluation = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return training, evaluation


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but PyTorch cannot see a CUDA device.")
    return torch.device(requested)


def make_loader(samples, class_to_index, transform, batch_size, workers, shuffle, device) -> DataLoader:
    return DataLoader(
        DisasterImageDataset(samples, class_to_index, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )


def evaluate(model, loader, device, class_names) -> tuple[dict[str, object], float]:
    model.eval()
    actual: list[int] = []
    predicted: list[int] = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            total_loss += float(criterion(logits, labels).item()) * labels.size(0)
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
            actual.extend(labels.cpu().tolist())

    order = list(range(len(class_names)))
    metrics: dict[str, object] = {
        "loss": total_loss / max(len(actual), 1),
        "accuracy": accuracy_score(actual, predicted),
        "macro_precision": precision_score(actual, predicted, labels=order, average="macro", zero_division=0),
        "macro_recall": recall_score(actual, predicted, labels=order, average="macro", zero_division=0),
        "macro_f1": f1_score(actual, predicted, labels=order, average="macro", zero_division=0),
        "per_class": classification_report(actual, predicted, labels=order, target_names=class_names, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=order).tolist(),
        "class_order": class_names,
        "sample_count": len(actual),
    }
    return metrics, float(metrics["macro_recall"])


def verify_images(samples: list[Sample]) -> list[Sample]:
    valid: list[Sample] = []
    rejected = 0
    for sample in samples:
        try:
            with Image.open(sample.path) as image:
                image.verify()
            valid.append(sample)
        except Exception:
            rejected += 1
    if rejected:
        print(f"Skipped {rejected} unreadable/corrupt image files.")
    return valid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/kaggle/disaster-damage-5class")
    parser.add_argument("--output-dir", default="models/disaster-classifier")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--pretrained", action="store_true", help="Initialize with ImageNet EfficientNet-B0 weights.")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise SystemExit("epochs and batch-size must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = verify_images(scan_dataset(data_dir))
    if not samples:
        raise SystemExit(
            f"No labeled images found under {data_dir}. Create one folder per category "
            "(e.g. flood/, earthquake/, cyclone/, wildfire/, tsunami/, normal/) with images inside."
        )

    class_names = discover_classes(samples)
    if len(class_names) < 2:
        raise SystemExit(f"Need at least 2 class folders to train; found: {class_names}")
    class_to_index = {name: index for index, name in enumerate(class_names)}
    counts = Counter(sample.label for sample in samples)

    print(f"Dataset path: {data_dir}")
    print(f"Discovered {len(class_names)} classes from folders:")
    for label in class_names:
        print(f"  {label}: {counts[label]}")

    train_samples, validation_samples, test_samples = stratified_split(samples, class_names, seed=args.seed)
    train_transform, evaluation_transform = make_transforms()
    device = choose_device(args.device)
    print(f"Device: {device}")
    print(f"Split sizes: train={len(train_samples)}, validation={len(validation_samples)}, test={len(test_samples)}")

    train_loader = make_loader(train_samples, class_to_index, train_transform, args.batch_size, args.workers, True, device)
    validation_loader = make_loader(validation_samples, class_to_index, evaluation_transform, args.batch_size, args.workers, False, device)
    test_loader = make_loader(test_samples, class_to_index, evaluation_transform, args.batch_size, args.workers, False, device)

    model = build_model(len(class_names), pretrained=args.pretrained).to(device)
    train_counts = Counter(sample.label for sample in train_samples)
    total_train = len(train_samples)
    class_weights = torch.tensor(
        [total_train / (len(class_names) * max(1, train_counts[label])) for label in class_names],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_recall = -1.0
    best_f1 = -1.0
    best_epoch = 0
    stagnant = 0
    best_path = output_dir / "best.pt"
    history: list[dict[str, float]] = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * labels.size(0)
            seen += labels.size(0)

        validation_metrics, macro_recall = evaluate(model, validation_loader, device, class_names)
        macro_f1 = float(validation_metrics["macro_f1"])
        scheduler.step(macro_recall)
        history.append({
            "epoch": float(epoch),
            "train_loss": loss_sum / max(seen, 1),
            "validation_loss": float(validation_metrics["loss"]),
            "validation_accuracy": float(validation_metrics["accuracy"]),
            "validation_macro_recall": macro_recall,
            "validation_macro_f1": macro_f1,
        })
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {loss_sum / max(seen,1):.4f} | val macro recall {macro_recall:.4f} | val macro F1 {macro_f1:.4f}")

        if macro_recall > best_recall or (macro_recall == best_recall and macro_f1 > best_f1):
            best_recall, best_f1, best_epoch, stagnant = macro_recall, macro_f1, epoch, 0
            torch.save({
                "state_dict": model.state_dict(),
                "architecture": ARCHITECTURE,
                "class_names": class_names,
                "image_size": IMAGE_SIZE,
                "imagenet_mean": list(IMAGENET_MEAN),
                "imagenet_std": list(IMAGENET_STD),
                "dataset_path": str(data_dir),
                "model_version": f"{ARCHITECTURE}-{len(class_names)}class-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
                "best_epoch": epoch,
                "validation_macro_recall": macro_recall,
                "validation_macro_f1": macro_f1,
            }, best_path)
        else:
            stagnant += 1
            if stagnant >= args.patience:
                print(f"Early stopping after {args.patience} epochs without recall improvement.")
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    test_metrics, _ = evaluate(model, test_loader, device, class_names)
    report = {
        "dataset_path": str(data_dir),
        "dataset_slug_hint": DATASET_SLUG,
        "class_names": class_names,
        "class_counts": dict(counts),
        "split_counts": {"train": len(train_samples), "validation": len(validation_samples), "test": len(test_samples)},
        "architecture": ARCHITECTURE,
        "model_version": checkpoint["model_version"],
        "selected_checkpoint_epoch": best_epoch,
        "selection_metric": "validation macro recall; macro F1 tie-breaker",
        "seed": args.seed,
        "pretrained_imagenet_initialization": args.pretrained,
        "elapsed_seconds": round(time.time() - started, 2),
        "validation_best": {"macro_recall": best_recall, "macro_f1": best_f1},
        "held_out_test": test_metrics,
        "training_history": history,
        "limitations": [
            "The model can only predict the classes present in your training folders.",
            "Image categories do not encode severity, location, or emergency need.",
            "Softmax scores are not calibrated probabilities.",
            "Random stratified splits do not guarantee geographic/source or near-duplicate separation.",
            "Validate on independently collected local data before operational use.",
        ],
    }
    (output_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved checkpoint: {best_path}")
    print(f"Saved evaluation report: {output_dir / 'evaluation.json'}")
    print("Use held-out test metrics in evaluation.json, not training accuracy, when reviewing the model.")


if __name__ == "__main__":
    main()
