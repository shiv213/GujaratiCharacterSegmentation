"""Train the small CNN and report accuracy plus per-class support.

Support is the number of test images for that class. Sparse classes stay
visible even when they contribute little to overall accuracy.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from gujarati_hcr.device import pick_device
from gujarati_hcr.model import SmallCNN


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 10
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    image_size: int = 48
    seed: int = 0
    augment: bool = False
    invert: bool = False
    dropout: float = 0.3
    num_workers: int = 0


class _ImageList(Dataset):
    def __init__(self, items: Sequence[tuple[Path, int]], transform) -> None:
        self.items = list(items)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, label = self.items[index]
        image = Image.open(path).convert("L")
        return self.transform(image), label


def invert_grayscale(image: Image.Image) -> Image.Image:
    """Flip ink polarity. Meet1265 crops are black strokes on white."""

    return ImageOps.invert(image)


def build_transform(image_size: int, augment: bool, invert: bool = False):
    steps = [transforms.Resize((image_size, image_size))]
    if invert:
        steps.append(invert_grayscale)
    if augment:
        steps.append(
            transforms.RandomAffine(
                degrees=12,
                translate=(0.08, 0.08),
                scale=(0.85, 1.15),
            )
        )
    steps.append(transforms.ToTensor())
    return transforms.Compose(steps)


def per_class_counts(
    labels: Sequence[int],
    predictions: Sequence[int],
    num_classes: int,
) -> list[dict[str, int | float]]:
    support = [0] * num_classes
    correct = [0] * num_classes
    for label, prediction in zip(labels, predictions, strict=True):
        support[label] += 1
        correct[label] += int(label == prediction)
    rows: list[dict[str, int | float]] = []
    for index in range(num_classes):
        held = support[index]
        rows.append(
            {
                "index": index,
                "support": held,
                "correct": correct[index],
                "accuracy": (correct[index] / held) if held else 0.0,
            }
        )
    return rows


def _seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _run(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, float, list[int], list[int]]:
    training = optimizer is not None
    model.train(training)
    total = 0
    correct = 0
    loss_sum = 0.0
    seen: list[int] = []
    predicted: list[int] = []
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = nn.functional.cross_entropy(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            guess = logits.argmax(dim=1)
            batch = labels.size(0)
            total += batch
            correct += int((guess == labels).sum().item())
            loss_sum += float(loss.item()) * batch
            if not training:
                seen.extend(int(value) for value in labels.detach().cpu().tolist())
                predicted.extend(int(value) for value in guess.detach().cpu().tolist())
    accuracy = correct / total if total else 0.0
    return loss_sum / max(total, 1), accuracy, seen, predicted


def fit(
    train_items: Sequence[tuple[Path, int]],
    test_items: Sequence[tuple[Path, int]],
    num_classes: int,
    config: TrainConfig,
    label_names: Sequence[str] | None = None,
    model: nn.Module | None = None,
) -> dict:
    """Train from ``(path, label)`` lists and return a JSON-ready report.

    The headline ``test_accuracy`` is the last epoch, not the best epoch.
    ``best_test_accuracy`` is recorded beside it. Pass ``model`` to keep
    training an existing network instead of creating a new one.
    """

    report, _trained = fit_model(
        train_items,
        test_items,
        num_classes,
        config,
        label_names=label_names,
        model=model,
    )
    return report


def fit_model(
    train_items: Sequence[tuple[Path, int]],
    test_items: Sequence[tuple[Path, int]],
    num_classes: int,
    config: TrainConfig,
    label_names: Sequence[str] | None = None,
    model: nn.Module | None = None,
) -> tuple[dict, nn.Module]:
    """Same as :func:`fit`, and also return the trained module.

    The module is not written to disk.
    """

    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    _seed_all(config.seed)
    device = pick_device()
    train_loader = DataLoader(
        _ImageList(
            train_items,
            build_transform(config.image_size, config.augment, config.invert),
        ),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        generator=torch.Generator().manual_seed(config.seed),
    )
    test_loader = DataLoader(
        _ImageList(
            test_items,
            build_transform(config.image_size, augment=False, invert=config.invert),
        ),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    if model is None:
        model = SmallCNN(num_classes, dropout=config.dropout)
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    history = []
    best = 0.0
    last_labels: list[int] = []
    last_predictions: list[int] = []
    for epoch in range(1, config.epochs + 1):
        train_loss, train_accuracy, _, _ = _run(model, train_loader, device, optimizer)
        test_loss, test_accuracy, last_labels, last_predictions = _run(
            model, test_loader, device, None
        )
        best = max(best, test_accuracy)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
            }
        )
        print(
            f"epoch {epoch}/{config.epochs} "
            f"train_acc {train_accuracy:.3f} test_acc {test_accuracy:.3f} "
            f"device {device.type}"
        )

    rows = per_class_counts(last_labels, last_predictions, num_classes)
    names = list(label_names) if label_names is not None else [str(i) for i in range(num_classes)]
    if len(names) != num_classes:
        raise ValueError("label_names length must equal num_classes")
    for row, name in zip(rows, names, strict=True):
        row["label"] = name
    supported = [row for row in rows if row["support"]]
    macro = (
        sum(float(row["accuracy"]) for row in supported) / len(supported) if supported else 0.0
    )
    report = {
        "device": device.type,
        "epochs": config.epochs,
        "image_size": config.image_size,
        "batch_size": config.batch_size,
        "lr": config.lr,
        "weight_decay": config.weight_decay,
        "seed": config.seed,
        "augment": config.augment,
        "invert": config.invert,
        "train_size": len(train_items),
        "test_size": len(test_items),
        "num_classes": num_classes,
        "test_accuracy": history[-1]["test_accuracy"] if history else 0.0,
        "best_test_accuracy": best,
        "final_train_accuracy": history[-1]["train_accuracy"] if history else 0.0,
        "macro_accuracy": macro,
        "classes_with_test_support": len(supported),
        "classes_with_zero_test_support": num_classes - len(supported),
        "history": history,
        "per_class": rows,
    }
    return report, model
