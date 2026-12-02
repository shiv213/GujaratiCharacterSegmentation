"""Tiny-fixture checks for the CNNs. These do not read data/ or train for real."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from gujarati_hcr.device import pick_device
from gujarati_hcr.model import SmallCNN
from gujarati_hcr.synthetic import render_akshar
from gujarati_hcr.train import TrainConfig, fit, per_class_counts


def test_pick_device_is_a_known_backend():
    assert pick_device().type in {"cpu", "cuda", "mps"}


def test_small_cnn_output_shape():
    model = SmallCNN(num_classes=10)
    logits = model(torch.zeros(2, 1, 16, 16))
    assert logits.shape == (2, 10)


def test_per_class_support_includes_missing_classes():
    rows = per_class_counts([0, 0, 1], [0, 1, 1], num_classes=3)
    assert [row["support"] for row in rows] == [2, 1, 0]
    assert rows[0]["correct"] == 1
    assert rows[2]["accuracy"] == 0.0


def test_one_epoch_on_tiny_images(tmp_path: Path):
    items: list[tuple[Path, int]] = []
    for label in range(2):
        folder = tmp_path / str(label)
        folder.mkdir()
        for index in range(4):
            image = Image.new("L", (16, 16), 255)
            for x in range(label * 4, 16, 3):
                image.putpixel((x, index), 0)
            path = folder / f"{index}.png"
            image.save(path)
            items.append((path, label))
    report = fit(
        items[:6],
        items[6:],
        num_classes=2,
        config=TrainConfig(
            epochs=1,
            batch_size=4,
            image_size=16,
            augment=True,
            dropout=0.0,
        ),
        label_names=["a", "b"],
    )
    assert report["train_size"] == 6
    assert report["test_size"] == 2
    assert 0.0 <= report["test_accuracy"] <= 1.0
    assert len(report["per_class"]) == 2
    assert report["per_class"][0]["label"] == "a"
    assert report["device"] in {"cpu", "cuda", "mps"}
    assert "weights" not in report


def test_missing_noto_font_explains_the_license(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Open Font License"):
        render_akshar("ક", tmp_path / "missing.ttf")
