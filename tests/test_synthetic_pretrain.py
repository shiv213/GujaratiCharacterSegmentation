"""Handwriting augmentation and a two-class pretrain on drawn strokes.

These tests do not download fonts or the Meet1265 archive.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from gujarati_hcr.handwrite import augment_handwriting
from gujarati_hcr.pretrain import run_pretrain
from gujarati_hcr.synthetic import generate_synthetic_dataset
from gujarati_hcr.train import TrainConfig, fit_model


def _stroke() -> np.ndarray:
    image = np.full((64, 64), 255, np.uint8)
    image[16:48, 30:36] = 0
    image[28:34, 18:46] = 0
    return image


def test_handwriting_augment_is_seeded_and_keeps_ink():
    source = _stroke()
    first = augment_handwriting(source, np.random.default_rng(0))
    second = augment_handwriting(source, np.random.default_rng(0))
    assert first.shape == source.shape
    assert first.dtype == np.uint8
    assert np.array_equal(first, second)
    assert int(first.min()) < 128
    assert not np.array_equal(first, source)


def test_generate_uses_a_local_font_without_network(tmp_path: Path):
    font_path = _tiny_font(tmp_path / "Demo.ttf")
    items = generate_synthetic_dataset(
        tmp_path / "synth",
        [font_path],
        per_font=1,
        seed=1,
        image_size=48,
        class_limit=2,
    )
    assert len(items) == 2
    for path, label in items:
        image = Image.open(path)
        assert image.size == (48, 48)
        assert image.mode == "L"
        assert label in {0, 1}


def test_fit_model_reuses_weights(tmp_path: Path):
    items = []
    for label in range(2):
        folder = tmp_path / str(label)
        folder.mkdir()
        for index in range(4):
            image = Image.new("L", (16, 16), 255)
            image.putpixel((label * 4, index), 0)
            path = folder / f"{index}.png"
            image.save(path)
            items.append((path, label))
    config = TrainConfig(
        epochs=1,
        batch_size=4,
        image_size=16,
        augment=False,
        invert=True,
        dropout=0.0,
    )
    _report, model = fit_model(items[:6], items[6:], 2, config, label_names=["a", "b"])
    before = [tensor.detach().clone() for tensor in model.parameters()]
    fit_model(items[:6], items[6:], 2, config, label_names=["a", "b"], model=model)
    moved = any(
        not torch_equal(old, tensor) for old, tensor in zip(before, model.parameters(), strict=True)
    )
    assert moved


def torch_equal(left, right) -> bool:
    import torch

    return bool(torch.equal(left, right))


def _tiny_font(path: Path) -> Path:
    """A real TTF so FreeType can open it. Glyphs may be .notdef; shape still matters."""

    # DejaVu is installed with most Linux images and is enough for the pipeline test.
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            path.write_bytes(candidate.read_bytes())
            return path
    raise FileNotFoundError("system TTF required for the synthetic pipeline test")


def test_pretrain_smoke_on_two_local_classes(tmp_path: Path, monkeypatch):
    font_path = _tiny_font(tmp_path / "Demo.ttf")
    meet = tmp_path / "meet"
    for index in range(2):
        folder = meet / f"box_{index}"
        folder.mkdir(parents=True)
        for copy in range(4):
            image = Image.new("L", (32, 32), 255)
            image.putpixel((4 + index, 4 + copy), 0)
            image.save(folder / f"{copy}.png")

    def _fonts(dest: Path):
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / font_path.name
        target.write_bytes(font_path.read_bytes())
        return [target]

    monkeypatch.setattr("gujarati_hcr.pretrain.ensure_ofl_gujarati_fonts", _fonts)
    summary = run_pretrain(
        meet_root=meet,
        font_dir=tmp_path / "fonts",
        synthetic_dir=tmp_path / "synth",
        out_dir=tmp_path / "out",
        per_font=1,
        pretrain_epochs=1,
        finetune_epochs=1,
        image_size=16,
        batch_size=4,
        seed=0,
        workers=0,
        class_limit=2,
    )
    assert summary["synthetic_images"] == 2
    assert 0.0 <= summary["zero_shot_test_accuracy"] <= 1.0
    assert 0.0 <= summary["finetune_test_accuracy"] <= 1.0
    assert not (tmp_path / "out").joinpath("model.pt").exists()
