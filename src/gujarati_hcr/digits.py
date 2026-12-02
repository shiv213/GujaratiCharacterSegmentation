"""Baseline A: small CNN on the Goel Gujarati handwritten digits.

Uses the repository's published train and test folders (560 / 240 per digit).
Runs on CUDA, Apple MPS, or CPU.

    python -m gujarati_hcr.digits --data data/goel/repo --epochs 8 --out data/runs/digits
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gujarati_hcr.catalog import GOEL_CITATION, GOEL_CLASSES
from gujarati_hcr.train import TrainConfig, fit
from gujarati_hcr.verify import verify_goel_tree

_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def load_goel(repo: Path) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    verify_goel_tree(repo)
    train: list[tuple[Path, int]] = []
    test: list[tuple[Path, int]] = []
    for name in GOEL_CLASSES:
        label = int(name.split("_", 1)[0])
        for path in sorted((repo / "Train Set" / name).iterdir()):
            if path.suffix.lower() in _SUFFIXES:
                train.append((path, label))
        for path in sorted((repo / "Test Set" / name).iterdir()):
            if path.suffix.lower() in _SUFFIXES:
                test.append((path, label))
    return train, test


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the Goel digit CNN.")
    parser.add_argument("--data", type=Path, default=Path("data/goel/repo"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data/runs/digits"))
    args = parser.parse_args(argv)

    print("Goel digits have no SPDX license. Citation required:")
    print(GOEL_CITATION)
    train_items, test_items = load_goel(args.data)
    report = fit(
        train_items,
        test_items,
        num_classes=10,
        config=TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            image_size=args.image_size,
            seed=args.seed,
            augment=False,
            num_workers=args.workers,
        ),
        label_names=[str(index) for index in range(10)],
    )
    _write_report(args.out, report)
    print(
        f"test accuracy {report['test_accuracy']:.4f} "
        f"({report['test_size']} images) -> {args.out / 'metrics.json'}"
    )
    return 0


def _write_report(out_dir: Path, report: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
