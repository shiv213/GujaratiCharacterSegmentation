"""Baseline B: 432-class akshar CNN on the Meet1265 crops.

The pinned archives contain 3,330 images, not the 8,230 rows the Hugging Face
viewer reports. The split is stratified (seed 0, about 20% test). Crops are
black-on-white, so training inverts them to ink-on-black before a small affine
jitter. The report includes overall accuracy and per-class test support.

    python -m gujarati_hcr.akshar --data data/meet1265/preprocessed_images
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from gujarati_hcr.catalog import MEET1265_CLASSES, akshar_labels
from gujarati_hcr.split import stratified_split
from gujarati_hcr.train import TrainConfig, fit
from gujarati_hcr.verify import image_files, verify_meet_classes


def load_meet(
    root: Path,
    val_ratio: float = 0.2,
    seed: int = 0,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    verify_meet_classes(root)
    groups: dict[int, list[Path]] = {}
    for index in range(MEET1265_CLASSES):
        groups[index] = image_files(root / f"box_{index}")
    train, test = stratified_split(groups, val_ratio=val_ratio, seed=seed)
    return train, test


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the Meet1265 akshar CNN.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/meet1265/preprocessed_images"),
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data/runs/akshar"))
    args = parser.parse_args(argv)

    labels = akshar_labels()
    train_items, test_items = load_meet(args.data, seed=args.seed)
    report = fit(
        train_items,
        test_items,
        num_classes=MEET1265_CLASSES,
        config=TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            image_size=args.image_size,
            seed=args.seed,
            augment=True,
            invert=True,
            dropout=0.2,
            num_workers=args.workers,
        ),
        label_names=labels,
    )
    _write_report(args.out, report)
    print(
        f"test accuracy {report['test_accuracy']:.4f} "
        f"macro {report['macro_accuracy']:.4f} "
        f"zero-support classes {report['classes_with_zero_test_support']} "
        f"-> {args.out / 'metrics.json'}"
    )
    return 0


def _write_report(out_dir: Path, report: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "per_class.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["index", "label", "support", "correct", "accuracy"],
        )
        writer.writeheader()
        for row in report["per_class"]:
            writer.writerow(
                {
                    "index": row["index"],
                    "label": row["label"],
                    "support": row["support"],
                    "correct": row["correct"],
                    "accuracy": f"{float(row['accuracy']):.4f}",
                }
            )


if __name__ == "__main__":
    raise SystemExit(main())
