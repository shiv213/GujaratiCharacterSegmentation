"""Pretrain the small CNN on synthetic akshars, then fine-tune on Meet1265.

The Meet1265 test split is the same seeded split as baseline B. Zero-shot
accuracy is the real test set after synthetic training and before any real image
is used for a gradient step. Fine-tune accuracy uses that same test set.

    python -m gujarati_hcr.pretrain --workers 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gujarati_hcr.akshar import load_meet
from gujarati_hcr.catalog import MEET1265_CLASSES, akshar_labels
from gujarati_hcr.fonts import ensure_ofl_gujarati_fonts
from gujarati_hcr.synthetic import generate_synthetic_dataset
from gujarati_hcr.train import TrainConfig, fit_model


def run_pretrain(
    meet_root: Path,
    font_dir: Path,
    synthetic_dir: Path,
    out_dir: Path,
    per_font: int = 2,
    pretrain_epochs: int = 10,
    finetune_epochs: int = 20,
    finetune_lr: float = 1e-4,
    image_size: int = 96,
    batch_size: int = 64,
    seed: int = 0,
    workers: int = 0,
    class_limit: int | None = None,
) -> dict:
    """Generate data, pretrain, evaluate zero-shot, then fine-tune.

    ``class_limit`` keeps CI and smoke tests on a handful of classes.
    The full 432-way run leaves it unset. Weights are not saved.
    """

    labels = akshar_labels()
    num_classes = MEET1265_CLASSES if class_limit is None else class_limit
    label_names = labels[:num_classes]
    fonts = ensure_ofl_gujarati_fonts(font_dir)
    print(f"OFL fonts: {', '.join(path.name for path in fonts)}")
    synthetic_items = generate_synthetic_dataset(
        synthetic_dir,
        fonts,
        per_font=per_font,
        seed=seed,
        image_size=128,
        class_limit=class_limit,
    )
    if class_limit is None:
        real_train, real_test = load_meet(meet_root, seed=seed)
    else:
        real_train, real_test = _limited_real(meet_root, class_limit, seed)

    pretrain_config = TrainConfig(
        epochs=pretrain_epochs,
        batch_size=batch_size,
        lr=1e-3,
        image_size=image_size,
        seed=seed,
        augment=False,
        invert=True,
        dropout=0.2,
        num_workers=workers,
    )
    print("pretrain on synthetic images; test set is the real Meet1265 split")
    zeroshot, model = fit_model(
        synthetic_items,
        real_test,
        num_classes,
        pretrain_config,
        label_names=label_names,
    )
    finetune_config = TrainConfig(
        epochs=finetune_epochs,
        batch_size=batch_size,
        lr=finetune_lr,
        image_size=image_size,
        seed=seed + 1,
        augment=True,
        invert=True,
        dropout=0.2,
        num_workers=workers,
    )
    print("fine-tune on Meet1265 train")
    finetuned, _model = fit_model(
        real_train,
        real_test,
        num_classes,
        finetune_config,
        label_names=label_names,
        model=model,
    )
    summary = {
        "seed": seed,
        "finetune_seed": seed + 1,
        "fonts": [path.name for path in fonts],
        "per_font": per_font,
        "synthetic_images": len(synthetic_items),
        "image_size": image_size,
        "pretrain_epochs": pretrain_epochs,
        "pretrain_lr": pretrain_config.lr,
        "finetune_epochs": finetune_epochs,
        "finetune_lr": finetune_lr,
        "batch_size": batch_size,
        "dropout": 0.2,
        "model": "SmallCNN",
        "meet_split_seed": seed,
        "zero_shot_test_accuracy": zeroshot["test_accuracy"],
        "zero_shot_macro_accuracy": zeroshot["macro_accuracy"],
        "zero_shot_correct": sum(row["correct"] for row in zeroshot["per_class"]),
        "finetune_test_accuracy": finetuned["test_accuracy"],
        "finetune_macro_accuracy": finetuned["macro_accuracy"],
        "finetune_best_test_accuracy": finetuned["best_test_accuracy"],
        "finetune_correct": sum(row["correct"] for row in finetuned["per_class"]),
        "test_size": finetuned["test_size"],
        "train_size": finetuned["train_size"],
        "device": finetuned["device"],
        "baseline_b_test_accuracy": 0.06777493606138107,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "zeroshot_metrics.json").write_text(
        json.dumps(zeroshot, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "finetune_metrics.json").write_text(
        json.dumps(finetuned, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"zero-shot {summary['zero_shot_test_accuracy']:.4f} "
        f"fine-tune {summary['finetune_test_accuracy']:.4f} "
        f"-> {out_dir / 'summary.json'}"
    )
    return summary


def _limited_real(meet_root: Path, class_limit: int, seed: int):
    """A tiny stand-in used by tests when the full tree is not required."""

    from gujarati_hcr.split import stratified_split
    from gujarati_hcr.verify import image_files

    groups = {}
    for index in range(class_limit):
        files = image_files(meet_root / f"box_{index}")
        if not files:
            raise FileNotFoundError(f"no images in {meet_root / f'box_{index}'}")
        groups[index] = files
    return stratified_split(groups, val_ratio=0.2, seed=seed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic pretrain then Meet1265 fine-tune.")
    parser.add_argument("--meet", type=Path, default=Path("data/meet1265/preprocessed_images"))
    parser.add_argument("--font-dir", type=Path, default=Path("data/fonts"))
    parser.add_argument("--synthetic", type=Path, default=Path("data/synthetic_akshar"))
    parser.add_argument("--out", type=Path, default=Path("data/runs/synthetic_pretrain"))
    parser.add_argument("--per-font", type=int, default=2)
    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--finetune-lr", type=float, default=3e-4)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args(argv)
    run_pretrain(
        meet_root=args.meet,
        font_dir=args.font_dir,
        synthetic_dir=args.synthetic,
        out_dir=args.out,
        per_font=args.per_font,
        pretrain_epochs=args.pretrain_epochs,
        finetune_epochs=args.finetune_epochs,
        finetune_lr=args.finetune_lr,
        image_size=args.image_size,
        batch_size=args.batch_size,
        seed=args.seed,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
