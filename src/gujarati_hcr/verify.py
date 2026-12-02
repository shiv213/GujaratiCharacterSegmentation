"""Check a local dataset tree without training on it."""

from __future__ import annotations

from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


class DatasetVerificationError(ValueError):
    """The files on disk do not match the pinned dataset description."""


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def verify_meet_classes(root: Path) -> dict[str, int]:
    """Return ``{box_<index>: count}`` for a 432-class Meet1265 crop folder.

    ``root`` is the directory that contains ``box_0`` ... ``box_431``.
    """

    from gujarati_hcr.catalog import MEET1265_CLASSES, MEET1265_IMAGES

    if not root.is_dir():
        raise DatasetVerificationError(f"missing directory: {root}")

    counts: dict[str, int] = {}
    for index in range(MEET1265_CLASSES):
        name = f"box_{index}"
        files = image_files(root / name)
        if not files:
            raise DatasetVerificationError(f"{root / name} has no images")
        counts[name] = len(files)

    extra = [
        path.name
        for path in root.iterdir()
        if path.is_dir() and path.name not in counts
    ]
    if extra:
        raise DatasetVerificationError(f"unexpected class folders: {sorted(extra)[:5]}")

    total = sum(counts.values())
    if total != MEET1265_IMAGES:
        raise DatasetVerificationError(
            f"{root} has {total} images, expected {MEET1265_IMAGES}"
        )
    return counts


def verify_goel_tree(repo: Path) -> dict[str, dict[str, int]]:
    """Check the published train and test folders of the Goel digit set."""

    from gujarati_hcr.catalog import (
        GOEL_CLASSES,
        GOEL_TEST_PER_CLASS,
        GOEL_TRAIN_PER_CLASS,
    )

    expected = {
        "Train Set": GOEL_TRAIN_PER_CLASS,
        "Test Set": GOEL_TEST_PER_CLASS,
    }
    found: dict[str, dict[str, int]] = {}
    for split, per_class in expected.items():
        split_dir = repo / split
        if not split_dir.is_dir():
            raise DatasetVerificationError(f"missing {split_dir}")
        counts: dict[str, int] = {}
        for name in GOEL_CLASSES:
            files = image_files(split_dir / name)
            if len(files) != per_class:
                raise DatasetVerificationError(
                    f"{split_dir / name} has {len(files)} images, expected {per_class}"
                )
            counts[name] = len(files)
        found[split] = counts
    return found
