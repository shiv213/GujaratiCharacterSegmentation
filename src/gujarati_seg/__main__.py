"""Command line: segment one page into crops and an overlay.

    python -m gujarati_seg input.jpg --out out_dir
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from gujarati_seg.segment import segment_words


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Split a handwritten Gujarati page into word boxes using "
            "whitespace gaps. Writes crops and an overlay. Does not "
            "recognize characters."
        )
    )
    parser.add_argument("image", type=Path, help="Page image to segment")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory for crops/ and overlay.png",
    )
    args = parser.parse_args(argv)

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        print(f"Could not read image: {args.image}", file=sys.stderr)
        return 1

    boxes = segment_words(image)
    written = write_outputs(image, boxes, args.out)
    print(
        f"{len(boxes)} word boxes -> {written['overlay']} "
        f"and {written['crops']} crops"
    )
    return 0


def write_outputs(
    image: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    out_dir: Path,
) -> dict[str, str]:
    """Write ``overlay.png``, ``crops/NNN.png``, and ``boxes.json``."""

    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    overlay = image.copy()
    if overlay.ndim == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)

    records = []
    for index, (x, y, width, height) in enumerate(boxes):
        crop = image[y : y + height, x : x + width]
        crop_path = crops_dir / f"{index:03d}.png"
        if not cv2.imwrite(str(crop_path), crop):
            raise OSError(f"failed to write {crop_path}")
        cv2.rectangle(
            overlay,
            (x, y),
            (x + width - 1, y + height - 1),
            (40, 160, 40),
            1,
        )
        records.append(
            {"index": index, "x": x, "y": y, "width": width, "height": height}
        )

    overlay_path = out_dir / "overlay.png"
    if not cv2.imwrite(str(overlay_path), overlay):
        raise OSError(f"failed to write {overlay_path}")
    boxes_path = out_dir / "boxes.json"
    boxes_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return {
        "overlay": str(overlay_path),
        "crops": str(len(records)),
        "boxes": str(boxes_path),
    }


if __name__ == "__main__":
    raise SystemExit(main())
