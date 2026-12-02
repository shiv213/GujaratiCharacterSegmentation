"""Segmentation checks on the bundled sample pages and a synthetic page."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from gujarati_seg import segment_words

ROOT = Path(__file__).resolve().parents[1]
# Counts measured on these exact files with the default SegmentConfig.
EXPECTED_COUNTS = {
    "input/neat_one_line.jpg": 7,
    "input/neat.jpg": 19,
}


def _read(relative: str) -> np.ndarray:
    path = ROOT / relative
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert image is not None, f"missing sample {path}"
    return image


def test_sample_pages_have_in_bounds_stable_boxes():
    for relative, expected in EXPECTED_COUNTS.items():
        image = _read(relative)
        first = segment_words(image)
        second = segment_words(image)
        assert len(first) >= 1
        assert len(first) == expected
        assert first == second
        height, width = image.shape[:2]
        for x, y, box_w, box_h in first:
            assert box_w > 0 and box_h > 0
            assert x >= 0 and y >= 0
            assert x + box_w <= width
            assert y + box_h <= height


def test_grayscale_matches_bgr_count():
    color = _read("input/neat_one_line.jpg")
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    assert len(segment_words(gray)) == len(segment_words(color))


def test_synthetic_gap_splits_two_blobs():
    image = np.full((40, 140), 255, np.uint8)
    image[8:32, 5:30] = 0
    image[8:32, 90:125] = 0
    boxes = segment_words(image)
    assert len(boxes) == 2
    assert boxes[0][0] < boxes[1][0]
    height, width = image.shape
    for x, y, box_w, box_h in boxes:
        assert x >= 0 and y >= 0
        assert x + box_w <= width and y + box_h <= height


def test_library_path_has_no_gui_or_hardcoded_sample():
    package = ROOT / "src" / "gujarati_seg"
    text = "\n".join(path.read_text(encoding="utf-8") for path in package.rglob("*.py"))
    for banned in ("imshow", "waitKey", "matplotlib", "neat_one_line", "neat.jpg"):
        assert banned not in text


def test_cli_writes_crops_and_overlay(tmp_path: Path):
    source = ROOT / "input" / "neat_one_line.jpg"
    out = tmp_path / "words"
    completed = subprocess.run(
        [sys.executable, "-m", "gujarati_seg", str(source), "--out", str(out)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    overlay = cv2.imread(str(out / "overlay.png"), cv2.IMREAD_COLOR)
    assert overlay is not None
    crops = sorted((out / "crops").glob("*.png"))
    boxes = json.loads((out / "boxes.json").read_text(encoding="utf-8"))
    assert len(crops) == len(boxes) == EXPECTED_COUNTS["input/neat_one_line.jpg"]
    assert "7 word boxes" in completed.stdout
