"""Projection-profile word segmentation.

The 2022 starter script thresholded a page and marked vertical runs with
almost no ink. Those runs are the gaps between words on a single line.
This module keeps that gap test, and first splits a page into text lines
so the same test works on multi-line pages. Boxes are tightened to the
ink inside each gap-delimited span.

Nothing here loads a file, opens a window, or reads a character label.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# x, y, width, height in pixels, origin at the top-left of the image.
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class SegmentConfig:
    """Parameters for :func:`segment_words`.

    ``gap_ink_max`` and ``min_gap`` match the starter script: a column is
    a gap column when it contains fewer than 5 ink pixels, and a gap must
    be wider than 20 columns before it splits words.
    """

    threshold: int = 127
    gap_ink_max: int = 5
    min_gap: int = 21
    min_word_width: int = 8
    min_word_ink: int = 30
    row_ink_frac: float = 0.02
    row_ink_floor: int = 8
    row_close: int = 4
    min_line_height: int = 15


def segment_words(
    image: np.ndarray,
    config: SegmentConfig | None = None,
) -> list[Box]:
    """Return word boxes for a page image.

    ``image`` is a grayscale array or a BGR/BGRA array as returned by
    OpenCV. Each box is ``(x, y, width, height)`` and lies inside the image.
    The list is ordered top-to-bottom, then left-to-right. Repeated calls
    on the same array return the same boxes.
    """

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty numpy array")
    cfg = config or SegmentConfig()
    gray = _to_gray(image)
    ink = _ink_mask(gray, cfg.threshold)
    boxes: list[Box] = []
    height, width = ink.shape
    for y0, y1 in _line_bands(ink, cfg):
        boxes.extend(_words_in_line(ink, y0, y1, cfg))
    for x, y, w, h in boxes:
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width or y + h > height:
            raise RuntimeError(f"segmenter produced an out-of-bounds box {(x, y, w, h)}")
    return boxes


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(
        "image must be grayscale (H, W) or BGR/BGRA (H, W, C); "
        f"got shape {image.shape}"
    )


def _ink_mask(gray: np.ndarray, threshold: int) -> np.ndarray:
    # Dark handwriting on a light page. Ink is True.
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return binary == 0


def _line_bands(ink: np.ndarray, cfg: SegmentConfig) -> list[tuple[int, int]]:
    height, width = ink.shape
    row_min = max(cfg.row_ink_floor, round(cfg.row_ink_frac * width))
    active = ink.sum(axis=1) >= row_min
    if cfg.row_close > 0:
        column = active.astype(np.uint8).reshape(-1, 1)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, cfg.row_close * 2 + 1)
        )
        active = cv2.morphologyEx(column, cv2.MORPH_CLOSE, kernel).ravel().astype(bool)

    bands: list[tuple[int, int]] = []
    start: int | None = None
    for index, flag in enumerate(active.tolist()):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if index - start >= cfg.min_line_height:
                bands.append((start, index - 1))
            start = None
    if start is not None and height - start >= cfg.min_line_height:
        bands.append((start, height - 1))
    if not bands:
        return [(0, height - 1)]
    return bands


def _words_in_line(
    ink: np.ndarray,
    y0: int,
    y1: int,
    cfg: SegmentConfig,
) -> list[Box]:
    line = ink[y0 : y1 + 1]
    vertical = line.sum(axis=0)
    width = line.shape[1]
    gaps = _gap_runs(vertical, cfg.gap_ink_max, cfg.min_gap)

    edges = [0]
    for gap_start, gap_end in gaps:
        edges.append(gap_start)
        edges.append(gap_end + 1)
    edges.append(width)

    boxes: list[Box] = []
    for index in range(0, len(edges), 2):
        x0 = edges[index]
        x1 = edges[index + 1]
        if x1 - x0 < cfg.min_word_width:
            continue
        crop = line[:, x0:x1]
        rows, cols = np.nonzero(crop)
        if cols.size < cfg.min_word_ink:
            continue
        x = x0 + int(cols.min())
        y = y0 + int(rows.min())
        w = int(cols.max() - cols.min()) + 1
        h = int(rows.max() - rows.min()) + 1
        boxes.append((x, y, w, h))
    return boxes


def _gap_runs(vertical: np.ndarray, gap_ink_max: int, min_gap: int) -> list[tuple[int, int]]:
    """Return inclusive [start, end] column runs whose ink is below the cap."""

    runs: list[tuple[int, int]] = []
    run = 0
    start = 0
    for index, value in enumerate(vertical.tolist()):
        if value < gap_ink_max:
            if run == 0:
                start = index
            run += 1
        else:
            if run >= min_gap:
                runs.append((start, index - 1))
            run = 0
    if run >= min_gap:
        runs.append((start, len(vertical) - 1))
    return runs
