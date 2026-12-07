"""Turn a printed glyph into a handwriting-like grayscale image.

The page stays white (255) and the ink stays dark. Operations are elastic
distortion, stroke-width jitter with erode or dilate, rotation and shear,
blur, noise, and a random crop or pad. A seeded ``numpy`` generator makes
the same input repeatable.
"""

from __future__ import annotations

import cv2
import numpy as np


def augment_handwriting(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return a distorted copy of a grayscale page. Shape and dtype are kept."""

    if image.ndim != 2:
        raise ValueError("augment_handwriting expects a grayscale array")
    target_h, target_w = image.shape
    canvas = image
    canvas = _rotate_shear(canvas, rng)
    canvas = _elastic(canvas, rng)
    canvas = _stroke_width(canvas, rng)
    canvas = _blur(canvas, rng)
    canvas = _noise(canvas, rng)
    canvas = _crop_or_pad(canvas, rng, target_h, target_w)
    return canvas


def _rotate_shear(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    height, width = image.shape
    angle = float(rng.uniform(-18.0, 18.0))
    shear = float(rng.uniform(-0.28, 0.28))
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    matrix[0, 1] += shear
    matrix[1, 0] += shear * 0.2
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def _elastic(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    height, width = image.shape
    alpha = float(rng.uniform(6.0, 16.0))
    sigma = float(rng.uniform(3.0, 5.5))
    dx = rng.normal(0.0, 1.0, (height, width)).astype(np.float32)
    dy = rng.normal(0.0, 1.0, (height, width)).astype(np.float32)
    dx = cv2.GaussianBlur(dx, (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(dy, (0, 0), sigma) * alpha
    xs, ys = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    return cv2.remap(
        image,
        xs + dx,
        ys + dy,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def _stroke_width(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    radius = int(rng.integers(0, 3))
    if radius == 0:
        return image
    ink = (image < 170).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    if float(rng.random()) < 0.5:
        ink = cv2.dilate(ink, kernel)
    else:
        ink = cv2.erode(ink, kernel)
    out = np.full(image.shape, 255, dtype=np.uint8)
    out[ink > 0] = 0
    return out


def _blur(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    sigma = float(rng.uniform(0.0, 1.15))
    if sigma < 0.2:
        return image
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _noise(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    std = float(rng.uniform(2.0, 12.0))
    noisy = image.astype(np.float32) + rng.normal(0.0, std, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _crop_or_pad(
    image: np.ndarray,
    rng: np.random.Generator,
    target_h: int,
    target_w: int,
) -> np.ndarray:
    pad = int(rng.integers(0, 11))
    if pad:
        image = cv2.copyMakeBorder(
            image,
            pad,
            pad,
            pad,
            pad,
            borderType=cv2.BORDER_CONSTANT,
            value=255,
        )
    height, width = image.shape
    scale = float(rng.uniform(0.84, 1.0))
    crop_h = max(8, round(height * scale))
    crop_w = max(8, round(width * scale))
    y0 = int(rng.integers(0, height - crop_h + 1))
    x0 = int(rng.integers(0, width - crop_w + 1))
    crop = image[y0 : y0 + crop_h, x0 : x0 + crop_w]
    resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return resized.astype(np.uint8)
