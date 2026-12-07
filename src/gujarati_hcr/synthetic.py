"""Render synthetic akshars and a handwriting-like copy of each Meet1265 class.

Fonts are OFL files downloaded at runtime. Nothing here commits a font or a
generated image. Gujarati matras need a Pillow build with raqm so the
consonant and the sign form one glyph.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gujarati_hcr.catalog import akshar_labels
from gujarati_hcr.fetch import download
from gujarati_hcr.fonts import ensure_ofl_gujarati_fonts
from gujarati_hcr.handwrite import augment_handwriting

NOTO_TTF_URL = (
    "https://github.com/google/fonts/raw/main/ofl/notosansgujarati/"
    "NotoSansGujarati%5Bwdth%2Cwght%5D.ttf"
)
NOTO_OFL_URL = (
    "https://github.com/google/fonts/raw/main/ofl/notosansgujarati/OFL.txt"
)
NOTO_FILENAME = "NotoSansGujarati[wdth,wght].ttf"


def ensure_noto_sans_gujarati(dest: Path) -> Path:
    """Download Noto Sans Gujarati and its OFL text if they are missing."""

    dest.mkdir(parents=True, exist_ok=True)
    font_path = dest / NOTO_FILENAME
    license_path = dest / "notosansgujarati-OFL.txt"
    if not font_path.is_file():
        download(NOTO_TTF_URL, font_path)
    if not license_path.is_file():
        download(NOTO_OFL_URL, license_path)
    return font_path


def render_akshar(
    text: str,
    font_path: Path,
    image_size: int = 128,
    font_size: int = 72,
    rng: np.random.Generator | None = None,
) -> Image.Image:
    """Draw ``text`` in black on a white square.

    ``rng`` jitters size, weight, and position. Without it the glyph is centered.
    """

    if not font_path.is_file():
        raise FileNotFoundError(
            f"OFL font is not at {font_path}. Fonts used here are under the "
            "SIL Open Font License. Download them at runtime, or pass a local TTF."
        )
    size = font_size
    dx = 0.0
    dy = 0.0
    if rng is not None:
        size = int(rng.integers(max(28, font_size - 24), font_size + 28))
        dx = float(rng.uniform(-0.06, 0.06) * image_size)
        dy = float(rng.uniform(-0.08, 0.08) * image_size)
    font = ImageFont.truetype(str(font_path), size)
    _jitter_weight(font, rng)
    image = Image.new("L", (image_size, image_size), 255)
    draw = ImageDraw.Draw(image)
    box = draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0]
    height = box[3] - box[1]
    origin = (
        (image_size - width) / 2 - box[0] + dx,
        (image_size - height) / 2 - box[1] + dy,
    )
    draw.text(origin, text, fill=0, font=font)
    return image


def _jitter_weight(font: ImageFont.FreeTypeFont, rng: np.random.Generator | None) -> None:
    if rng is None or not hasattr(font, "get_variation_axes"):
        return
    try:
        axes = font.get_variation_axes()
    except OSError:
        return
    if not axes:
        return
    values: list[float] = []
    for axis in axes:
        default = float(axis.get("default", axis.get("minimum", 400)))
        lo = float(axis.get("minimum", default))
        hi = float(axis.get("maximum", default))
        tag = axis.get("name", b"")
        if isinstance(tag, bytes):
            tag = tag.decode("ascii", errors="ignore")
        if "Weight" in tag or tag.lower() in {"wght", "weight"}:
            values.append(float(rng.uniform(lo, hi)))
        else:
            values.append(float(rng.uniform(lo, hi)) if tag.lower() == "wdth" else default)
    try:
        font.set_variation_by_axes(values)
    except (OSError, ValueError):
        return


def generate_synthetic_dataset(
    out_dir: Path,
    fonts: list[Path],
    per_font: int = 2,
    seed: int = 0,
    image_size: int = 128,
    class_limit: int | None = None,
) -> list[tuple[Path, int]]:
    """Write augmented images for each akshar class. ``class_limit`` is for tests."""

    if per_font < 1:
        raise ValueError("per_font must be at least 1")
    if not fonts:
        raise ValueError("at least one OFL font is required")
    labels = akshar_labels()
    if class_limit is not None:
        labels = labels[:class_limit]
    rng = np.random.default_rng(seed)
    items: list[tuple[Path, int]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for index, text in enumerate(labels):
        class_dir = out_dir / f"box_{index}"
        class_dir.mkdir(parents=True, exist_ok=True)
        for font_index, font_path in enumerate(fonts):
            for copy_index in range(per_font):
                rendered = render_akshar(
                    text,
                    font_path,
                    image_size=image_size,
                    font_size=78,
                    rng=rng,
                )
                distorted = augment_handwriting(np.asarray(rendered), rng)
                path = class_dir / f"f{font_index}_{copy_index}.png"
                Image.fromarray(distorted).save(path)
                items.append((path, index))
        if index % 50 == 0:
            print(f"synthetic classes {index + 1}/{len(labels)}")
    print(f"wrote {len(items)} synthetic images under {out_dir}")
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render one synthetic akshar.")
    parser.add_argument("--text", required=True, help="Gujarati text to draw")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font", type=Path, default=None)
    parser.add_argument(
        "--download-font",
        action="store_true",
        help="Fetch OFL Noto Sans Gujarati into data/fonts",
    )
    parser.add_argument("--font-dir", type=Path, default=Path("data/fonts"))
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Apply handwriting distortion after drawing the glyph",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    font_path = args.font
    if args.download_font or font_path is None:
        font_path = ensure_noto_sans_gujarati(args.font_dir)
    rng = np.random.default_rng(args.seed)
    image = render_akshar(args.text, font_path, image_size=args.size, rng=rng if args.augment else None)
    if args.augment:
        image = Image.fromarray(augment_handwriting(np.asarray(image), rng))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Re-export so `python -m` users can also fetch the full OFL set.
__all__ = [
    "ensure_noto_sans_gujarati",
    "ensure_ofl_gujarati_fonts",
    "generate_synthetic_dataset",
    "render_akshar",
]
