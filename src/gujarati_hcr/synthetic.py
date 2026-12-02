"""Render a Gujarati akshar with OFL Noto Sans Gujarati.

The font is not committed. ``--download-font`` fetches the variable TTF and
its SIL Open Font License text from the Google Fonts repository into the
destination directory (gitignored when that directory is under ``data/``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from gujarati_hcr.fetch import download

NOTO_TTF_URL = (
    "https://github.com/google/fonts/raw/main/ofl/notosansgujarati/"
    "NotoSansGujarati%5Bwdth%2Cwght%5D.ttf"
)
NOTO_OFL_URL = (
    "https://github.com/google/fonts/raw/main/ofl/notosansgujarati/OFL.txt"
)
NOTO_FILENAME = "NotoSansGujarati[wdth,wght].ttf"


def ensure_noto_sans_gujarati(dest: Path) -> Path:
    """Download the OFL font and license text if they are not already present."""

    dest.mkdir(parents=True, exist_ok=True)
    font_path = dest / NOTO_FILENAME
    license_path = dest / "OFL.txt"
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
) -> Image.Image:
    """Draw ``text`` in black on a white square. Requires Noto Sans Gujarati."""

    if not font_path.is_file():
        raise FileNotFoundError(
            f"Noto Sans Gujarati is not at {font_path}. The font is under the "
            "SIL Open Font License. Pass --download-font, or point --font at a "
            "local OFL TTF."
        )
    font = ImageFont.truetype(str(font_path), font_size)
    image = Image.new("L", (image_size, image_size), 255)
    draw = ImageDraw.Draw(image)
    box = draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0]
    height = box[3] - box[1]
    origin = ((image_size - width) / 2 - box[0], (image_size - height) / 2 - box[1])
    draw.text(origin, text, fill=0, font=font)
    return image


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
    args = parser.parse_args(argv)

    font_path = args.font
    if args.download_font or font_path is None:
        font_path = ensure_noto_sans_gujarati(args.font_dir)
    image = render_akshar(args.text, font_path, image_size=args.size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
