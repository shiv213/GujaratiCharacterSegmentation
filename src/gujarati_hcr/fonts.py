"""OFL Gujarati fonts from the Google Fonts repository.

Files are downloaded at runtime into a gitignored directory. Each family
ships an OFL.txt next to the font; this module saves that license text too.
"""

from __future__ import annotations

from pathlib import Path

from gujarati_hcr.fetch import download

_RAW = "https://github.com/google/fonts/raw/main/ofl"

# One file per family, all under ofl/ with an OFL.txt in the same directory.
# Variable fonts use the default instance unless the renderer sets an axis.
OFL_GUJARATI_FONTS: tuple[dict[str, str], ...] = (
    {
        "family": "Noto Sans Gujarati",
        "slug": "notosansgujarati",
        "filename": "NotoSansGujarati[wdth,wght].ttf",
        "url_name": "NotoSansGujarati%5Bwdth%2Cwght%5D.ttf",
    },
    {
        "family": "Noto Serif Gujarati",
        "slug": "notoserifgujarati",
        "filename": "NotoSerifGujarati[wght].ttf",
        "url_name": "NotoSerifGujarati%5Bwght%5D.ttf",
    },
    {
        "family": "Mukta Vaani",
        "slug": "muktavaani",
        "filename": "MuktaVaani-Regular.ttf",
        "url_name": "MuktaVaani-Regular.ttf",
    },
    {
        "family": "Hind Vadodara",
        "slug": "hindvadodara",
        "filename": "HindVadodara-Regular.ttf",
        "url_name": "HindVadodara-Regular.ttf",
    },
    {
        "family": "Rasa",
        "slug": "rasa",
        "filename": "Rasa[wght].ttf",
        "url_name": "Rasa%5Bwght%5D.ttf",
    },
    {
        "family": "Shrikhand",
        "slug": "shrikhand",
        "filename": "Shrikhand-Regular.ttf",
        "url_name": "Shrikhand-Regular.ttf",
    },
    {
        "family": "Farsan",
        "slug": "farsan",
        "filename": "Farsan-Regular.ttf",
        "url_name": "Farsan-Regular.ttf",
    },
)
# Kumar One is OFL on Google Fonts, but this FreeType build raises
# "execution context too long" for every size we tried, so it is not used.


def ensure_ofl_gujarati_fonts(dest: Path) -> list[Path]:
    """Download each OFL family and return the TTF paths."""

    dest.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for spec in OFL_GUJARATI_FONTS:
        font_path = dest / spec["filename"]
        license_path = dest / f"{spec['slug']}-OFL.txt"
        if not font_path.is_file():
            download(f"{_RAW}/{spec['slug']}/{spec['url_name']}", font_path)
        if not license_path.is_file():
            download(f"{_RAW}/{spec['slug']}/OFL.txt", license_path)
        if not font_path.is_file() or font_path.stat().st_size < 1000:
            raise FileNotFoundError(f"OFL font download failed for {spec['family']}")
        paths.append(font_path)
    return paths
