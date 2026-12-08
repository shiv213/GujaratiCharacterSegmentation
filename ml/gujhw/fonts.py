"""Gujarati font discovery and HarfBuzz-shaped glyph rendering.

Shaping: uharfbuzz (handles OpenType GSUB/GPOS and AAT morx). Dotted-circle
insertion is disabled so standalone dependent signs (ા, િ, ...) render bare.
Outlines are drawn through HarfBuzz (so variable-font instances work) into a
fontTools FreeTypePen and rasterized by FreeType (non-zero winding).
"""
from __future__ import annotations

import glob
import unicodedata
import os
import subprocess
from dataclasses import dataclass, field

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FONT_DIR = os.path.join(REPO, "data", "fonts")

GUJ_PROBE = 0x0A95  # ક
# lastresort: placeholder glyphs; shrikhand/kumarone: too heavy/blocky, skeletons lose counters
EXCLUDE_FAMILIES = {"lastresort", "shrikhand", "kumarone"}
_STYLE_RANK = ["regular", "book", "medium", "semibold", "bold", "light", "w450", "w300", "w700"]


def _style_rank(style: str) -> int:
    s = style.lower().replace(" ", "")
    if any(t in s for t in ("thin", "ultralight", "extralight", "black", "heavy", "extrabold", "bold")) \
            and "semibold" not in s:
        return 100
    for i, k in enumerate(_STYLE_RANK):
        if k in s:
            return i
    return 50


@dataclass
class FontSpec:
    path: str
    index: int
    family: str
    style: str
    variations: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        v = ",".join(f"{k}={v:g}" for k, v in sorted(self.variations.items()))
        return f"{self.family}|{self.style}|{v}"


def _family_norm(name: str) -> str:
    n = name.lstrip(".").replace(" ", "").lower()
    # map system/downloaded duplicates onto one family id
    for k in ["balooBhai", "muktavaani", "notosansgujarati", "notoserifgujarati", "hindvadodara",
              "anekgujarati", "kohinoorgujarati", "gujaratisangammn", "gujaratimt", "samagujarati",
              "sfgujarati", "rasa", "farsan", "shrikhand", "kumarone", "mogra"]:
        if n.startswith(k.lower()):
            return k.lower()
    return n


def _candidate_files() -> list[str]:
    files = set(glob.glob(os.path.join(FONT_DIR, "*.ttf")) + glob.glob(os.path.join(FONT_DIR, "*.otf"))
                + glob.glob(os.path.join(FONT_DIR, "*.ttc")))
    try:
        out = subprocess.run(["fc-list", ":lang=gu", "file"], capture_output=True, text=True, timeout=30).stdout
        for line in out.splitlines():
            p = line.split(":")[0].strip()
            if p:
                files.add(p)
    except Exception:
        pass
    return sorted(files)


def discover_fonts(max_instances_per_family: int = 4) -> list[FontSpec]:
    """Find all fonts with Gujarati coverage. Returns a de-duplicated list of
    FontSpecs (several weights per family, capped)."""
    from fontTools.ttLib import TTCollection, TTFont

    specs: dict[str, list[FontSpec]] = {}
    for path in _candidate_files():
        try:
            if path.lower().endswith(".ttc"):
                fonts = list(TTCollection(path, lazy=True).fonts)
            else:
                fonts = [TTFont(path, lazy=True)]
        except Exception:
            continue
        for idx, f in enumerate(fonts):
            try:
                cmap = f.getBestCmap() or {}
                if GUJ_PROBE not in cmap:
                    continue
                name = f["name"]
                fam = name.getDebugName(16) or name.getDebugName(1) or os.path.basename(path)
                sty = name.getDebugName(17) or name.getDebugName(2) or ""
                fid = _family_norm(fam)
                if fid in EXCLUDE_FAMILIES:
                    continue
                if "fvar" in f:
                    axes = {a.axisTag: (a.minValue, a.defaultValue, a.maxValue) for a in f["fvar"].axes}
                    wl = axes.get("wght")
                    weights = [wl[1]] if wl is None else sorted({min(max(w, wl[0]), wl[2]) for w in (350, 450, 600)})
                    for w in weights:
                        var = {"wght": w} if wl else {}
                        specs.setdefault(fid, []).append(FontSpec(path, idx, fid, f"{sty} w{w:g}", var))
                else:
                    specs.setdefault(fid, []).append(FontSpec(path, idx, fid, sty))
            except Exception:
                continue
    out: list[FontSpec] = []
    for fid, lst in sorted(specs.items()):
        # de-dup by style name, prefer system ttc / downloaded order as found
        seen, uniq = set(), []
        for s in lst:
            k = (s.style.lower().replace(" ", ""), tuple(sorted(s.variations.items())))
            if k in seen:
                continue
            seen.add(k)
            uniq.append(s)
        # skip extreme styles first (thin/ultralight look nothing like handwriting after skeletonize anyway)
        uniq.sort(key=lambda s: (_style_rank(s.style), s.style))
        good = [u for u in uniq if _style_rank(u.style) < 100] or uniq[:1]
        out.extend(good[:max_instances_per_family])
    return out


class GlyphRenderer:
    """Shapes and renders strings with one FontSpec."""

    def __init__(self, spec: FontSpec):
        import uharfbuzz as hb
        self.spec = spec
        with open(spec.path, "rb") as fh:
            data = fh.read()
        self.face = hb.Face(hb.Blob(data), spec.index)
        self.font = hb.Font(self.face)
        self.upem = self.face.upem
        self.font.scale = (self.upem, self.upem)
        if spec.variations:
            self.font.set_variations(spec.variations)
        self._hb = hb
        self.dotted_gid = self.font.get_nominal_glyph(0x25CC)

    def shape(self, text: str):
        hb = self._hb
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        buf.flags = hb.BufferFlags.DO_NOT_INSERT_DOTTED_CIRCLE
        hb.shape(self.font, buf, {})
        return buf.glyph_infos, buf.glyph_positions

    def render(self, text: str, em_px: float = 128.0):
        """Return (float32 coverage array [H,W] 0..1, ok). ok=False if any glyph is missing."""
        from fontTools.pens.freetypePen import FreeTypePen
        from fontTools.pens.transformPen import TransformPen

        infos, poss = self.shape(text)
        if not infos or any(i.codepoint == 0 for i in infos):
            return None, False
        if all(unicodedata.category(ch) in ("Mn", "Mc") for ch in text):
            # Bare dependent sign. Some (AAT) fonts only have dotted-circle
            # precomposed glyphs for bare marks, so take the mark glyph(s) as
            # shaped after a base consonant and drop the base glyph.
            base = "\u0A9F"  # ટ (no ligatures with common signs)
            bi, _ = self.shape(base)
            bgid = {i.codepoint for i in bi}
            ci, cp = self.shape(base + text)
            keep = [(i, p) for i, p in zip(ci, cp) if i.codepoint not in bgid]
            if keep and len(keep) < len(ci) and all(i.codepoint != 0 for i, _ in keep):
                xs = 0
                infos2, poss2 = [], []
                for i, p in zip(ci, cp):
                    if i.codepoint in bgid:
                        continue
                    infos2.append(i)
                    poss2.append(p)
                infos, poss = infos2, poss2
        pen = FreeTypePen(None)
        x = y = 0
        for info, pos in zip(infos, poss):
            if self.dotted_gid and info.codepoint == self.dotted_gid and "\u25cc" not in text:
                # some AAT fonts insert a dotted circle for bare marks themselves
                x += pos.x_advance
                y += pos.y_advance
                continue
            tp = TransformPen(pen, (1, 0, 0, 1, x + pos.x_offset, y + pos.y_offset))
            self.font.draw_glyph_with_pen(info.codepoint, tp)
            x += pos.x_advance
            y += pos.y_advance
        s = em_px / self.upem
        try:
            arr = pen.array(transform=(s, 0, 0, s, 0, 0), contain=True)
        except Exception:
            return None, False
        arr = np.asarray(arr, np.float32)
        if arr.size == 0 or arr.max() <= 0:
            return None, False
        ys, xs = np.nonzero(arr > 0.05)
        arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        return arr, True
