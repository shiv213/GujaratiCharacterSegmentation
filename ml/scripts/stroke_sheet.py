"""Debug sheet: rendered glyph vs. traced strokes re-rasterized (contract rasterizer)."""
import os, sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gujhw.fonts import discover_fonts, GlyphRenderer, REPO
from gujhw.strokes import glyph_to_strokes
from gujhw.raster import rasterize

labels = "અ ઇ ઋ ઔ અં ક ઙ ક્ષ જ્ઞ શ્ર ૧ ૐ ા િ ં ઃ ્ કિ કી કુ કૂ કં કઃ રુ હૃ ક્ષિ શ્રી".split()
fams = sys.argv[1].split(",") if len(sys.argv) > 1 else ["notosansgujarati", "shrikhand", "gujaratisangammn", "farsan"]
specs = [s for s in discover_fonts(1) if s.family in fams]
rows = []
t = 0; n = 0
for sp in specs:
    g = GlyphRenderer(sp)
    r1, r2 = [], []
    for lab in labels:
        a, ok = g.render(lab, 128)
        if not ok:
            r1.append(np.zeros((64, 64))); r2.append(np.zeros((64, 64))); continue
        t0 = time.time(); st = glyph_to_strokes(a); t += time.time() - t0; n += 1
        img = rasterize([p * 100 for p in st])
        h, w = a.shape; s = 52 / max(h, w)
        A = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((max(1, int(w * s)), max(1, int(h * s)))), float) / 255
        c = np.zeros((64, 64)); y0 = (64 - A.shape[0]) // 2; x0 = (64 - A.shape[1]) // 2
        c[y0:y0 + A.shape[0], x0:x0 + A.shape[1]] = A
        r1.append(c); r2.append(img)
    rows += [np.concatenate(r1, 1), np.concatenate(r2, 1)]
sheet = 1 - np.concatenate(rows, 0)
Image.fromarray((sheet * 255).astype(np.uint8)).save(os.path.join(REPO, "ml/runs/stroke_sheet.png"))
print("avg trace ms", 1000 * t / max(n, 1))
