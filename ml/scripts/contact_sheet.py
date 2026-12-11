"""Render a contact sheet of selected labels x fonts to verify shaping."""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gujhw.fonts import discover_fonts, GlyphRenderer, REPO

labels = sys.argv[2].split() if len(sys.argv) > 2 else \
    "અ ઇ ઋ ઔ અં ક ઙ ક્ષ જ્ઞ શ્ર ત્ર ૧ ૱ ા િ ી ુ ૃ ્ ઁ ૅ ૉ ૐ કિ કી કુ કૂ કે કૈ કો કૌ કં કઃ રુ રૂ દુ હૃ ક્ષિ જ્ઞો શ્રી ત્રુ".split()
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "ml/runs/contact_sheet.png")
specs = discover_fonts(max_instances_per_family=1)
C = 40
img = Image.new("L", (C * (len(labels)), C * len(specs)), 255)
missing = {}
for r, sp in enumerate(specs):
    g = GlyphRenderer(sp)
    for c, lab in enumerate(labels):
        a, ok = g.render(lab, 64)
        if not ok:
            missing.setdefault(sp.family, []).append(lab); continue
        h, w = a.shape; s = (C - 6) / max(h, w)
        t = Image.fromarray((255 - a * 255).astype(np.uint8)).resize((max(1, int(w * s)), max(1, int(h * s))))
        img.paste(t, (c * C + (C - t.width) // 2, r * C + (C - t.height) // 2))
d = ImageDraw.Draw(img)
for r in range(len(specs)): d.line([(0, r * C), (img.width, r * C)], fill=180)
img.save(out)
for sp in specs: print(sp.key, sp.path.split('/')[-1], sp.index)
print("missing", json.dumps(missing, ensure_ascii=False))
