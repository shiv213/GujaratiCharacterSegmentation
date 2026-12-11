#!/usr/bin/env python3
"""Generate core/src/test/resources/raster_fixtures_local.json from the reference rasterizer
(ml/gujhw/raster.py). These are a small, checked-in safety net; the canonical cross-platform
fixtures are shared/raster_fixtures.json (produced by ml/), which the tests also use if present.

Usage (from repo root):  ml/.venv/bin/python apps/android/scripts/gen_local_raster_fixtures.py
"""
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ml"))
from gujhw.raster import rasterize  # noqa: E402

cases = {
    "single_point": [[(5.0, 7.0)]],
    "repeated_point": [[(3.0, 3.0), (3.0, 3.0), (3.0, 3.0)]],
    "horizontal_line": [[(0.0, 0.0), (100.0, 0.0)]],
    "vertical_with_dot": [[(10.0, 0.0), (10.0, 200.0)], [(60.0, 100.0)]],
    "diagonal_offset": [[(-40.5, 12.25), (30.0, 80.0), (55.0, 20.0)]],
    "circle_like": [[(150 + 120 * math.cos(t / 20 * 2 * math.pi), 300 + 90 * math.sin(t / 20 * 2 * math.pi))
                      for t in range(21)]],
    "multi_stroke_ka": [
        [(20, 40), (80, 40)],
        [(50, 40), (45, 70), (30, 90), (45, 110), (60, 95)],
        [(60, 60), (75, 80), (70, 100)],
    ],
    "tiny_scale": [[(0.001, 0.002), (0.004, 0.0035), (0.002, 0.005)]],
}

out = []
for name, strokes in cases.items():
    img = rasterize(strokes)
    out.append({
        "name": name,
        "strokes": [[[float(x), float(y)] for x, y in s] for s in strokes],
        "image": [round(float(v), 6) for v in img.reshape(-1)],
    })

dest = pathlib.Path(__file__).resolve().parents[1] / "core/src/test/resources/raster_fixtures_local.json"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps({"generator": "ml/gujhw/raster.py", "fixtures": out}, separators=(",", ":")))
print(f"wrote {len(out)} fixtures to {dest}")
