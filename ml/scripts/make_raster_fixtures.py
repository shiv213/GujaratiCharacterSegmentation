"""Generate shared/raster_fixtures.json: golden stroke -> 64x64 outputs of the reference
rasterizer, for verifying the iOS / Android ports.

Each case: strokes (list of list of [x, y]), expected = base64 of 4096 little-endian
float32 values, row-major (row = y, col = x), 0 = background, 1 = ink. Ports should
match with max abs diff <= `tolerance`.
"""
import base64, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gujhw.raster import rasterize

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def cases():
    yield "single_tap", [[[120.0, 300.0]]]
    yield "horizontal_line", [[[10, 50], [110, 50]]]
    yield "vertical_line_zero_width", [[[5, 0], [5, 200]]]
    yield "diagonal", [[[0, 0], [30, 40]]]
    yield "two_points_same_location", [[[3, 3], [3, 3]]]
    yield "circle_plus_dot", [[[200 + 80 * math.cos(t / 20 * 2 * math.pi), 200 + 80 * math.sin(t / 20 * 2 * math.pi)] for t in range(21)],
                              [[200, 60]]]
    # a hand-drawn-like 'ક' (3 strokes, screen points, y down)
    yield "ka_like", [
        [[60, 120], [90, 100], [130, 98], [170, 110]],
        [[115, 60], [118, 120], [112, 180], [95, 205], [80, 200], [85, 180]],
        [[120, 130], [150, 150], [175, 185], [190, 215]],
    ]
    yield "wide_aspect", [[[0, 0], [1000, 10], [2000, 0]], [[1000, -40]]]
    yield "fractional_coords", [[[0.013, 0.021], [0.4, 0.33], [0.71, 0.05]], [[0.2, 0.6], [0.25, 0.62]]]


def main():
    out = {
        "contract_version": 1,
        "description": __doc__.strip(),
        "algorithm": "bbox over all points; s=max(w,h) (1 if <1e-6); scale=52/s; px=(x-minX)*scale+(64-w*scale)/2, "
                     "py likewise; pixel (col i,row j) center=(i+0.5,j+0.5); d=min distance to any segment "
                     "(single-point stroke = degenerate segment); value=clamp(2.0-d,0,1) i.e. radius 1.5 + 0.5 px ramp",
        "size": 64, "box": 52, "line_width": 3.0, "tolerance": 1e-3,
        "cases": [],
    }
    for name, st in cases():
        img = rasterize(st).astype("<f4")
        out["cases"].append({
            "name": name, "strokes": st,
            "expected_f32_b64": base64.b64encode(img.tobytes()).decode(),
            "sum": round(float(img.sum()), 4), "nonzero": int((img > 0).sum()),
        })
    p = os.path.join(REPO, "shared", "raster_fixtures.json")
    json.dump(out, open(p, "w"), indent=1)
    print("wrote", p, os.path.getsize(p), "bytes,", len(out["cases"]), "cases")


if __name__ == "__main__":
    main()
