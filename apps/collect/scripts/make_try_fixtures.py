"""Generate handwriting-like stroke fixtures with known labels for the /try parity + e2e tests.

    ml/.venv/bin/python apps/collect/scripts/make_try_fixtures.py

Takes font-skeleton strokes from the ML synth cache (data/synth/strokes_v1.pkl.gz), applies the
training-time handwriting augmentation, maps them onto a 320x320 pad with timestamps, and keeps
only samples the current int8 model classifies correctly (top-1). Output:
apps/collect/test/fixtures/try_strokes.json  [{label, strokes: [[[x,y,t],...],...]}]
"""
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "ml"))
from gujhw.raster import rasterize  # noqa: E402
from gujhw.synth import augment_strokes, load_cache  # noqa: E402

LABELS = ["ક", "ગ", "મ", "અ", "લ", "૩", "કા", "શ્ર", "જ", "ઘ", "ર", "૭"]
OUT = os.path.join(REPO, "apps", "collect", "test", "fixtures", "try_strokes.json")


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession(os.path.join(REPO, "model", "gujarati_hw.int8.onnx"), providers=["CPUExecutionProvider"])
    labels = json.load(open(os.path.join(REPO, "model", "labels.json"), encoding="utf-8"))
    cache = load_cache()
    fonts = [f for f in cache["fonts"] if f["family"] in ("muktavaani", "notosansgujarati", "baloobhai", "rasa")]
    rng = np.random.default_rng(7)
    out = []
    for lab in LABELS:
        for attempt in range(12):
            f = fonts[rng.integers(len(fonts))]
            if lab not in f["strokes"]:
                continue
            st = augment_strokes([np.asarray(p, np.float64) for p in f["strokes"][lab]], rng, 0.7)
            allp = np.concatenate(st)
            mn, mx = allp.min(0), allp.max(0)
            s = 220 / max(mx - mn)
            off = (320 - (mx - mn) * s) / 2
            t, strokes = 0, []
            for p in st:
                q = (p - mn) * s + off
                pts = []
                for x, y in q:
                    pts.append([round(float(x), 1), round(float(y), 1), t])
                    t += 12
                strokes.append(pts)
                t += 180
            x = rasterize([[(a, b) for a, b, _ in s_] for s_ in strokes]).astype(np.float32)[None, None]
            lo = sess.run(["logits"], {"image": x})[0][0]
            if labels[int(np.argmax(lo))] == lab:
                out.append({"label": lab, "font": f["family"], "strokes": strokes})
                break
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(out)}/{len(LABELS)} fixtures -> {os.path.relpath(OUT, REPO)}: {' '.join(o['label'] for o in out)}")


if __name__ == "__main__":
    main()
