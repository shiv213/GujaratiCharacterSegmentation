"""Generate apps/ios/Tests/Resources/coreml_parity.json: stroke inputs for a few characters plus the
Python reference top-5 (Core ML via coremltools, and ONNX) so the Swift CoreMLRecognizer can be
checked against Python on identical strokes.

    ml/.venv/bin/python apps/ios/scripts/make_parity_fixture.py

Strokes come from the synthetic stroke cache (data/synth/strokes_v1.pkl.gz), preferring a HELD-OUT
font family, scaled to ~300 pt like a finger drawing on the pad, with mild augmentation for a few.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "ml"))
from gujhw.raster import rasterize  # noqa: E402
from gujhw.synth import HELDOUT_FAMILIES, augment_strokes, load_cache  # noqa: E402
from predict import Runner  # noqa: E402

LABELS = ["ક", "ગ", "મ", "ર", "૨", "પ", "૫", "ચ", "ય", "અ", "ળ", "૭", "કિ", "કી"]
OUT = os.path.join(REPO, "apps", "ios", "Tests", "Resources", "coreml_parity.json")


def main():
    cache = load_cache()
    fonts = sorted(cache["fonts"], key=lambda f: (f["family"] not in HELDOUT_FAMILIES, f["key"]))
    model_dir = os.path.join(REPO, "model")
    coreml = Runner("coreml", model_dir, None)
    onnx = Runner("onnx", model_dir, None)
    rng = np.random.default_rng(7)
    cases = []
    for lab in LABELS:
        font = next((f for f in fonts if lab in f["strokes"]), None)
        if font is None:
            print("no strokes for", lab)
            continue
        for variant in ("clean", "aug"):
            st = [np.asarray(p, np.float64) for p in font["strokes"][lab]]
            if variant == "aug":
                st = [np.asarray(p, np.float64) for p in augment_strokes(st, rng, 0.6)]
            st = [p * 280 + 30 for p in st]  # unit box -> ~pad points
            strokes = [[[round(float(x), 2), round(float(y), 2)] for x, y in p] for p in st]
            x = rasterize(strokes)
            case = {"name": f"{lab}-{variant}-{font['family']}", "label": lab, "strokes": strokes}
            for name, r in (("coreml", coreml), ("onnx", onnx)):
                lo = r.logits(x).astype(np.float64)
                pr = np.exp(lo - lo.max()); pr /= pr.sum()
                top = np.argsort(-pr)[:5]
                case[f"{name}_top5"] = [r.labels[i] for i in top]
                case[f"{name}_probs"] = [round(float(pr[i]), 5) for i in top]
            print(case["name"], case["coreml_top5"], case["coreml_probs"][:2])
            cases.append(case)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"generated_by": "apps/ios/scripts/make_parity_fixture.py", "cases": cases},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", OUT, len(cases))


if __name__ == "__main__":
    main()
