#!/usr/bin/env python3
"""Generate core/src/test/resources/predict_golden.json: stroke inputs + Python top-5.

fp32 results come from `ml/predict.py` (subprocess, as the reference CLI); int8 results from
onnxruntime directly on model/gujarati_hw.int8.onnx with the same rasterizer.
Stroke inputs are font-skeleton strokes from data/synth/strokes_v1.pkl.gz (one font per label),
rounded to 2 decimals so Kotlin (float32 points) and numpy see the same coordinates.

Usage (repo root):  ml/.venv/bin/python apps/android/scripts/gen_predict_golden.py
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ml"))
from gujhw.raster import rasterize  # noqa: E402
from gujhw.synth import load_cache  # noqa: E402
import onnxruntime as ort  # noqa: E402

LABELS = ["ક", "ર", "૨", "પ", "૫", "ચ", "અ", "કિ", "મ", "ળ", "જ્ઞ", "૭"]
K = 5
PY = sys.executable

cache = load_cache()
fonts = [f for f in cache["fonts"] if f["family"] in ("notosansgujarati", "anekgujarati", "muktavaani")] or cache["fonts"]
labels_model = json.load(open(ROOT / "model/labels.json", encoding="utf-8"))
int8 = ort.InferenceSession(str(ROOT / "model/gujarati_hw.int8.onnx"), providers=["CPUExecutionProvider"])

cases = []
for i, lab in enumerate(LABELS):
    font = next((f for f in fonts[i % len(fonts):] + fonts if lab in f["strokes"]), None)
    if font is None:
        print("no strokes for", lab)
        continue
    strokes = [[[round(float(x), 2), round(float(y), 2)] for x, y in s] for s in font["strokes"][lab]]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"strokes": strokes}, fh)
        path = fh.name
    out = subprocess.run([PY, str(ROOT / "ml/predict.py"), "-k", str(K), path],
                         capture_output=True, text=True, check=True).stdout.strip()
    # "<path>: ક 0.912  ખ 0.031  ..."
    body = out.split(": ", 1)[1]
    fp32 = [{"label": m.group(1), "p": float(m.group(2))} for m in re.finditer(r"(\S+) ([0-9.]+)", body)]

    x = rasterize(strokes).astype(np.float32)[None, None]
    lo = int8.run(["logits"], {"image": x})[0][0]
    pr = np.exp(lo - lo.max()); pr /= pr.sum()
    top = np.argsort(-pr, kind="stable")[:K]
    q = [{"label": labels_model[j], "p": round(float(pr[j]), 6)} for j in top]
    cases.append({"name": f"{lab}@{font['key']}", "truth": lab, "strokes": strokes, "fp32_top5": fp32, "int8_top5": q})
    print(f"{lab}: fp32 {[c['label'] for c in fp32]}  int8 {[c['label'] for c in q]}")

dest = pathlib.Path(__file__).resolve().parents[1] / "core/src/test/resources/predict_golden.json"
dest.write_text(json.dumps({"k": K, "onnxruntime_python": ort.__version__, "cases": cases}, ensure_ascii=False))
print("wrote", len(cases), "cases to", dest)
