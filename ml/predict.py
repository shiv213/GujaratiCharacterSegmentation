"""Run the recognizer on an image or a strokes JSON and print the top-k.

    python ml/predict.py path/to/char.png
    python ml/predict.py strokes.json          # [[[x,y],...], ...]  or {"strokes": [...]}
    python ml/predict.py --backend onnx|coreml|torch --ckpt ml/runs/<run>/last.pt  input...
    python ml/predict.py --save-input out.png strokes.json   # also dump the 64x64 model input
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gujhw.raster import image_to_input, rasterize  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_input(path: str) -> np.ndarray:
    if path.lower().endswith(".json"):
        d = json.load(open(path))
        strokes = d["strokes"] if isinstance(d, dict) else d
        # accept [{"x":..,"y":..}] points too
        strokes = [[(p["x"], p["y"]) if isinstance(p, dict) else p for p in s] for s in strokes]
        return rasterize(strokes)
    return image_to_input(path)


class Runner:
    def __init__(self, backend: str, model_dir: str, ckpt: str | None):
        self.backend = backend
        self.labels = json.load(open(os.path.join(model_dir, "labels.json"), encoding="utf-8"))
        if backend == "onnx":
            import onnxruntime as ort
            self.sess = ort.InferenceSession(os.path.join(model_dir, "gujarati_hw.onnx"), providers=["CPUExecutionProvider"])
        elif backend == "coreml":
            import coremltools as ct
            self.m = ct.models.MLModel(os.path.join(model_dir, "GujaratiHW.mlpackage"))
        else:
            import torch
            from gujhw.model import build_model
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            self.labels = ck["labels"]
            self.m = build_model(len(self.labels), ck.get("arch", "base"))
            self.m.load_state_dict(ck["model"])
            self.m.eval()

    def logits(self, x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32)[None, None]
        if self.backend == "onnx":
            return self.sess.run(["logits"], {"image": x})[0][0]
        if self.backend == "coreml":
            return np.asarray(self.m.predict({"image": x})["logits"])[0]
        import torch
        with torch.no_grad():
            return self.m(torch.from_numpy(x)).numpy()[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--backend", default="onnx", choices=["onnx", "coreml", "torch"])
    ap.add_argument("--model-dir", default=os.path.join(REPO, "model"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--save-input", default=None)
    a = ap.parse_args()
    r = Runner(a.backend, a.model_dir, a.ckpt)
    for p in a.inputs:
        x = load_input(p)
        if a.save_input:
            from PIL import Image
            Image.fromarray((255 - x * 255).astype(np.uint8)).save(a.save_input)
        lo = r.logits(x)
        pr = np.exp(lo - lo.max())
        pr /= pr.sum()
        top = np.argsort(-pr)[: a.k]
        print(p + ": " + "  ".join(f"{r.labels[i]} {pr[i]:.3f}" for i in top))


if __name__ == "__main__":
    main()
