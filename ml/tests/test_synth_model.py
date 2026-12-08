import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gujhw.model import build_model, count_params
from gujhw.strokes import glyph_to_strokes
from gujhw.synth import augment_strokes, load_charset, make_sample


def test_charset_sizes():
    assert len(load_charset(1)) == 81 and len(load_charset(2)) == 499


def test_glyph_to_strokes_simple_shapes():
    import cv2
    img = np.zeros((120, 120), np.float32)
    cv2.circle(img, (60, 60), 40, 1.0, 8)
    st = glyph_to_strokes(img)
    assert len(st) == 1 and len(st[0]) > 8  # one closed loop
    dot = np.zeros((50, 50), np.float32)
    cv2.circle(dot, (25, 25), 8, 1.0, -1)
    st = glyph_to_strokes(dot)
    assert len(st) == 1 and len(st[0]) == 1  # a dot becomes a single-point stroke


def test_augment_and_sample():
    rng = np.random.default_rng(0)
    st = [np.array([[0, 0], [0.5, 0.2], [1, 0]], np.float32), np.array([[0.5, 1.0]], np.float32)]
    out = augment_strokes(st, rng)
    assert len(out) >= 1
    img = make_sample(st, rng)
    assert img.shape == (64, 64) and 0 <= img.min() and img.max() <= 1


@pytest.mark.parametrize("arch", ["small", "base"])
def test_model_shapes(arch):
    m = build_model(499, arch).eval()
    assert 0.5e6 < count_params(m) < 3e6
    with torch.no_grad():
        y = m(torch.zeros(2, 1, 64, 64))
    assert y.shape == (2, 499)


def test_test_samples_never_in_train(tmp_path, monkeypatch):
    import gujhw.datasets as D
    from PIL import Image
    root = tmp_path / "collected"
    (root / "a").mkdir(parents=True)
    for n in ["t1.png", "t2.png", "x.png"]:
        im = np.full((40, 40), 255, np.uint8); im[10:30, 18:22] = 0
        Image.fromarray(im).save(root / "a" / n)
    (root / "labels.json").write_text('{"a": "ક"}')
    (root / "index.csv").write_text("path,split\na/t1.png,test\na/t2.png,train\n")
    monkeypatch.setattr(D, "RAW", str(tmp_path))
    d = D.load_real("collected", rebuild=True, workers=1)
    sp = dict(zip(d["path"], d["split"]))
    assert sp == {"a/t1.png": "test", "a/t2.png": "train", "a/x.png": "test"}
    X, y = D.real_arrays(["collected"], ["ક"], "train")
    assert len(y) == 1
