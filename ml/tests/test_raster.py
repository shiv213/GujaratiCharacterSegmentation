import base64, json, math, os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gujhw.raster import BOX, SIZE, image_to_input, normalize_strokes, rasterize, to_uint8

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIX = os.path.join(REPO, "shared", "raster_fixtures.json")


def test_golden_fixtures():
    d = json.load(open(FIX))
    assert d["size"] == 64 and d["box"] == 52 and d["line_width"] == 3.0
    for c in d["cases"]:
        exp = np.frombuffer(base64.b64decode(c["expected_f32_b64"]), "<f4").reshape(64, 64)
        got = rasterize(c["strokes"])
        assert np.abs(got - exp).max() <= d["tolerance"], c["name"]
        assert abs(float(exp.sum()) - c["sum"]) < 1e-2


def test_shape_range_dtype():
    img = rasterize([[(0, 0), (10, 10)], [(10, 0)]])
    assert img.shape == (64, 64) and img.dtype == np.float32
    assert img.min() >= 0 and img.max() <= 1 and img.max() == 1.0


def test_bbox_fit_and_centering():
    # horizontal line: endpoints at x = 6 and 58, centered at y = 32
    (p,) = normalize_strokes([[(10, 5), (110, 5)]])
    assert np.allclose(p, [[6, 32], [58, 32]])
    img = rasterize([[(10, 5), (110, 5)]])
    rows = np.nonzero(img.max(1) > 0)[0]
    assert rows.min() >= 29 and rows.max() <= 34
    # full coverage on the centerline interior, symmetric rows
    assert img[31, 32] == pytest.approx(1.0) and img[32, 32] == pytest.approx(1.0)
    assert img[30, 32] == pytest.approx(img[33, 32])


def test_scale_translation_invariance():
    st = [[(0, 0), (3, 4), (7, 1)], [(2, 6)]]
    a = rasterize(st)
    b = rasterize([[(x * 37.5 + 1000, y * 37.5 - 50) for x, y in s] for s in st])
    assert np.abs(a - b).max() < 1e-4


def test_single_point_is_centered_dot():
    img = rasterize([[(5, 5)]])
    # center (32,32) lies on pixel corners; 4 central pixels have d = 0.707 -> coverage 1
    assert np.allclose(img[31:33, 31:33], 1.0)
    assert img.sum() == pytest.approx(rasterize([[(9, 9)]]).sum())
    assert (img > 0).sum() < 30


def test_line_width_profile():
    # vertical line at x=32 exactly: pixel centers 31.5/32.5 at d=0.5 -> 1, 30.5/33.5 d=1.5 -> 0.5
    img = rasterize([[(0, 0), (0, 10)]])
    row = img[32]
    assert row[31] == pytest.approx(1.0) and row[32] == pytest.approx(1.0)
    assert row[30] == pytest.approx(0.5) and row[33] == pytest.approx(0.5)
    assert row[29] == 0 and row[34] == 0


def test_image_to_input_roundtrip():
    # draw strokes big & thick as a "scan", convert back, compare with direct raster
    import cv2
    st = [[(20, 30), (100, 30)], [(60, 30), (60, 150), (30, 170)], [(120, 60), (125, 160)]]
    canvas = np.full((220, 180), 255, np.uint8)
    for s in st:
        cv2.polylines(canvas, [np.array(s, np.int32)], False, 0, thickness=9, lineType=cv2.LINE_AA)
    got = image_to_input(canvas)
    ref = rasterize(st)
    assert got.shape == (64, 64)
    # stroke width normalized: similar ink mass, high overlap
    assert 0.6 < got.sum() / ref.sum() < 1.5
    inter = np.minimum(got > 0.5, ref > 0.5).sum() / max((ref > 0.5).sum(), 1)
    assert inter > 0.5


def test_image_to_input_polarity_and_empty():
    blank = np.full((50, 50), 255, np.uint8)
    assert image_to_input(blank).sum() == 0
    img = np.zeros((80, 80), np.uint8)
    img[20:60, 38:42] = 255  # white ink on black
    out = image_to_input(img)
    assert out.max() == 1.0 and out[:, :20].sum() == 0


def test_to_uint8():
    assert to_uint8(np.array([0, 0.5, 1.0])).tolist() == [0, 128, 255]
