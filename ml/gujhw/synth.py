"""Synthetic handwriting-like data from fonts.

Pipeline: HarfBuzz-shaped glyph render -> skeleton -> pen strokes (cached once per
font instance x label) -> stroke-level augmentation -> contract rasterizer ->
optional mild image-level augmentation (elastic/affine).

Build the cache:   python -m gujhw.synth build      (writes data/synth/strokes_v1.pkl.gz)
Preview samples:   python -m gujhw.synth preview    (writes ml/runs/synth_preview.png)
"""
from __future__ import annotations

import gzip
import json
import math
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .fonts import REPO, FontSpec, GlyphRenderer, discover_fonts
from .raster import BOX, SIZE, rasterize, normalize_strokes, rasterize_pixels
from .strokes import _rdp, glyph_to_strokes

CACHE = os.path.join(REPO, "data", "synth", "strokes_v1.pkl.gz")
CHARSET = os.path.join(REPO, "shared", "charset.json")
# Held-out font families for validation (never used for training in eval runs).
HELDOUT_FAMILIES = ["hindvadodara", "notoserifgujarati", "kohinoorgujarati"]


def load_charset(tier: int = 2) -> list[str]:
    d = json.load(open(CHARSET, encoding="utf-8"))
    return [c["label"] for c in d["classes"] if c["tier"] <= tier]


# ---------------------------------------------------------------------------
# cache building
# ---------------------------------------------------------------------------

def _trace_font(args):
    spec, labels = args
    g = GlyphRenderer(spec)
    out = {}
    for lab in labels:
        try:
            a, ok = g.render(lab, 128)
            if not ok:
                continue
            if max(a.shape) < 90:  # small marks: re-render bigger for a clean skeleton
                a, ok = g.render(lab, 128 * 110 / max(a.shape))
                if not ok:
                    continue
            st = glyph_to_strokes(a)
            if st:
                out[lab] = [p.astype(np.float16) for p in st]
        except Exception as e:  # pragma: no cover
            print("trace fail", spec.key, lab, e, file=sys.stderr)
    return spec, out


def build_cache(path: str = CACHE, max_instances: int = 3, workers: int = 14):
    labels = load_charset(2)
    specs = discover_fonts(max_instances_per_family=max_instances)
    print(f"{len(specs)} font instances in {len({s.family for s in specs})} families")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    entries = []
    with ProcessPoolExecutor(workers) as ex:
        for spec, out in ex.map(_trace_font, [(s, labels) for s in specs]):
            print(f"  {spec.key}: {len(out)}/{len(labels)} labels")
            entries.append({"family": spec.family, "key": spec.key, "path": spec.path, "strokes": out})
    with gzip.open(path, "wb") as fh:
        pickle.dump({"labels": labels, "fonts": entries}, fh, protocol=4)
    print("wrote", path, os.path.getsize(path) // 1024, "KB")


def load_cache(path: str = CACHE):
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------------------
# stroke augmentation
# ---------------------------------------------------------------------------

def _resample(p: np.ndarray, step: float) -> np.ndarray:
    if len(p) < 2:
        return p
    seg = np.hypot(*np.diff(p, axis=0).T)
    L = seg.sum()
    if L < 1e-9:
        return p[:1]
    n = max(2, int(math.ceil(L / step)) + 1)
    t = np.concatenate([[0], np.cumsum(seg)])
    u = np.linspace(0, L, n)
    return np.stack([np.interp(u, t, p[:, 0]), np.interp(u, t, p[:, 1])], 1)


def _smooth_noise(n: int, rng, sigma: float, corr: int) -> np.ndarray:
    z = rng.normal(0, 1, (n + 2 * corr, 2))
    if corr > 0:
        k = np.hanning(2 * corr + 1)
        k /= np.sqrt((k ** 2).sum())
        z = np.stack([np.convolve(z[:, d], k, mode="same") for d in range(2)], 1)
    return z[corr:corr + n] * sigma


def augment_strokes(strokes, rng: np.random.Generator, strength: float = 1.0):
    """strokes: list of (n,2) arrays in ~unit box. Returns new list (float64)."""
    S = [np.asarray(p, np.float64) for p in strokes]
    lengths = [np.hypot(*np.diff(p, axis=0).T).sum() if len(p) > 1 else 0.0 for p in S]
    total = sum(lengths) + 1e-9
    k = strength

    # occasionally drop a tiny fragment (skeleton noise / serif remnants) - never dots
    if len(S) > 1 and rng.random() < 0.15 * k:
        small = [i for i, (p, L) in enumerate(zip(S, lengths)) if len(p) > 1 and L < 0.04 * total]
        if small:
            i = small[rng.integers(len(small))]
            S.pop(i)
            lengths.pop(i)

    out = []
    for p, L in zip(S, lengths):
        if len(p) == 1:
            c = p[0]
            r = rng.random()
            if r < 0.5 * k:
                # tiny scribble instead of a perfect tap
                m = rng.integers(2, 5)
                q = c + rng.normal(0, 0.012, (m, 2))
                out.append(q)
            else:
                out.append(p.copy())
            continue
        p = _resample(p, 0.012)
        # end trimming / extension
        if rng.random() < 0.25 * k and len(p) > 6:
            for end in (0, 1):
                if rng.random() < 0.5:
                    f = rng.uniform(-0.06, 0.08)  # negative = extend
                    m = int(abs(f) * len(p))
                    if m < 1:
                        continue
                    if f > 0 and len(p) - m > 3:
                        p = p[m:] if end == 0 else p[:-m]
                    elif f < 0:
                        if end == 0:
                            d = p[0] - p[min(3, len(p) - 1)]
                            d /= (np.hypot(*d) + 1e-9)
                            ext = p[0] + d[None] * 0.012 * np.arange(m, 0, -1)[:, None]
                            p = np.concatenate([ext, p], 0)
                        else:
                            d = p[-1] - p[max(-4, -len(p))]
                            d /= (np.hypot(*d) + 1e-9)
                            ext = p[-1] + d[None] * 0.012 * np.arange(1, m + 1)[:, None]
                            p = np.concatenate([p, ext], 0)
        # per-point smooth jitter (wobble)
        p = p + _smooth_noise(len(p), rng, 0.006 * k, corr=int(rng.integers(2, 8)))
        p = p + rng.normal(0, 0.0015 * k, p.shape)
        # per-stroke similarity transform about its centroid
        c = p.mean(0)
        th = rng.normal(0, math.radians(4) * k)
        sc = math.exp(rng.normal(0, 0.05 * k))
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) * sc
        p = (p - c) @ R.T + c + rng.normal(0, 0.015 * k, 2)
        out.append(p)

    allp = np.concatenate(out, 0)
    ctr = (allp.min(0) + allp.max(0)) / 2

    # smooth global random warp (sum of random low-frequency sinusoids)
    def warp(P):
        D = np.zeros_like(P)
        for _ in range(3):
            f = rng.normal(0, 1.6, 2)
            ph = rng.uniform(0, 2 * math.pi)
            a = rng.normal(0, 0.022 * k, 2)
            D += a[None] * np.sin((P - ctr) @ f * 2 * math.pi / 2 + ph)[:, None]
        return P + D

    # global affine: rotation, slant (shear), aspect
    th = rng.normal(0, math.radians(6) * k)
    sh = rng.normal(0, 0.16 * k)
    ax = math.exp(rng.normal(0, 0.12 * k))
    A = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ \
        np.array([[1, sh], [0, 1]]) @ np.diag([ax, 1 / math.sqrt(ax)])
    res = []
    for p in out:
        q = warp(p)
        q = (q - ctr) @ A.T
        if len(q) > 2:
            q = _rdp(q, 0.0025)
        res.append(q)
    return res


def augment_image(img: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Mild elastic + affine on a 64x64 float image."""
    import cv2
    H, W = img.shape
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    alpha = rng.uniform(0.5, 2.0) * strength
    sig = rng.uniform(4, 8)
    dx = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sig)
    dy = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sig)
    dx *= alpha / (np.abs(dx).max() + 1e-6)
    dy *= alpha / (np.abs(dy).max() + 1e-6)
    th = rng.normal(0, 3 * strength)
    sc = rng.uniform(0.92, 1.04)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), th, sc)
    M[:, 2] += rng.normal(0, 1.0 * strength, 2)
    Minv = cv2.invertAffineTransform(M)
    mx = Minv[0, 0] * xs + Minv[0, 1] * ys + Minv[0, 2] + dx
    my = Minv[1, 0] * xs + Minv[1, 1] * ys + Minv[1, 2] + dy
    out = cv2.remap(img.astype(np.float32), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    return np.clip(out, 0, 1)


def make_sample(strokes, rng: np.random.Generator, strength: float = 1.0, p_image_aug: float = 0.3):
    st = augment_strokes(strokes, rng, strength) if strength > 0 else [np.asarray(p, np.float64) for p in strokes]
    img = rasterize(st)
    if strength > 0 and rng.random() < p_image_aug:
        img = augment_image(img, rng, strength)
    return img


# ---------------------------------------------------------------------------
# torch datasets
# ---------------------------------------------------------------------------

class SynthIndex:
    """Index of (font entry, label) pairs available per class."""

    def __init__(self, cache, labels: list[str], families_include=None, families_exclude=None):
        self.labels = labels
        lab2i = {l: i for i, l in enumerate(labels)}
        self.per_class = [[] for _ in labels]
        self.fonts = []
        for e in cache["fonts"]:
            if families_include is not None and e["family"] not in families_include:
                continue
            if families_exclude is not None and e["family"] in families_exclude:
                continue
            fi = len(self.fonts)
            self.fonts.append(e)
            for lab, st in e["strokes"].items():
                if lab in lab2i:
                    self.per_class[lab2i[lab]].append((fi, lab))
        self.families = sorted({e["family"] for e in self.fonts})

    def strokes(self, item):
        fi, lab = item
        return self.fonts[fi]["strokes"][lab]


try:
    import torch
    from torch.utils.data import Dataset

    class SynthDataset(Dataset):
        """On-the-fly augmented samples, class-balanced. Length = epoch size."""

        def __init__(self, index: SynthIndex, epoch_size: int, strength: float = 1.0,
                     p_image_aug: float = 0.3, seed: int = 0):
            self.index = index
            self.n = epoch_size
            self.strength = strength
            self.p_image_aug = p_image_aug
            self.seed = seed
            self.classes = [i for i, lst in enumerate(index.per_class) if lst]
            self._rng = None

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            if self._rng is None:
                info = torch.utils.data.get_worker_info()
                wid = info.id if info else 0
                self._rng = np.random.default_rng([self.seed, wid, int(torch.initial_seed() % 2**31)])
            rng = self._rng
            c = self.classes[i % len(self.classes)] if rng.random() < 0.5 else \
                self.classes[rng.integers(len(self.classes))]
            lst = self.index.per_class[c]
            item = lst[rng.integers(len(lst))]
            st = self.index.strokes(item)
            s = self.strength * rng.uniform(0.5, 1.3)
            img = make_sample(st, rng, s, self.p_image_aug)
            return torch.from_numpy(img)[None], c

    class ArrayDataset(Dataset):
        def __init__(self, X: np.ndarray, y: np.ndarray):
            self.X, self.y = X, y

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            return torch.from_numpy(self.X[i].astype(np.float32) / 255.0)[None], int(self.y[i])
except ImportError:  # pragma: no cover
    pass


def _gen_fixed(args):
    items, strokes_list, seed, strength = args
    rng = np.random.default_rng(seed)
    out = []
    for st in strokes_list:
        img = make_sample(st, rng, strength, p_image_aug=0.3 if strength > 0 else 0)
        out.append(np.clip(np.round(img * 255), 0, 255).astype(np.uint8))
    return out


def build_fixed_set(index: SynthIndex, reps: int, strength: float, seed: int, workers: int = 14):
    """Deterministic evaluation set: every (font, class) x reps. Returns uint8 X, int y."""
    items, ys, sts = [], [], []
    for c, lst in enumerate(index.per_class):
        for it in lst:
            for r in range(reps):
                items.append(it)
                ys.append(c)
                sts.append(index.strokes(it))
    chunks = 64
    parts = [(None, sts[i::chunks], seed * 1000 + i, strength) for i in range(chunks)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_gen_fixed, parts))
    X = np.zeros((len(ys), SIZE, SIZE), np.uint8)
    for i in range(chunks):
        X[i::chunks] = np.stack(res[i]) if res[i] else X[i::chunks]
    return X, np.asarray(ys, np.int64)


# ---------------------------------------------------------------------------

def preview(path=os.path.join(REPO, "ml", "runs", "synth_preview.png"), n_labels=24, n_aug=12, seed=0):
    from PIL import Image
    cache = load_cache()
    labels = cache["labels"]
    idx = SynthIndex(cache, labels)
    rng = np.random.default_rng(seed)
    pick = ["અ", "ઇ", "ક", "ક્ષ", "જ્ઞ", "શ્ર", "ૐ", "ા", "િ", "ં", "ઃ", "૫", "કિ", "કી", "કુ", "ખો", "ગં", "રુ", "રૂ",
            "હૃ" if "હૃ" in labels else "હુ", "ક્ષિ", "શ્રી", "ઞ", "ળૌ"][:n_labels]
    rows = []
    for lab in pick:
        c = labels.index(lab)
        lst = idx.per_class[c]
        row = []
        for j in range(n_aug):
            it = lst[rng.integers(len(lst))]
            img = make_sample(idx.strokes(it), rng, 0.0 if j == 0 else rng.uniform(0.5, 1.3))
            row.append(np.pad(img, 1, constant_values=0.3))
        rows.append(np.concatenate(row, 1))
    sheet = 1 - np.concatenate(rows, 0)
    Image.fromarray((sheet * 255).astype(np.uint8)).save(path)
    print("wrote", path)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        build_cache()
    elif cmd == "preview":
        preview()
