"""Generic loader for real offline datasets in ImageFolder-like layout:

    data/raw/<dataset>/<folder>/*.png|jpg
    data/raw/<dataset>/labels.json   {folder: charset label}   (optional: folder name = label)
    data/raw/<dataset>/split.json    {"<folder>/<file>": "train"|"val"} (optional; default hash 15% val)

Images are converted to the contract domain with raster.image_to_input() and cached
as data/raw/<dataset>/cache_v1.npz (uint8 64x64, compact).
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .raster import image_to_input, to_uint8

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(REPO, "data", "raw")
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
CACHE_NAME = "cache_v1.npz"


def _convert(path):
    try:
        return to_uint8(image_to_input(path))
    except Exception:
        return None


def list_datasets():
    if not os.path.isdir(RAW):
        return []
    return sorted(d for d in os.listdir(RAW)
                  if not d.startswith("_") and os.path.isfile(os.path.join(RAW, d, "labels.json")))


def load_real(name: str, rebuild: bool = False, workers: int = 14):
    """Returns dict(X uint8 [n,64,64], label str array, split str array, path str array)."""
    root = os.path.join(RAW, name)
    cache = os.path.join(root, CACHE_NAME)
    if os.path.exists(cache) and not rebuild:
        z = np.load(cache, allow_pickle=False)
        return {k: z[k] for k in z.files}
    lab_map_path = os.path.join(root, "labels.json")
    lab_map = json.load(open(lab_map_path, encoding="utf-8")) if os.path.exists(lab_map_path) else None
    split_path = os.path.join(root, "split.json")
    split = json.load(open(split_path)) if os.path.exists(split_path) else {}
    # index.csv (in-app collection export) may carry a per-sample split; it wins over split.json
    idx_path = os.path.join(root, "index.csv")
    strict = os.path.exists(idx_path)
    if strict:
        import csv
        for row in csv.DictReader(open(idx_path, encoding="utf-8")):
            if row.get("path"):
                split[row["path"]] = row.get("split") or "test"
    paths, labels, splits = [], [], []
    for folder in sorted(os.listdir(root)):
        fd = os.path.join(root, folder)
        if not os.path.isdir(fd):
            continue
        lab = lab_map.get(folder) if lab_map else folder
        if lab is None:
            continue
        for f in sorted(os.listdir(fd)):
            if not f.lower().endswith(IMG_EXT):
                continue
            rel = f"{folder}/{f}"
            paths.append(os.path.join(fd, f))
            labels.append(lab)
            if rel in split:
                sp = split[rel]
                # anything not explicitly train/val (e.g. is_test samples) is "test": never trained on
                splits.append(sp if sp in ("train", "val") else "test")
            elif strict:
                splits.append("test")  # unlisted samples of a strictly-indexed dataset: never train
            else:
                h = hashlib.md5(rel.encode()).hexdigest()
                splits.append("val" if int(h[:8], 16) / 0xFFFFFFFF < 0.15 else "train")
    with ProcessPoolExecutor(workers) as ex:
        imgs = list(ex.map(_convert, paths, chunksize=64))
    ok = [i for i, im in enumerate(imgs) if im is not None]
    out = {
        "X": np.stack([imgs[i] for i in ok]) if ok else np.zeros((0, 64, 64), np.uint8),
        "label": np.array([labels[i] for i in ok]),
        "split": np.array([splits[i] for i in ok]),
        "path": np.array([os.path.relpath(paths[i], root) for i in ok]),
    }
    np.savez_compressed(cache, **out)
    return out


def real_arrays(names, class_labels, split: str):
    """Concatenate datasets -> (X uint8, y int64), keeping only labels in class_labels.
    Only samples whose split equals `split` exactly are returned ("test" never matches train/val)."""
    lab2i = {l: i for i, l in enumerate(class_labels)}
    Xs, ys = [], []
    for n in names:
        d = load_real(n)
        m = (d["split"] == split) & np.array([l in lab2i for l in d["label"]], bool)
        Xs.append(d["X"][m])
        ys.append(np.array([lab2i[l] for l in d["label"][m]], np.int64))
    if not Xs:
        return np.zeros((0, 64, 64), np.uint8), np.zeros((0,), np.int64)
    return np.concatenate(Xs), np.concatenate(ys)


if __name__ == "__main__":
    import sys
    for n in (sys.argv[1:] or list_datasets()):
        d = load_real(n, rebuild=True)
        print(n, d["X"].shape, "classes", len(set(d["label"])), "val", int((d["split"] == "val").sum()))
