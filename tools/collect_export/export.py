#!/usr/bin/env python3
"""Pull crowdsourced stroke samples from the web collector and turn them into training data.

    # token from env or from apps/collect/.env.local (EXPORT_TOKEN=..., COLLECT_URL=...)
    ml/.venv/bin/python tools/collect_export/export.py
    ml/.venv/bin/python tools/collect_export/export.py --no-raster          # NDJSON only
    ml/.venv/bin/python tools/collect_export/export.py --import-app ~/Downloads/gujaratihw-samples.json

Outputs (data/raw/ is gitignored):
    data/raw/collected/samples.ndjson     canonical gujhw.sample.v1 rows (shared/STROKE_FORMAT.md)
    data/raw/collected/<label>/<id>.png   64x64 contract rasterization (ml/gujhw/raster.py), dark ink on white
    data/raw/collected/labels.json        {folder: label}  (ml/gujhw/datasets.py layout)
    data/raw/collected/split.json         {"<folder>/<file>": "train"|"val"}  -- split BY WRITER
    data/raw/collected/index.csv          id,label,writer_id,split,... one row per sample
    data/raw/collected/contract_64.npz    X uint8 [n,64,64] (255 = ink, exact contract domain), label, writer_id, split, id

Only the standard library is needed for the NDJSON step; rasterization needs numpy + pillow
(use ml/.venv/bin/python). Test samples (is_test) are excluded unless --include-test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import urllib.request
import uuid
from datetime import datetime, timezone

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "data", "raw", "collected")
ENV_FILE = os.path.join(REPO, "apps", "collect", ".env.local")
DEFAULT_URL = "https://collect-production-4664ee44.up.railway.app"
VAL_FRACTION = 0.15


def read_env_file(path: str) -> dict:
    env = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def fetch_ndjson(url: str, token: str, include_test: bool, dest: str) -> int:
    q = "?include_test=1" if include_test else ""
    req = urllib.request.Request(f"{url.rstrip('/')}/api/export{q}", headers={
        "Authorization": f"Bearer {token}", "User-Agent": "gujhw-export/1"})
    tmp = dest + ".part"
    n = 0
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "w", encoding="utf-8") as f:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            json.loads(line)  # validate
            f.write(line + "\n")
            n += 1
    os.replace(tmp, dest)
    return n


# ---------------------------------------------------------------- app imports
def convert_app_file(path: str) -> list[dict]:
    """Convert an iOS (gujaratihw.sample.v1 array) or Android (gujhw-samples) export to canonical rows."""
    data = json.load(open(path, encoding="utf-8"))
    writer = str(uuid.uuid5(uuid.NAMESPACE_URL, "gujhw-app-import:" + os.path.abspath(path)))
    rows = []
    if isinstance(data, dict) and data.get("format") == "gujhw-samples":  # Android
        for s in data.get("samples", []):
            rows.append({
                "schema": "gujhw.sample.v1", "id": s["id"], "kind": "char", "label": s["label"],
                "codepoints": s.get("codepoints"), "prompt_id": None,
                "strokes": [[[p[0], p[1], int(round(p[2])) if len(p) > 2 else 0, None] for p in st] for st in s["strokes"]],
                "canvas": {"width": s["pad"]["width"], "height": s["pad"]["height"], "dpr": None},
                "pointer_type": "unknown", "prompted_at": None, "created_at": s.get("created_at"),
                "writer_id": writer, "session_id": None, "source": "android",
                "client": {"ua_family": "Android app", "device_class": None, "app_version": s.get("app_version")},
                "is_test": False, "writer_profile": {},
            })
    else:  # iOS: JSON array of gujaratihw.sample.v1 objects (t in seconds)
        items = data if isinstance(data, list) else [data]
        for s in items:
            if s.get("schema") != "gujaratihw.sample.v1":
                raise SystemExit(f"{path}: unrecognized sample format")
            rows.append({
                "schema": "gujhw.sample.v1", "id": s["id"].lower(), "kind": "char", "label": s["label"],
                "codepoints": s.get("codepoints"), "prompt_id": None,
                "strokes": [[[p[0], p[1], int(round((p[2] if len(p) > 2 else 0) * 1000)), None] for p in st] for st in s["strokes"]],
                "canvas": {"width": s["canvas"].get("width"), "height": s["canvas"].get("height"), "dpr": None},
                "pointer_type": "unknown", "prompted_at": None, "created_at": s.get("created"),
                "writer_id": writer, "session_id": None, "source": "ios",
                "client": {"ua_family": "iOS app", "device_class": "tablet" if "iPad" in s.get("device", "") else "phone", "app_version": None},
                "is_test": False, "writer_profile": {},
            })
    return rows


# ---------------------------------------------------------------- rasterize
def writer_split(writer_id: str) -> str:
    h = int(hashlib.sha1(("split:" + writer_id).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < VAL_FRACTION else "train"


def load_rows(paths: list[str], include_test: bool) -> list[dict]:
    seen, rows = set(), []
    for p in paths:
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r["id"] in seen or (r.get("is_test") and not include_test):
                continue
            seen.add(r["id"])
            rows.append(r)
    return rows


def build_dataset(rows: list[dict], raster: bool) -> None:
    np = Image = rasterize = None
    if raster:
        try:
            sys.path.insert(0, os.path.join(REPO, "ml"))
            import numpy as np  # noqa: F811
            from PIL import Image  # noqa: F811
            from gujhw.raster import rasterize  # noqa: F811
        except ImportError as e:
            print(f"! rasterization skipped ({e}); run with ml/.venv/bin/python", file=sys.stderr)
            raster = False

    labels_json, split_json, X, meta = {}, {}, [], []
    with open(os.path.join(OUT, "index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "writer_id", "split", "path", "source", "pointer_type", "tier", "n_strokes",
                    "created_at", "native", "handedness", "age_band", "input"])
        for r in rows:
            folder = r["label"]
            rel = f"{folder}/{r['id']}.png"
            split = writer_split(r["writer_id"])
            prof = r.get("writer_profile") or {}
            if raster:
                strokes = [[(p[0], p[1]) for p in st] for st in r["strokes"] if st]
                img = rasterize(strokes)  # float32 64x64, 1.0 = ink
                u8 = np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)
                os.makedirs(os.path.join(OUT, folder), exist_ok=True)
                Image.fromarray(255 - u8, "L").save(os.path.join(OUT, rel), optimize=True)
                X.append(u8)
                labels_json[folder] = r["label"]
                split_json[rel] = split
            meta.append((r["label"], r["writer_id"], split, r["id"]))
            w.writerow([r["id"], r["label"], r["writer_id"], split, rel if raster else "", r.get("source"),
                        r.get("pointer_type"), r.get("tier"), len(r["strokes"]), r.get("created_at"),
                        prof.get("native", ""), prof.get("handedness", ""), prof.get("age_band", ""), prof.get("input", "")])
    if raster:
        json.dump(labels_json, open(os.path.join(OUT, "labels.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        json.dump(split_json, open(os.path.join(OUT, "split.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        np.savez_compressed(
            os.path.join(OUT, "contract_64.npz"),
            X=np.stack(X) if X else np.zeros((0, 64, 64), np.uint8),
            label=np.array([m[0] for m in meta]), writer_id=np.array([m[1] for m in meta]),
            split=np.array([m[2] for m in meta]), id=np.array([m[3] for m in meta]))
        cache = os.path.join(OUT, "cache_v1.npz")  # ml/gujhw/datasets.py cache is now stale
        if os.path.exists(cache):
            os.remove(cache)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="collector base URL (env COLLECT_URL)")
    ap.add_argument("--include-test", action="store_true", help="include is_test samples")
    ap.add_argument("--no-fetch", action="store_true", help="re-process existing NDJSON only")
    ap.add_argument("--no-raster", action="store_true", help="skip PNG / npz generation")
    ap.add_argument("--import-app", action="append", default=[], metavar="FILE",
                    help="also import an iOS/Android 'Contribute samples' export file")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    env = {**read_env_file(ENV_FILE), **{k: v for k, v in os.environ.items() if k in ("EXPORT_TOKEN", "COLLECT_URL")}}
    url = a.url or env.get("COLLECT_URL") or DEFAULT_URL
    web = os.path.join(OUT, "samples.ndjson")
    if not a.no_fetch:
        token = env.get("EXPORT_TOKEN")
        if not token:
            raise SystemExit(f"EXPORT_TOKEN not set (env or {ENV_FILE})")
        n = fetch_ndjson(url, token, a.include_test, web)
        print(f"fetched {n} samples from {url} -> {os.path.relpath(web, REPO)}")

    apps = os.path.join(OUT, "app_imports.ndjson")
    if a.import_app:
        existing = {r["id"] for r in load_rows([apps], True)}
        with open(apps, "a", encoding="utf-8") as f:
            for p in a.import_app:
                new = [r for r in convert_app_file(p) if r["id"] not in existing]
                for r in new:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(f"imported {len(new)} samples from {p}")

    rows = load_rows([web, apps], a.include_test)
    build_dataset(rows, raster=not a.no_raster)
    writers = len({r["writer_id"] for r in rows})
    labels = len({r["label"] for r in rows})
    print(f"{len(rows)} samples, {writers} writers, {labels} labels -> {os.path.relpath(OUT, REPO)}/ "
          f"({datetime.now(timezone.utc).isoformat(timespec='seconds')})")


if __name__ == "__main__":
    main()
