"""Download permissively-licensed real Gujarati handwriting datasets and lay them out as

    data/raw/<id>/<folder>/<file>.png
    data/raw/<id>/labels.json     {folder: charset label}
    data/raw/<id>/split.json      {relative/path.png: "train" | "val"}   (writer-disjoint where possible)
    data/raw/<id>/manifest.json   {url, license, notes, ...}

Downloads are staged in data/raw/_dl/<id>/ (untrusted data: only unzipped and read as images).

    python ml/scripts/download_data.py [--only mkp_gujarati_hcr,gujarat_hwd,jaymistry_digits]
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import zipfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(REPO, "data", "raw")
DL = os.path.join(RAW, "_dl")

DIGITS = "૦૧૨૩૪૫૬૭૮૯"

MKP_LABELS = (
    "અ આ ઇ ઈ ઉ ઊ ઋ એ ઐ ઓ ઔ અં".split()
    + [b + s for b in "ક ખ ગ ઘ ચ છ જ ઝ ટ ઠ ડ ઢ ણ ત થ દ ધ ન પ ફ બ ભ મ ય ર લ વ શ ષ સ હ ળ ક્ષ ત્ર જ્ઞ".split()
       for s in ["", "ા", "િ", "ી", "ુ", "ૂ", "ે", "ૈ", "ો", "ૌ", "ં", "ઃ"]]
)
assert len(MKP_LABELS) == 432

DATASETS = {
    "mkp_gujarati_hcr": {
        "url": "https://huggingface.co/datasets/Meet1265/Gujarati-Handwritten-Characters-Dataset/resolve/main/preprocessed_images.zip",
        "license": "Apache-2.0 (as declared on the Kaggle listing meet1265/gujarati-handwritten-characters-dataset)",
        "source": "https://github.com/MKPTechnicals/Gujarati-Handwritten-Characters-Dataset",
        "notes": "432 classes (12 vowels + 36 consonants/conjuncts x 12 forms). box_N/<writer>.png, ~8 writers. "
                 "Label map = label_dict in the dataset README (verified visually). Val = writers 7,8.",
    },
    "gujarat_hwd": {
        "url": "https://data.mendeley.com/public-api/zip/44std32rxb/download/2",
        "license": "CC BY 4.0 (Rajyagor & Rakholia 2025, doi:10.17632/44std32rxb.1)",
        "source": "https://data.mendeley.com/datasets/44std32rxb",
        "notes": "Digits 0-9. Label taken from the codepoint filename prefix (folder NINE also contains the ONE "
                 "files). Exact duplicates removed by md5. No writer ids: val = 15% by content hash.",
    },
    "jaymistry_digits": {
        "url": "https://github.com/jaymistry456/gujarati-handwritten-numeral-recognition/archive/refs/heads/main.zip",
        "license": "MIT (Kaggle listing jaymistry456/gujarati-handwritten-digits-dataset)",
        "source": "https://github.com/jaymistry456/gujarati-handwritten-numeral-recognition",
        "notes": "Digits 0-9, ~20k images from 16 writers (no writer ids in filenames). md5-deduped; val = 15% by hash.",
    },
}


def fetch(id_, url):
    d = os.path.join(DL, id_)
    os.makedirs(d, exist_ok=True)
    z = os.path.join(d, "download.zip")
    if not os.path.exists(z) or os.path.getsize(z) < 1000:
        print("downloading", url)
        subprocess.run(["curl", "-fsSL", "-o", z, url], check=True)
    x = os.path.join(d, "x")
    if not os.path.isdir(x):
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():  # refuse path traversal
                p = os.path.normpath(m.filename)
                if p.startswith("..") or os.path.isabs(p):
                    raise RuntimeError(f"unsafe path in zip: {m.filename}")
            zf.extractall(x)
    return x


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def hash_split(h, frac=0.15):
    return "val" if int(h[:8], 16) / 0xFFFFFFFF < frac else "train"


def write_layout(id_, items, meta):
    """items: list of (src_path, label, out_name, split)."""
    out = os.path.join(RAW, id_)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    labels = sorted({l for _, l, _, _ in items}, key=lambda l: items_order.get(l, 10**6))
    folder = {l: f"{i:03d}" for i, l in enumerate(labels)}
    split = {}
    for src, lab, name, sp in items:
        fd = os.path.join(out, folder[lab])
        os.makedirs(fd, exist_ok=True)
        shutil.copyfile(src, os.path.join(fd, name))
        split[f"{folder[lab]}/{name}"] = sp
    json.dump({v: k for k, v in folder.items()}, open(os.path.join(out, "labels.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(split, open(os.path.join(out, "split.json"), "w"), indent=0)
    meta = dict(meta, id=id_, n_images=len(items), n_classes=len(labels),
                n_val=sum(1 for v in split.values() if v == "val"))
    json.dump(meta, open(os.path.join(out, "manifest.json"), "w"), ensure_ascii=False, indent=1)
    print(f"{id_}: {len(items)} images, {len(labels)} classes, val={meta['n_val']}")


charset = json.load(open(os.path.join(REPO, "shared", "charset.json"), encoding="utf-8"))
items_order = {c["label"]: i for i, c in enumerate(charset["classes"])}


def do_mkp():
    m = DATASETS["mkp_gujarati_hcr"]
    x = fetch("mkp_gujarati_hcr", m["url"])
    root = os.path.join(x, "preprocessed_images")
    items = []
    for d in os.listdir(root):
        mm = re.fullmatch(r"box_(\d+)", d)
        if not mm:
            continue
        lab = MKP_LABELS[int(mm.group(1))]
        assert lab in items_order, lab
        for f in os.listdir(os.path.join(root, d)):
            if not f.endswith(".png"):
                continue
            w = int(os.path.splitext(f)[0])
            items.append((os.path.join(root, d, f), lab, f"w{w}.png", "val" if w >= 7 else "train"))
    write_layout("mkp_gujarati_hcr", items, m)


def do_hwd():
    m = DATASETS["gujarat_hwd"]
    x = fetch("gujarat_hwd", m["url"])
    items, seen = [], set()
    for dp, _, fs in os.walk(x):
        for f in fs:
            mm = re.fullmatch(r"(0AE[6-9A-F])_(\d+)\.png", f)
            if not mm:
                continue
            p = os.path.join(dp, f)
            h = md5(p)
            if h in seen:
                continue
            seen.add(h)
            lab = chr(int(mm.group(1), 16))
            assert lab in DIGITS
            items.append((p, lab, f"{h[:12]}.png", hash_split(h)))
    write_layout("gujarat_hwd", items, m)


def do_jaymistry():
    m = DATASETS["jaymistry_digits"]
    x = fetch("jaymistry_digits", m["url"])
    items, seen = [], set()
    for dp, _, fs in os.walk(x):
        parent = os.path.basename(dp)
        if not re.fullmatch(r"\d", parent) or "final_dataset" not in dp:
            continue
        for f in fs:
            if not f.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            p = os.path.join(dp, f)
            h = md5(p)
            if h in seen:
                continue
            seen.add(h)
            items.append((p, DIGITS[int(parent)], f"{h[:12]}{os.path.splitext(f)[1].lower()}", hash_split(h)))
    write_layout("jaymistry_digits", items, m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="mkp_gujarati_hcr,gujarat_hwd,jaymistry_digits")
    a = ap.parse_args()
    fns = {"mkp_gujarati_hcr": do_mkp, "gujarat_hwd": do_hwd, "jaymistry_digits": do_jaymistry}
    for k in a.only.split(","):
        fns[k]()
