"""Seed queries and automatic query expansion."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .models import Candidate
from .textutil import GUJ_RE, extract_dataset_names, extract_urls

SEED_QUERIES = [
    "gujarati handwritten",
    "gujarati handwriting recognition",
    "gujarati handwritten dataset",
    "gujarati character recognition",
    "gujarati handwritten character",
    "gujarati numerals dataset",
    "gujarati handwritten digits",
    "gujarati OCR dataset",
    "gujarati OCR",
    "gujarati barakhadi",
    "gujarati script recognition",
    "gujarati online handwriting strokes",
    "gujarati handwritten word",
    "gujarati handwritten text line",
    "indic handwritten dataset",
    "indic handwriting recognition",
    "indian scripts handwritten dataset",
    "multilingual indic HTR",
    "ગુજરાતી હસ્તલિખિત",
    "ગુજરાતી અક્ષર",
    "ગુજરાતી બારાખડી",
    "ગુજરાતી",
]

# words that make an auto-generated query worth running
_ANCHORS = re.compile(r"gujarati|ગુજરાતી|indic|handwrit|htr|ocr|devanagari|barakhadi", re.I)
_GENERIC = {"handwritten", "dataset", "data", "the", "our", "this", "new", "image", "images", "mnist",
            "emnist", "imagenet", "cifar", "coco", "kaggle", "github", "train", "test", "proposed", "table",
            "figure", "uci", "public", "standard"}
# names of famous non-target datasets that would derail the crawl
_BLOCK = re.compile(r"^(mnist|emnist|kmnist|cifar\S*|imagenet|coco|iam|rimes|svhn|omniglot|chars74k|"
                    r"cvl|ifn/enit|casia\S*|hkr)$", re.I)


def tidy(q: str) -> str:
    q = re.sub(r"([a-z])([A-Z])", r"\1 \2", q)
    q = re.sub(r"[_\-/]+", " ", q)
    return re.sub(r"\s+", " ", q).strip().lower()


def expansions_from(c: Candidate) -> list[tuple[str, str, float]]:
    """Derive (query, origin, priority) tuples from a relevant candidate."""
    out: list[tuple[str, str, float]] = []
    pri = c.score / 100.0
    text = c.text()
    # 1. dataset names mentioned in the text (esp. papers citing datasets)
    for name in extract_dataset_names(text):
        if name.lower() in _GENERIC or _BLOCK.match(name) or len(name) > 40:
            continue
        q = f"{name} dataset" if not _ANCHORS.search(name) else name
        out.append((tidy(q) if " " in name else q.lower(), f"name-in:{c.id}", pri))
    # 2. names of relevant repos/datasets (e.g. "GujOCR-HW" -> "guj ocr hw")
    if c.item_type in ("dataset", "repo", "model"):
        t = tidy(c.title.split("/")[-1])
        if _ANCHORS.search(t) and 2 <= len(t.split()) <= 6:
            out.append((t, f"title:{c.id}", pri * 0.9))
    # 3. topics / tags
    for tag in c.extra.get("tags") or []:
        t = tidy(str(tag))
        if _ANCHORS.search(t) and 1 < len(t.split()) <= 4:
            out.append((t, f"tag:{c.id}", pri * 0.8))
    # 4. Gujarati-script phrases in the text
    for m in re.finditer(r"[઀-૿]+(?:\s+[઀-૿]+){0,2}", text):
        phrase = m.group(0)
        if 4 <= len(phrase) <= 25:
            out.append((phrase, f"guj-phrase:{c.id}", pri * 0.5))
    # 5. authors of relevant papers (restricted to scholarly/data repos by the pipeline)
    if c.item_type == "paper":
        for a in c.authors[:3]:
            if a and len(a) > 4:
                out.append((f"{a} gujarati", f"author:{c.id}", pri * 0.7))
    # de-duplicate, keep best priority
    best: dict[str, tuple[str, str, float]] = {}
    for q, o, p in out:
        q = q.strip()
        if q and (q not in best or best[q][2] < p):
            best[q] = (q, o, p)
    return list(best.values())


def seeds_from_catalog(path: Path) -> tuple[list[str], list[str]]:
    """Read a hand-curated catalog (any JSON shape) -> (names to query, urls to resolve). Read-only."""
    if not path.exists():
        return [], []
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return [], []
    names, urls = [], []

    def walk(x, key=None):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, str) and key:
            k = key.lower()
            if k in ("name", "title", "dataset") and not x.startswith("http"):
                n = re.sub(r"\(.*?\)", " ", x)          # drop "(owner / mirror)" notes
                n = tidy(n.split(":")[0])
                if 3 <= len(n) <= 60:
                    names.append(n)
            elif k in ("url", "homepage", "landing_page", "repo", "repository"):
                urls.extend(extract_urls(x)[:1])

    walk(data)
    return list(dict.fromkeys(names)), list(dict.fromkeys(urls))


def has_gujarati_script(q: str) -> bool:
    return bool(GUJ_RE.search(q))
