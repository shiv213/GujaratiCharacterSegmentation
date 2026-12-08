"""Heuristic relevance scoring (0-100) and kind inference. No network access."""
from __future__ import annotations

import re

from .models import Candidate
from .textutil import classify_license, detect_license_in_text, gujarati_ratio

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".webp", ".pgm", ".ppm")
ARCHIVE_EXT = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".7z", ".rar")
STROKE_EXT = (".inkml", ".ink", ".svg", ".npz")

R = lambda p: re.compile(p, re.I)  # noqa: E731
GUJ_WORD = R(r"gujarati|ગુજરાતી|gujrati|gujarathi")
GUJ_STATE = R(r"\bgujarat\b")
INDIC = R(r"\bindic\b|indian (?:languages|scripts)|multi[- ]?script|devanagari|brahmi[- ]?(?:derived|based)")
HW = R(r"hand[- ]?writ|handwriting|\bhwr\b|\bhtr\b|hand[- ]?drawn|pen[- ]?based|scribbl|hand[- ]?filled|હસ્તલિખિત|હસ્તાક્ષર")
ONLINE = R(r"online handwriting|on-line handwriting|\bstrokes?\b|trajector|inkml|digital ink|\bpen\b|stylus|tablet")
ONLINE_STRICT = R(r"on-?line handwrit|\binkml\b|pen[- ]?trajector|stroke (?:data|sequences?|coordinates|order)|"
                  r"digital ink|\bx,\s?y,\s?t\b|online (?:character|word|script) recognition")
OTHER_SCRIPT = R(r"\b(?:modi|telugu|tamil|kannada|malayalam|bangla|bengali|assamese|odia|oriya|gurmukhi|"
                 r"punjabi|urdu|marathi|hindi|devanagari|sinhala|tibetan|nepali|meitei|manipuri|santali)\b")
CHAR = R(r"\bcharacters?\b|numerals?|\bdigits?\b|barakhadi|barakhadee|bārākhaḍī|\bglyphs?\b|consonants?|vowels?|"
         r"\bmatras?\b|conjuncts?|akshar|અક્ષર|બારાખડી|અંક")
WORD = R(r"\bwords?\b|city names|word[- ]level")
LINE = R(r"\btext[- ]?lines?\b|line[- ]level|\bsentences?\b|\bparagraphs?\b|\bpages?\b|document images|"
         r"forms?\b|manuscript")
DATA = R(r"\bdata[- ]?sets?\b|\bdatabase\b|\bcorpus\b|\bcorpora\b|\bbenchmark\b|\bsamples\b|\bimages\b|\bscans?\b|"
         r"\bannotated\b|ground[- ]truth|\btraining data")
RECOG = R(r"recogni[sz]|\bocr\b|classif|\bcnn\b|deep learning|neural")
PRINTED = R(r"\bprinted\b|\bmachine[- ]printed\b|\bfonts?\b|synthetic|rendered|typeset|scene text")
OFFTOPIC = R(r"\bspeech\b|\basr\b|\btts\b|text[- ]to[- ]speech|\baudio\b|translat|sentiment|\bner\b|"
             r"named entity|part[- ]of[- ]speech|\bpos tag|\bnews\b|\bllm\b|question answering|\bmmlu\b|"
             r"instruction|\bchat\b|summari[sz]|transliterat|\bmorpholog|wordnet|tokeni[sz]|"
             r"embedding|\bpoetry\b|\bsong|\blyrics\b|\bcovid|\bcrop\b|\bweather\b|\belection")


def langs_gu(langs) -> bool:
    return any(x in ("gu", "guj", "gujarati") for x in langs)


def _hits(rx, text: str) -> int:
    return len(rx.findall(text or ""))


def file_stats(c: Candidate) -> dict:
    n_img = sum(1 for f in c.files if f.name.lower().endswith(IMG_EXT))
    n_arch = sum(1 for f in c.files if f.name.lower().endswith(ARCHIVE_EXT))
    n_stroke = sum(1 for f in c.files if f.name.lower().endswith(STROKE_EXT))
    arch_bytes = sum(f.size or 0 for f in c.files if f.name.lower().endswith(ARCHIVE_EXT))
    n_img = max(n_img, int(c.extra.get("image_count", 0) or 0))
    return {"images": n_img, "archives": n_arch, "archive_bytes": arch_bytes, "stroke_files": n_stroke}


def score(c: Candidate) -> Candidate:
    """Populate c.heuristic_score, c.score_reasons, c.kind, c.license(_class). Returns c."""
    title = c.title or ""
    body = "\n".join([c.description or "", c.readme or "", " ".join(c.extra.get("tags", []) or []),
                      c.source_id or ""])
    full = title + "\n" + body
    reasons: list[str] = []
    s = 0.0

    # --- Gujarati signal (max 35)
    g = 0.0
    if GUJ_WORD.search(title) or GUJ_WORD.search(c.source_id or ""):
        g += 25; reasons.append("gujarati in title/name")
    elif GUJ_WORD.search(body):
        g += 15; reasons.append("gujarati in description")
    n_guj, ratio = gujarati_ratio(full)
    if n_guj >= 20 or ratio > 0.05:
        g += 12; reasons.append(f"{n_guj} Gujarati-script chars")
    elif n_guj > 0:
        g += 5; reasons.append("some Gujarati script")
    langs = [str(x).lower() for x in (c.extra.get("languages") or [])]
    if "gu" in langs or "guj" in langs or "gujarati" in langs:
        g += 10; reasons.append("language tag gu")
    if g == 0 and INDIC.search(full) and not OTHER_SCRIPT.search(title):
        g += 8; reasons.append("indic/multi-script (may include Gujarati)")
    elif g == 0 and GUJ_STATE.search(full):
        g += 2
    g = min(g, 35)
    if OTHER_SCRIPT.search(title) and not GUJ_WORD.search(title) and not langs_gu(langs):
        g = min(g, 5)  # e.g. "MODI script ... was used to write Gujarati" — different script
        reasons.append("title names a different script")
    s += g

    # --- Handwriting signal (max 25)
    h = 0.0
    if HW.search(title):
        h += 25; reasons.append("handwriting in title")
    elif HW.search(body):
        h += 15; reasons.append("handwriting in description")
    if ONLINE.search(full) and h:
        h += 3
    if "barakhadi" in full.lower() or "બારાખડી" in full:
        h += 5
    h = min(h, 25)
    s += h

    # --- Data signal (max 15)
    d = 0.0
    if DATA.search(title):
        d += 10; reasons.append("dataset term in title")
    elif DATA.search(body):
        d += 6
    if c.item_type == "dataset":
        d += 5
    d = min(d, 15)
    s += d

    if RECOG.search(full):
        s += 4

    # --- File evidence (max 10)
    fs = file_stats(c)
    if fs["images"] >= 100 or fs["archive_bytes"] > 5_000_000 or fs["stroke_files"] >= 20:
        s += 10; reasons.append(f"files: {fs['images']} imgs, {fs['archives']} archives")
    elif fs["images"] >= 10 or fs["archives"] >= 1 or fs["stroke_files"]:
        s += 5; reasons.append(f"files: {fs['images']} imgs, {fs['archives']} archives")

    # --- License (max 6)
    lic = c.license or detect_license_in_text(c.readme) or detect_license_in_text(c.description)
    name, cls = classify_license(lic)
    c.license, c.license_class = name, cls
    if cls == "permissive":
        s += 6; reasons.append(f"license {name}")
    elif cls != "unknown":
        s += 3; reasons.append(f"license {name} ({cls})")

    # --- Penalties
    has_hw = bool(HW.search(full))
    if OFFTOPIC.search(title) and not has_hw:
        s -= 25; reasons.append("off-topic NLP/speech")
    elif _hits(OFFTOPIC, body) >= 2 and not has_hw:
        s -= 12; reasons.append("mostly off-topic terms")
    if PRINTED.search(title) and not HW.search(title):
        s -= 20; reasons.append("printed/synthetic in title")
    elif PRINTED.search(full) and not has_hw:
        s -= 8; reasons.append("printed/synthetic only")
    if not g:
        s -= 15  # nothing ties it to Gujarati
    if not has_hw and not ONLINE.search(full):
        s -= 10
    if c.item_type == "paper":
        s *= 0.6; reasons.append("paper (data not directly attached)")
    if c.extra.get("fork"):
        s -= 5; reasons.append("fork")

    c.heuristic_score = round(max(0.0, min(100.0, s)), 1)
    c.score_reasons = reasons
    c.kind = infer_kind(c, full, has_hw, fs)
    c.score = combine(c)
    return c


def infer_kind(c: Candidate, full: str, has_hw: bool, fs: dict) -> str:
    if c.item_type == "paper":
        return "paper_only"
    g = GUJ_WORD.search(full) or gujarati_ratio(full)[0] > 0 or INDIC.search(full)
    if not g or (OFFTOPIC.search(c.title or "") and not has_hw):
        return "irrelevant"
    if PRINTED.search(c.title or "") and not HW.search(c.title or ""):
        return "printed"
    if not has_hw:
        if PRINTED.search(full):
            return "printed"
        return "online_stroke" if ONLINE_STRICT.search(full) else "irrelevant"
    if ONLINE_STRICT.search(full):
        return "online_stroke"
    if c.item_type in ("repo", "model") and not DATA.search(full) and fs["images"] < 50 and not fs["archives"]:
        return "code_only"
    if LINE.search(c.title or ""):
        return "line"
    if WORD.search(c.title or ""):
        return "word"
    if CHAR.search(full):
        return "offline_char"
    if LINE.search(full):
        return "line"
    if WORD.search(full):
        return "word"
    return "offline_char"


def combine(c: Candidate) -> float:
    """Final score: heuristic, blended with the LLM judgement if present."""
    h = c.heuristic_score
    j = c.llm or {}
    if not j or "is_gujarati_handwriting_data" not in j:
        return h
    conf = float(j.get("confidence") or 0.5)
    llm_score = 100 * conf if j.get("is_gujarati_handwriting_data") else 100 * (1 - conf) * 0.3
    if j.get("kind") in ("irrelevant", "printed"):
        llm_score = min(llm_score, 15)
    return round(0.5 * h + 0.5 * llm_score, 1)
