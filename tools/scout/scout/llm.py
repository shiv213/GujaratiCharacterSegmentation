"""Optional LLM judge via the Anthropic Messages API. Only used when ANTHROPIC_API_KEY is set.

Only public candidate metadata (title, description, README excerpt, file names, license) is sent —
never anything about the local user or machine."""
from __future__ import annotations

import json
import os
import re

from .http import Http, HttpError
from .models import KINDS, Candidate

MODEL = os.environ.get("SCOUT_LLM_MODEL", "claude-haiku-5-5")
API_URL = "https://api.anthropic.com/v1/messages"

PROMPT = """You are screening search results for a project that trains a handwritten Gujarati text recognizer.
Decide whether this item contains (or directly links to) HANDWRITTEN Gujarati data usable for training.

Return ONLY a JSON object with keys:
  is_gujarati_handwriting_data: boolean
  kind: one of {kinds}
  license: string or null (as stated by the item; null if unclear)
  download_url: string or null (direct data link if evident)
  confidence: number 0..1
  reason: short string

Kinds: offline_char = isolated character/numeral images; online_stroke = pen trajectories; word/line = word or
text-line images; printed = printed/synthetic text only; code_only = code without data; paper_only = a paper
without released data; irrelevant = not Gujarati handwriting.

ITEM:
{item}
"""


def available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def _item_payload(c: Candidate) -> str:
    d = {
        "source": c.source, "url": c.url, "type": c.item_type, "title": c.title,
        "description": (c.description or "")[:2000], "readme_excerpt": (c.readme or "")[:3000],
        "license_field": c.license, "files": [f.name for f in c.files[:40]],
        "image_file_count": c.extra.get("image_count"), "tags": (c.extra.get("tags") or [])[:20],
        "outbound_links": c.links[:15],
    }
    return json.dumps(d, ensure_ascii=False, indent=1)


def judge(http: Http, c: Candidate) -> dict | None:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    body = {
        "model": MODEL, "max_tokens": 400,
        "messages": [{"role": "user", "content": PROMPT.format(kinds="|".join(k for k in KINDS if k != "unknown"),
                                                                item=_item_payload(c))}],
    }
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    try:
        r = http.request("POST", API_URL, json_body=body, headers=headers, ttl=30 * 24 * 3600,
                         cache_key_headers={"model": MODEL})
    except HttpError as e:
        return {"error": str(e)[:200]}
    try:
        text = "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")
        m = re.search(r"\{.*\}", text, re.S)
        out = json.loads(m.group(0)) if m else {}
    except (ValueError, AttributeError):
        return {"error": "unparseable response"}
    if out.get("kind") not in KINDS:
        out["kind"] = "unknown"
    try:
        out["confidence"] = max(0.0, min(1.0, float(out.get("confidence", 0.5))))
    except (TypeError, ValueError):
        out["confidence"] = 0.5
    out["model"] = MODEL
    return out
