"""Exports: candidates.json and a ranked REPORT.md."""
from __future__ import annotations

import json
from pathlib import Path

from .models import Candidate, now_iso
from .store import Store


def _fmt_size(n: int | None) -> str:
    if not n:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.0f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def export(store: Store, out_dir: Path, min_score: float = 0.0, top: int = 150) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = sorted(store.all(), key=lambda c: c.score, reverse=True)
    js = out_dir / "candidates.json"
    payload = {
        "generated": now_iso(),
        "count": len(cands),
        "candidates": [_slim(c) for c in cands if c.score >= min_score],
    }
    js.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    md = out_dir / "REPORT.md"
    md.write_text(render_markdown(store, cands, top))
    return js, md


def _slim(c: Candidate) -> dict:
    d = c.to_dict()
    d["readme"] = (d.get("readme") or "")[:500]
    d["files"] = d["files"][:50]
    d["n_files"] = len(c.files)
    return d


def render_markdown(store: Store, cands: list[Candidate], top: int) -> str:
    lines = [
        "# Gujarati handwriting dataset scout report",
        "",
        f"_Generated {now_iso()} by `tools/scout` — automated, heuristic. Verify before use._",
        "",
        f"Catalog: {len(cands)} unique items. Queries logged: {len(store.query_log())}. "
        f"Pending expansion queries: {len(store.pool())}.",
        "",
        "Kinds: offline_char · online_stroke · word · line · printed · code_only · paper_only · irrelevant",
        "",
        "## Data candidates (datasets / repos / links)",
        "",
        "`cur` = ✓ if the item is already in the hand-curated data/catalog.json.",
        "",
        "| # | score | kind | license | size | cur | title | source | url |",
        "|---|------:|------|---------|-----:|:---:|-------|--------|-----|",
    ]
    data = [c for c in cands if c.item_type != "paper" and c.kind not in ("irrelevant",)]
    for i, c in enumerate(data[:top], 1):
        lines.append(f"| {i} | {c.score:.0f} | {c.kind} | {c.license or '?'} ({c.license_class}) | "
                     f"{_fmt_size(c.size_bytes)} | {'✓' if c.curated else ''} | {_md(c.title)[:70]} | "
                     f"{c.source} | <{c.url}> |")
    new = [c for c in data if not c.curated and c.score >= 50]
    lines += ["", f"## Not yet in the curated catalog (score ≥ 50): {len(new)}", ""]
    lines += [f"- **{c.score:.0f}** `{c.id}` {_md(c.title)[:90]} — {c.kind}, {c.license or 'license ?'} <{c.url}>"
              for c in new[:40]]
    lines += ["", "## Papers (mined for dataset links)", "",
              "| score | year | title | dataset links found | url |", "|---:|---|---|---|---|"]
    for c in [c for c in cands if c.item_type == "paper"][:60]:
        links = ", ".join(f"<{u}>" for u in c.links[:4]) or "—"
        lines.append(f"| {c.score:.0f} | {c.year or ''} | {_md(c.title)[:90]} | {links} | <{c.url}> |")
    lines += ["", "## Top candidate details", ""]
    for c in data[:25]:
        lines += [f"### `{c.id}` — {_md(c.title)}", "",
                  f"- **score** {c.score} (heuristic {c.heuristic_score}"
                  + (f", LLM {c.llm.get('is_gujarati_handwriting_data')}/{c.llm.get('confidence')}" if c.llm else "")
                  + f") · **kind** {c.kind} · **license** {c.license or 'unknown'} ({c.license_class})",
                  f"- url: <{c.url}>" + (f" · doi: {c.doi}" if c.doi else ""),
                  f"- why: {', '.join(c.score_reasons)}",
                  f"- found by: {', '.join((c.queries + c.found_via)[:5])}",
                  ]
        if c.description:
            lines.append(f"- {(_md(c.description))[:400]}")
        lines.append("")
    lines += ["## Query log (latest 60)", "", "| query | source | origin | results | error |", "|---|---|---|---:|---|"]
    for q, s, o, _, n, e in store.query_log()[:60]:
        lines.append(f"| {_md(q)} | {s} | {o} | {n} | {(_md(e or ''))[:60]} |")
    pool = store.pool()
    if pool:
        lines += ["", "## Expansion queries queued for next run", ""]
        lines += [f"- {_md(q)} _(from {o}, p={p:.2f})_" for q, o, p in pool[:40]]
    return "\n".join(lines) + "\n"


def _md(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ").strip()
