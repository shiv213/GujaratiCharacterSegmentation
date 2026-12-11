"""Discovery pipeline: run queries across sources, score, dedup, enrich, mine papers, expand queries."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import llm
from .http import Http, HttpError
from .models import Candidate, now_iso
from .queries import SEED_QUERIES, expansions_from, has_gujarati_script, seeds_from_catalog
from .scoring import score
from .sources import REGISTRY
from .sources.papers import fetch_fulltext
from .store import Store
from .textutil import extract_dataset_names, extract_urls, is_data_link, normalize_url

log = logging.getLogger("scout.discover")

PAPER_SOURCES = {"openalex", "semanticscholar", "arxiv", "zenodo", "datacite", "figshare"}


@dataclass
class DiscoverConfig:
    sources: list[str]
    max_queries: int = 25
    per_query_limit: int = 20
    requery_days: float = 7.0
    enrich_threshold: float = 30.0
    max_enrich: int = 60
    mine_papers: bool = True
    fulltext: bool = True
    paper_threshold: float = 20.0
    max_papers: int = 25
    max_link_resolves: int = 60
    use_llm: bool = True
    llm_threshold: float = 25.0
    max_llm: int = 80
    expand: bool = True
    max_source_failures: int = 2
    catalog_path: Path | None = None
    extra_queries: list[str] = field(default_factory=list)


class Discoverer:
    def __init__(self, http: Http, store: Store, cfg: DiscoverConfig):
        self.http, self.store, self.cfg = http, store, cfg
        self.sources = {}
        self.skipped: dict[str, str] = {}
        for name in cfg.sources:
            cls = REGISTRY.get(name)
            if not cls:
                self.skipped[name] = "unknown source"
                continue
            src = cls(http, limit=cfg.per_query_limit)
            ok, why = src.available()
            if ok:
                self.sources[name] = src
            else:
                self.skipped[name] = why
                log.warning("source %s skipped: %s", name, why)
        self.failures: dict[str, int] = {}
        self.summary = {"new": 0, "updated": 0, "queries_run": 0, "errors": [], "skipped_sources": self.skipped}

    # ------------------------------------------------------------------ helpers
    def _ingest(self, c: Candidate, query: str | None = None, via: str | None = None) -> Candidate:
        if query:
            c.queries.append(query)
        if via:
            c.found_via.append(via)
        score(c)
        stored, is_new = self.store.upsert(c)
        if not is_new:
            score(stored)
            self.store.save(stored)
        self.summary["new" if is_new else "updated"] += 1
        return stored

    def _plan_queries(self) -> list[tuple[str, str]]:
        plan: list[tuple[str, str]] = []
        names, _ = seeds_from_catalog(self.cfg.catalog_path) if self.cfg.catalog_path else ([], [])
        candidates = [(q, "cli") for q in self.cfg.extra_queries] + [(q, "seed") for q in SEED_QUERIES]
        candidates += [(n, "catalog") for n in names]
        candidates += [(q, o) for q, o, _ in self.store.pool()]
        seen = set()
        for q, origin in candidates:
            key = q.lower()
            if key in seen:
                continue
            seen.add(key)
            if any(self.store.is_stale(q, s, self.cfg.requery_days) for s in self._sources_for(q, origin)):
                plan.append((q, origin))
            if len(plan) >= self.cfg.max_queries:
                break
        return plan

    def _sources_for(self, q: str, origin: str) -> list[str]:
        names = list(self.sources)
        if origin.startswith("author:"):
            names = [n for n in names if n in PAPER_SOURCES]
        if has_gujarati_script(q):
            names = [n for n in names if self.sources[n].supports_non_latin]
        return names

    # ------------------------------------------------------------------ stages
    def run(self) -> dict:
        self.summary["started"] = now_iso()
        self._seed_catalog_urls()
        plan = self._plan_queries()
        log.info("planned %d queries over sources %s", len(plan), list(self.sources))
        for q, origin in plan:
            self._run_query(q, origin)
        self.store.commit()
        self._enrich()
        if self.cfg.mine_papers:
            self._mine_papers()
        if self.cfg.use_llm and llm.available():
            self._llm_judge()
        if self.cfg.expand:
            self._expand()
        self.store.commit()
        self.summary["finished"] = now_iso()
        self.summary["http"] = dict(self.http.stats)
        return self.summary

    def _run_query(self, q: str, origin: str) -> None:
        for name in self._sources_for(q, origin):
            if not self.store.is_stale(q, name, self.cfg.requery_days):
                continue
            if self.failures.get(name, 0) >= self.cfg.max_source_failures:
                continue  # circuit breaker: source keeps failing (e.g. rate-limited) this run
            src = self.sources[name]
            try:
                results = src.search(q)
                err = None
                self.failures[name] = 0
            except (HttpError, ValueError, KeyError) as e:
                results, err = [], str(e)[:300]
                self.failures[name] = self.failures.get(name, 0) + 1
                self.summary["errors"].append(f"{name}: {q}: {err[:120]}")
                log.warning("%s search %r failed: %s", name, q, err[:150])
                if self.failures[name] >= self.cfg.max_source_failures:
                    log.warning("disabling %s for the rest of this run", name)
                    self.skipped[name] = "disabled after repeated failures this run"
                continue  # don't mark the query as done; retry next run
            for c in results:
                self._ingest(c, query=q)
            self.store.record_query(q, name, origin, len(results), err)
            log.info("%-15s %-45r -> %d", name, q, len(results))
        self.summary["queries_run"] += 1
        self.store.commit()

    def _enrich(self) -> None:
        todo = [c for c in self.store.all() if c.heuristic_score >= self.cfg.enrich_threshold
                and not c.extra.get("enriched") and c.source in self.sources and c.item_type != "paper"]
        for c in todo[: self.cfg.max_enrich]:
            src = self.sources[c.source]
            try:
                c = src.enrich(c)
            except (HttpError, ValueError, KeyError) as e:
                log.debug("enrich failed %s: %s", c.id, e)
            c.extra["enriched"] = now_iso()
            score(c)
            self.store.save(c)
            for link in c.links:
                if is_data_link(link):
                    self._resolve_link(link, parent=c, context=c.title)
        self.store.commit()

    def _mine_papers(self) -> None:
        papers = [c for c in self.store.all() if c.item_type == "paper" and not c.extra.get("mined")
                  and c.heuristic_score >= self.cfg.paper_threshold]
        self._resolves = 0
        for p in papers[: self.cfg.max_papers]:
            try:
                self._mine_one(p)
            except Exception as e:  # one malformed paper must not abort the run
                log.warning("mining %s failed: %s: %s", p.id, type(e).__name__, e)
                p.extra["mined"] = now_iso()
                p.extra["mine_error"] = f"{type(e).__name__}: {e}"[:200]
                self.store.save(p)
        self.store.commit()

    def _mine_one(self, p: Candidate) -> None:
        text = p.description or ""
        has_ft = p.extra.get("pdf_url") or p.extra.get("oa_url") or p.extra.get("landing_url")
        full = fetch_fulltext(self.http, p) if (self.cfg.fulltext and has_ft) else ""
        p.extra["fulltext_chars"] = len(full)
        text = text + "\n" + full
        links = [u for u in extract_urls(text) if is_data_link(u) and not _is_self_link(u, p)]
        p.links = list(dict.fromkeys(links))[:50]
        names = extract_dataset_names(text)[:20]
        p.extra["dataset_names"] = names
        p.extra["mined"] = now_iso()
        self.store.save(p)
        for u in links[:15]:
            if self._resolves >= self.cfg.max_link_resolves:
                break
            self._resolve_link(u, parent=p, context=_context(text, u))
            self._resolves += 1
        for n in names:
            self.store.add_to_pool(n if re.search("gujarati|indic", n, re.I) else f"{n} dataset",
                                   f"cited-in:{p.id}", p.score / 100)

    def _resolve_link(self, url: str, parent: Candidate, context: str = "") -> Candidate | None:
        """Turn an outbound URL into a first-class candidate (using source APIs where possible)."""
        norm = normalize_url(url) or url
        via = f"link-from:{parent.id}"
        c: Candidate | None = None
        try:
            if norm.startswith("https://github.com/") and "github" in self.sources:
                full = norm.removeprefix("https://github.com/")
                if full.count("/") == 1:
                    gh = self.sources["github"]
                    try:
                        c = gh._repo_to_cand(gh._get(f"/repos/{full}"))
                    except HttpError as e:
                        if e.status != 404:
                            raise
                        # URLs pulled from PDFs are often cut at a line break ("owner/gujarati-");
                        # repair by prefix-matching the owner's repositories.
                        owner, prefix = full.split("/")
                        repos = gh._get(f"/users/{owner}/repos", {"per_page": 100})
                        match = [r for r in repos if r["name"].lower().startswith(prefix.lower())]
                        if len(match) == 1:
                            c = gh._repo_to_cand(match[0])
                            c.extra["repaired_from"] = url
            elif norm.startswith("zenodo:") and "zenodo" in self.sources:
                c = self.sources["zenodo"].get_record(norm.split(":", 1)[1])
            elif norm.startswith("https://huggingface.co/datasets/") and "huggingface" in self.sources:
                rid = norm.removeprefix("https://huggingface.co/datasets/")
                hf = self.sources["huggingface"]
                info = self.http.get_json(f"https://huggingface.co/api/datasets/{rid}")
                c = hf._to_cand(info, "datasets")
        except HttpError as e:
            log.debug("resolve %s failed: %s", url, e)
        if c is None:
            c = Candidate(source="link", source_id=norm, url=url, item_type="link",
                          title=f"Link cited by: {parent.title[:120]}",
                          description=(context or "")[:1500])
        c.extra.setdefault("cited_context", (context or "")[:600])
        c.extra.setdefault("cited_by_title", parent.title[:200])
        stored = self._ingest(c, via=via)
        return stored

    def _seed_catalog_urls(self) -> None:
        if not self.cfg.catalog_path:
            return
        _, urls = seeds_from_catalog(self.cfg.catalog_path)
        pseudo = Candidate(source="catalog", source_id="data/catalog.json", url="", title="curated catalog")
        pseudo.id = "catalog"
        for u in urls:
            c = self.store.get(normalize_url(u) or u)
            if c is None:
                c = self._resolve_link(u, parent=pseudo, context="")
            if c and not c.curated:
                c.curated = True
                score(c)
                self.store.save(c)

    def _llm_judge(self) -> None:
        todo = [c for c in self.store.all() if c.heuristic_score >= self.cfg.llm_threshold and not c.llm]
        for c in todo[: self.cfg.max_llm]:
            j = llm.judge(self.http, c)
            if j and "error" not in j:
                c.llm = j
                if j.get("license") and not c.license:
                    c.license = j["license"]
                if j.get("download_url") and not c.download_url:
                    c.download_url = j["download_url"]
                score(c)
                if j.get("kind") and j["kind"] != "unknown":
                    c.kind = j["kind"]
                self.store.save(c)
        self.store.commit()

    def _expand(self) -> None:
        added = 0
        for c in self.store.all():
            if c.score < 40 or c.kind in ("irrelevant", "printed"):
                continue
            for q, origin, pri in expansions_from(c):
                if self.store.add_to_pool(q, origin, pri):
                    added += 1
        self.summary["queries_added_to_pool"] = added


def _is_self_link(u: str, p: Candidate) -> bool:
    n = normalize_url(u) or ""
    return n == normalize_url(p.url) or (p.doi and p.doi.lower() in u.lower())


def _context(text: str, url: str, width: int = 350) -> str:
    i = text.find(url)
    if i < 0:
        return ""
    return re.sub(r"\s+", " ", text[max(0, i - width): i + len(url) + 100])
