"""Data repositories: Zenodo, Figshare, DataCite (covers Mendeley Data, IEEE DataPort, ...), Kaggle,
Mendeley Data (robots-gated), data.gov.in (key-gated)."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ..http import HttpError, RobotsDisallowed
from ..models import Candidate, FileEntry
from ..textutil import strip_html
from .base import Source


def _and_query(q: str) -> str:
    """Repositories using Lucene syntax default to OR; require all words."""
    words = [w for w in re.split(r"\s+", q.strip()) if w]
    return " AND ".join(words) if len(words) > 1 else q


class ZenodoSource(Source):
    name = "zenodo"

    def search(self, query: str) -> list[Candidate]:
        params = {"q": _and_query(query), "size": self.limit, "sort": "bestmatch"}
        # records with huge file lists can make a 20-hit page tens of MB
        data = self.http.get_json("https://zenodo.org/api/records", params=params, max_bytes=300_000_000)
        return [self.hit_to_cand(h) for h in data.get("hits", {}).get("hits", [])]

    def get_record(self, rec_id: str) -> Candidate:
        return self.hit_to_cand(self.http.get_json(f"https://zenodo.org/api/records/{rec_id}"))

    def hit_to_cand(self, h: dict) -> Candidate:
        m = h.get("metadata", {})
        files = [FileEntry(f.get("key"), (f.get("links") or {}).get("self"), f.get("size"), f.get("checksum"))
                 for f in h.get("files") or []]
        rtype = (m.get("resource_type") or {}).get("type", "")
        c = Candidate(
            source="zenodo", source_id=str(h["id"]), url=(h.get("links") or {}).get("self_html")
            or f"https://zenodo.org/records/{h['id']}",
            title=m.get("title", ""), description=strip_html(m.get("description", ""))[:4000],
            item_type="dataset" if rtype in ("dataset", "image") else "repo" if rtype == "software" else "paper",
            authors=[a.get("name", "") for a in m.get("creators", [])][:10],
            license=(m.get("license") or {}).get("id"), doi=h.get("doi") or m.get("doi"),
            year=int(m["publication_date"][:4]) if m.get("publication_date") else None,
            files=files, size_bytes=sum(f.size or 0 for f in files) or None,
            extra={"tags": m.get("keywords") or [], "resource_type": rtype,
                   "alt_dois": [h.get("conceptdoi")] if h.get("conceptdoi") else []},
        )
        c.links = re.findall(r"https?://[^\s\"'<>]+", m.get("description", ""))[:20]
        return c


class FigshareSource(Source):
    name = "figshare"

    def search(self, query: str) -> list[Candidate]:
        items = self.http.post_json("https://api.figshare.com/v2/articles/search",
                                    {"search_for": query, "page_size": self.limit})
        out = []
        for it in items:
            out.append(Candidate(
                source="figshare", source_id=str(it["id"]),
                url=it.get("url_public_html") or f"https://figshare.com/articles/{it['id']}",
                title=it.get("title", ""), doi=it.get("doi"), item_type="dataset",
                extra={"api_url": it.get("url_public_api") or it.get("url"), "defined_type": it.get("defined_type_name")},
            ))
        return out

    def enrich(self, c: Candidate) -> Candidate:
        try:
            d = self.http.get_json(c.extra.get("api_url") or f"https://api.figshare.com/v2/articles/{c.source_id}")
        except HttpError:
            return c
        c.description = strip_html(d.get("description", ""))[:4000]
        c.license = (d.get("license") or {}).get("name")
        c.authors = [a.get("full_name", "") for a in d.get("authors", [])][:10]
        c.files = [FileEntry(f["name"], f.get("download_url"), f.get("size"), f.get("computed_md5"))
                   for f in d.get("files", [])]
        c.size_bytes = sum(f.size or 0 for f in c.files) or None
        c.extra["tags"] = d.get("tags") or []
        if d.get("defined_type_name") in ("journal contribution", "preprint", "thesis", "conference contribution"):
            c.item_type = "paper"
        return c


class DataCiteSource(Source):
    """DataCite indexes DOIs from Zenodo, Figshare, Mendeley Data, IEEE DataPort, Dryad, Harvard Dataverse..."""
    name = "datacite"

    def search(self, query: str) -> list[Candidate]:
        params = {"query": _and_query(query), "page[size]": self.limit,
                  "resource-type-id": "dataset,image,collection,software"}
        data = self.http.get_json("https://api.datacite.org/dois", params=params)
        out = []
        for it in data.get("data", []):
            a = it.get("attributes", {})
            title = (a.get("titles") or [{}])[0].get("title", "")
            desc = " ".join(d.get("description", "") or "" for d in a.get("descriptions") or [])
            rights = a.get("rightsList") or []
            lic = next((r.get("rightsIdentifier") or r.get("rights") for r in rights
                        if r.get("rightsIdentifier") or "creativecommons" in (r.get("rightsUri") or "")), None)
            rtype = (a.get("types") or {}).get("resourceTypeGeneral", "")
            out.append(Candidate(
                source="datacite", source_id=it["id"], url=a.get("url") or f"https://doi.org/{it['id']}",
                title=title, description=strip_html(desc)[:4000], doi=it["id"],
                item_type="repo" if rtype == "Software" else "dataset",
                authors=[c.get("name", "") for c in a.get("creators") or []][:10], license=lic,
                year=a.get("publicationYear"),
                extra={"tags": [s.get("subject", "") for s in a.get("subjects") or []],
                       "publisher": a.get("publisher"), "sizes": a.get("sizes"),
                       "alt_urls": [a.get("url")] if a.get("url") else []},
            ))
        return out


class KaggleSource(Source):
    name = "kaggle"

    def __init__(self, http, limit=20):
        super().__init__(http, limit)
        self.creds = None
        p = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
        if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
            self.creds = (os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"])
        elif p.exists():
            try:
                d = json.loads(p.read_text())
                self.creds = (d["username"], d["key"])
            except (OSError, ValueError, KeyError):
                self.creds = None

    def available(self):
        return (True, "") if self.creds else (False, "no ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY")

    def search(self, query: str) -> list[Candidate]:
        items = self.http.get_json("https://www.kaggle.com/api/v1/datasets/list",
                                   params={"search": query, "page": 1}, auth=self.creds,
                                   cache_key_headers={"auth": "kaggle"})
        out = []
        for it in items[: self.limit]:
            ref = it.get("ref")
            out.append(Candidate(
                source="kaggle", source_id=ref, url=f"https://www.kaggle.com/datasets/{ref}",
                title=it.get("title", ref), description=it.get("subtitle") or "", item_type="dataset",
                license=it.get("licenseName"), size_bytes=it.get("totalBytes"),
                download_url=f"https://www.kaggle.com/api/v1/datasets/download/{ref}",
                extra={"tags": [t.get("name") for t in it.get("tags") or []], "requires_auth": True},
            ))
        return out


class MendeleySource(Source):
    """Mendeley Data has no documented anonymous search API; the web-app endpoint is disallowed by
    robots.txt, which we honor. Mendeley datasets (DOI prefix 10.17632) are still found via DataCite."""
    name = "mendeley"
    ENDPOINT = "https://data.mendeley.com/api/research-data/search"

    def available(self):
        if not self.http.robots_allowed(self.ENDPOINT + "?search=x"):
            return False, "robots.txt disallows /api/ (covered via DataCite prefix 10.17632)"
        return True, ""

    def search(self, query: str) -> list[Candidate]:
        try:
            data = self.http.get_json(self.ENDPOINT, params={"search": query}, check_robots=True)
        except RobotsDisallowed:
            return []
        out = []
        for r in data.get("records", [])[: self.limit]:
            out.append(Candidate(source="mendeley", source_id=r["id"], url=r.get("url", ""),
                                 title=r.get("title", ""), description=strip_html(r.get("description", "")),
                                 doi=r.get("doi"), item_type="dataset"))
        return out


class DataGovInSource(Source):
    """data.gov.in catalog search; requires a (free) API key in DATA_GOV_IN_API_KEY."""
    name = "datagovin"

    def available(self):
        if not os.environ.get("DATA_GOV_IN_API_KEY"):
            return False, "set DATA_GOV_IN_API_KEY to enable"
        return True, ""

    def search(self, query: str) -> list[Candidate]:
        data = self.http.get_json("https://api.data.gov.in/lists", params={
            "format": "json", "api-key": os.environ["DATA_GOV_IN_API_KEY"], "filters[title]": query,
            "limit": self.limit}, cache_key_headers={"k": "datagovin"})
        out = []
        for r in data.get("records", []):
            out.append(Candidate(source="datagovin", source_id=str(r.get("index_name") or r.get("id")),
                                 url=f"https://www.data.gov.in/resource/{r.get('index_name', '')}",
                                 title=r.get("title", ""), description=r.get("desc", "") or "",
                                 item_type="dataset"))
        return out
