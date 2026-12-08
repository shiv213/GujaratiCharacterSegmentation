"""Scholarly sources: OpenAlex, Semantic Scholar, arXiv. Papers are candidates of item_type="paper";
the pipeline later mines their abstracts / open-access full text for dataset links and names."""
from __future__ import annotations

import io
import os
import re
import xml.etree.ElementTree as ET

from ..http import HttpError, RobotsDisallowed
from ..models import Candidate
from ..textutil import extract_urls, strip_html
from .base import Source


def _inverted_to_text(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


class OpenAlexSource(Source):
    name = "openalex"

    def search(self, query: str) -> list[Candidate]:
        params = {"search": query, "per-page": self.limit,
                  "select": "id,doi,title,abstract_inverted_index,open_access,best_oa_location,primary_location,"
                            "authorships,publication_year,ids"}
        if os.environ.get("OPENALEX_API_KEY"):
            params["api_key"] = os.environ["OPENALEX_API_KEY"]
        data = self.http.get_json("https://api.openalex.org/works", params=params)
        out = []
        for w in data.get("results", []):
            abstract = _inverted_to_text(w.get("abstract_inverted_index"))
            boa = w.get("best_oa_location") or {}
            pl = w.get("primary_location") or {}
            c = Candidate(
                source="openalex", source_id=w["id"].rsplit("/", 1)[-1],
                url=w.get("doi") or pl.get("landing_page_url") or w["id"], title=w.get("title") or "",
                description=abstract[:4000], item_type="paper", doi=w.get("doi"), year=w.get("publication_year"),
                authors=[(a.get("author") or {}).get("display_name", "") for a in w.get("authorships", [])][:10],
                extra={"oa_url": (w.get("open_access") or {}).get("oa_url"), "pdf_url": boa.get("pdf_url"),
                       "landing_url": boa.get("landing_page_url") or pl.get("landing_page_url"),
                       "license_paper": boa.get("license")},
            )
            c.links = [u for u in extract_urls(abstract)]
            out.append(c)
        return out


class SemanticScholarSource(Source):
    name = "semanticscholar"
    supports_non_latin = False

    def search(self, query: str) -> list[Candidate]:
        headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else None
        data = self.http.get_json(
            "https://api.semanticscholar.org/graph/v1/paper/search", headers=headers,
            params={"query": query, "limit": self.limit,
                    "fields": "title,abstract,url,externalIds,openAccessPdf,year,authors,venue"})
        out = []
        for p in data.get("data", []) or []:
            ext = p.get("externalIds") or {}
            c = Candidate(
                source="semanticscholar", source_id=p["paperId"], url=p.get("url") or "",
                title=p.get("title") or "", description=(p.get("abstract") or "")[:4000], item_type="paper",
                doi=ext.get("DOI"), year=p.get("year"),
                authors=[a.get("name", "") for a in p.get("authors") or []][:10],
                extra={"pdf_url": (p.get("openAccessPdf") or {}).get("url"), "arxiv_id": ext.get("ArXiv"),
                       "venue": p.get("venue")},
            )
            c.links = extract_urls(c.description)
            out.append(c)
        return out


class ArxivSource(Source):
    name = "arxiv"
    supports_non_latin = False
    NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

    def search(self, query: str) -> list[Candidate]:
        words = [w for w in re.split(r"\s+", query.strip()) if w]
        sq = " AND ".join(f"all:{w}" for w in words)
        r = self.http.request("GET", "https://export.arxiv.org/api/query",
                              params={"search_query": sq, "max_results": self.limit, "sortBy": "relevance"})
        root = ET.fromstring(r.content)
        out = []
        for e in root.findall("a:entry", self.NS):
            aid = (e.findtext("a:id", "", self.NS) or "").rsplit("/abs/", 1)[-1]
            aid_nov = re.sub(r"v\d+$", "", aid)
            summary = re.sub(r"\s+", " ", e.findtext("a:summary", "", self.NS) or "").strip()
            c = Candidate(
                source="arxiv", source_id=aid_nov, url=f"https://arxiv.org/abs/{aid_nov}",
                title=re.sub(r"\s+", " ", e.findtext("a:title", "", self.NS) or "").strip(),
                description=summary, item_type="paper",
                doi=e.findtext("arxiv:doi", None, self.NS),
                authors=[a.findtext("a:name", "", self.NS) for a in e.findall("a:author", self.NS)][:10],
                year=int((e.findtext("a:published", "0000", self.NS) or "0000")[:4]) or None,
                extra={"pdf_url": f"https://arxiv.org/pdf/{aid}", "arxiv_id": aid_nov,
                       "alt_dois": [f"10.48550/arXiv.{aid_nov}"]},
            )
            c.links = extract_urls(summary)
            out.append(c)
        return out


# ---------------------------------------------------------------------------- full-text mining
def fetch_fulltext(http, c: Candidate, max_pdf_bytes: int = 25_000_000) -> str:
    """Fetch open-access PDF or landing page text for a paper (robots.txt honored). Best effort."""
    urls = [c.extra.get("pdf_url"), c.extra.get("oa_url"), c.extra.get("landing_url")]
    for u in [u for u in urls if u]:
        try:
            r = http.request("GET", u, check_robots=True, max_bytes=max_pdf_bytes, ttl=30 * 24 * 3600,
                             raise_for_status=False)
        except RobotsDisallowed:
            c.extra.setdefault("fulltext_skipped", []).append(f"robots:{u}")
            continue
        except HttpError as e:
            c.extra.setdefault("fulltext_skipped", []).append(f"http{e.status}:{u}")
            continue
        if r.status != 200:
            continue
        if r.content[:5] == b"%PDF-" or "pdf" in r.content_type:
            try:
                from pypdf import PdfReader
                reader = PdfReader(io.BytesIO(r.content))
                parts = []
                for page in reader.pages[:40]:
                    parts.append(page.extract_text() or "")
                    # hyperlink annotations often hold the dataset URL
                    for annot in page.get("/Annots") or []:
                        try:
                            a = annot.get_object().get("/A") or {}
                            if a.get("/URI"):
                                parts.append(" " + str(a["/URI"]) + " ")
                        except Exception:
                            pass
                return "\n".join(parts)
            except Exception as e:  # malformed PDFs are common
                c.extra.setdefault("fulltext_skipped", []).append(f"pdf-parse:{type(e).__name__}")
                continue
        if "html" in r.content_type or r.content.lstrip()[:1] == b"<":
            hrefs = re.findall(r'href=["\'](https?://[^"\']+)["\']', r.text)
            return strip_html(r.text) + "\n" + "\n".join(hrefs)
    return ""
