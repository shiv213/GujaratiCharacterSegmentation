from __future__ import annotations

import os

from ..http import HttpError
from ..models import Candidate, FileEntry
from ..textutil import strip_html
from .base import Source

API = "https://huggingface.co/api"


class HuggingFaceSource(Source):
    name = "huggingface"

    def _headers(self):
        tok = os.environ.get("HF_TOKEN")
        return {"Authorization": f"Bearer {tok}"} if tok else None

    def search(self, query: str) -> list[Candidate]:
        out = []
        for kind in ("datasets", "models"):
            try:
                items = self.http.get_json(f"{API}/{kind}", params={"search": query, "limit": self.limit,
                                                                    "full": "true"}, headers=self._headers())
            except HttpError as e:
                self.log.info("%s search failed: %s", kind, e)
                continue
            for it in items:
                out.append(self._to_cand(it, kind))
        return out

    def _to_cand(self, it: dict, kind: str) -> Candidate:
        rid = it.get("id") or it.get("modelId")
        card = it.get("cardData") or {}
        tags = it.get("tags") or []
        lic = card.get("license") or next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
        if isinstance(lic, list):
            lic = lic[0] if lic else None
        langs = card.get("language") or [t.split(":", 1)[1] for t in tags if t.startswith("language:")]
        if isinstance(langs, str):
            langs = [langs]
        prefix = "datasets/" if kind == "datasets" else ""
        c = Candidate(
            source="huggingface", source_id=f"{prefix}{rid}", url=f"https://huggingface.co/{prefix}{rid}",
            title=card.get("pretty_name") or rid, description=strip_html(it.get("description") or "")[:3000],
            item_type="dataset" if kind == "datasets" else "model", authors=[it.get("author") or ""],
            license=lic, extra={"tags": [t for t in tags if not t.startswith(("license:", "region:"))],
                                "languages": langs, "downloads": it.get("downloads"), "hf_kind": kind,
                                "gated": it.get("gated")},
        )
        sib = it.get("siblings") or []
        if sib:
            c.files = [FileEntry(s.get("rfilename"), None, s.get("size")) for s in sib[:300]]
        return c

    def enrich(self, c: Candidate) -> Candidate:
        kind = c.extra.get("hf_kind", "datasets")
        rid = c.source_id.removeprefix("datasets/")
        try:
            info = self.http.get_json(f"{API}/{kind}/{rid}", params={"blobs": "true"}, headers=self._headers())
            sib = info.get("siblings") or []
            img = [s for s in sib if s.get("rfilename", "").lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
            c.extra["image_count"] = len(img)
            c.files = [FileEntry(s["rfilename"],
                                 f"https://huggingface.co/{'datasets/' if kind == 'datasets' else ''}{rid}"
                                 f"/resolve/main/{s['rfilename']}", s.get("size"))
                       for s in sib if s.get("rfilename")][:5000]
            sizes = [s.get("size") or 0 for s in sib]
            c.size_bytes = sum(sizes) or c.size_bytes
            base = "https://huggingface.co/" + ("datasets/" if kind == "datasets" else "")
            rd = self.http.request("GET", f"{base}{rid}/raw/main/README.md", raise_for_status=False,
                                   headers=self._headers())
            if rd.status == 200:
                c.readme = rd.text[:6000]
        except HttpError as e:
            self.log.debug("enrich %s failed: %s", rid, e)
        return c
