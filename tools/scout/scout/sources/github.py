from __future__ import annotations

import base64
import os
import shutil
import subprocess

from ..http import HttpError
from ..models import Candidate, FileEntry
from .base import Source

API = "https://api.github.com"


def github_token() -> str | None:
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        return tok.strip()
    if shutil.which("gh"):
        try:
            out = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=10)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return None


class GitHubSource(Source):
    name = "github"

    def __init__(self, http, limit=20, code_search: bool = True):
        super().__init__(http, limit)
        self.token = github_token()
        self.code_search = code_search and bool(self.token)  # code search requires auth

    def _headers(self):
        h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _get(self, path, params=None, **kw):
        return self.http.get_json(API + path, params=params, headers=self._headers(), **kw)

    def search(self, query: str) -> list[Candidate]:
        out: list[Candidate] = []
        data = self._get("/search/repositories", {"q": query, "per_page": self.limit, "sort": "best-match"})
        for r in data.get("items", []):
            out.append(self._repo_to_cand(r))
        if self.code_search:
            # Code search: look for READMEs / dataset loaders mentioning the query.
            try:
                cs = self._get("/search/code", {"q": f"{query} in:file", "per_page": min(self.limit, 20)})
                seen = {c.source_id for c in out}
                for it in cs.get("items", []):
                    repo = it.get("repository") or {}
                    full = repo.get("full_name")
                    if not full or full in seen:
                        continue
                    seen.add(full)
                    c = self._repo_to_cand(repo)
                    c.extra["matched_file"] = it.get("path")
                    out.append(c)
            except HttpError as e:
                self.log.info("code search failed (%s); continuing", e.status)
        return out

    def _repo_to_cand(self, r: dict) -> Candidate:
        lic = (r.get("license") or {}).get("spdx_id") if r.get("license") else None
        c = Candidate(
            source="github", source_id=r["full_name"], url=r.get("html_url") or f"https://github.com/{r['full_name']}",
            title=r.get("name") or r["full_name"], description=r.get("description") or "", item_type="repo",
            authors=[(r.get("owner") or {}).get("login", "")], license=lic if lic and lic != "NOASSERTION" else None,
            size_bytes=(r.get("size") or 0) * 1024 or None,
            download_url=f"{API}/repos/{r['full_name']}/zipball",
            extra={"tags": r.get("topics") or [], "stars": r.get("stargazers_count"), "fork": r.get("fork"),
                   "pushed_at": r.get("pushed_at"), "default_branch": r.get("default_branch")},
        )
        if r.get("homepage"):
            c.links.append(r["homepage"])
        return c

    def enrich(self, c: Candidate) -> Candidate:
        full = c.source_id
        try:
            if c.extra.get("fork") and not c.extra.get("fork_parent"):
                info = self._get(f"/repos/{full}")
                parent = (info.get("parent") or {}).get("full_name")
                if parent:
                    c.extra["fork_parent"] = parent
            if not c.readme:
                rd = self._get(f"/repos/{full}/readme")
                txt = base64.b64decode(rd.get("content", "")).decode("utf-8", "replace")
                c.readme = txt[:6000]
            if not c.files:
                br = c.extra.get("default_branch") or "HEAD"
                tree = self._get(f"/repos/{full}/git/trees/{br}", {"recursive": "1"})
                entries = [t for t in tree.get("tree", []) if t.get("type") == "blob"]
                c.extra["file_count"] = len(entries)
                img = [t for t in entries if t["path"].lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif",
                                                                         ".tiff", ".pgm"))]
                c.extra["image_count"] = len(img)
                notable = [t for t in entries if not t["path"].lower().endswith((".png", ".jpg", ".jpeg", ".bmp",
                                                                                  ".tif", ".tiff", ".pgm"))]
                c.files = [FileEntry(t["path"], None, t.get("size")) for t in notable[:200]]
        except HttpError as e:
            self.log.debug("enrich %s failed: %s", full, e)
        return c
