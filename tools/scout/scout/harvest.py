"""Opt-in harvester. Default is a dry run. Downloads go to data/raw/<id>/ with a manifest.

Safety: license gate, per-item size cap, free-disk check, streaming size enforcement, sha256,
safe archive extraction, nothing downloaded is ever executed."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlsplit

import requests

from .http import USER_AGENT, Http
from .models import Candidate, now_iso
from .safe_extract import UnsafeArchive, is_archive_name, safe_extract
from .store import Store

log = logging.getLogger("scout.harvest")

API_HOSTS = {"api.github.com", "codeload.github.com", "zenodo.org", "ndownloader.figshare.com",
             "api.figshare.com", "huggingface.co", "www.kaggle.com", "cdn-lfs.huggingface.co"}
SKIP_KINDS = {"irrelevant", "paper_only", "printed"}


@dataclass
class HarvestConfig:
    ids: list[str] = field(default_factory=list)
    min_score: float | None = None
    licenses: set[str] = field(default_factory=lambda: {"permissive"})
    allow_unknown_license: bool = False
    max_bytes: int = 2 * 2**30
    reserve_bytes: int = 5 * 2**30
    dry_run: bool = True
    extract: bool = True
    raw_dir: Path = Path("data/raw")


@dataclass
class Plan:
    cand: Candidate
    files: list[tuple[str, str, int | None]]  # (name, url, size)
    total: int | None
    ok: bool
    reason: str = ""


def _safe_name(name: str) -> str:
    name = unquote(name).replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^\w.\-+]", "_", name).lstrip(".")
    return name[:180] or "download.bin"


def plan_for(c: Candidate, cfg: HarvestConfig) -> Plan:
    files = [(f.name, f.url, f.size) for f in c.files if f.url and f.url.startswith(("http://", "https://"))]
    if not files and c.download_url:
        name = f"{c.id}.zip" if "zipball" in c.download_url or "/download/" in c.download_url else \
            _safe_name(urlsplit(c.download_url).path) or f"{c.id}.bin"
        files = [(name, c.download_url, c.size_bytes)]
    sizes = [s for _, _, s in files]
    total = sum(s for s in sizes if s) if files and all(s for s in sizes) else (c.size_bytes or None)
    lic = c.license_class or "unknown"
    if not files:
        return Plan(c, [], total, False, f"no direct download (visit {c.url})")
    if lic == "unknown" and not cfg.allow_unknown_license:
        return Plan(c, files, total, False, f"license unclear ({c.license or 'none'}); "
                                           "use --allow-unknown-license after checking manually")
    if lic != "unknown" and "any" not in cfg.licenses and lic not in cfg.licenses:
        return Plan(c, files, total, False, f"license class {lic} not in {sorted(cfg.licenses)}")
    if total and total > cfg.max_bytes:
        return Plan(c, files, total, False, f"size {total/2**30:.2f} GB exceeds cap {cfg.max_bytes/2**30:.2f} GB")
    return Plan(c, files, total, True, "")


def select(store: Store, cfg: HarvestConfig) -> list[Candidate]:
    if cfg.ids:
        out = []
        for i in cfg.ids:
            c = store.get(i)
            if not c:
                log.error("no candidate with id %s", i)
            else:
                out.append(c)
        return out
    if cfg.min_score is None:
        return []
    return [c for c in store.all() if c.score >= cfg.min_score and c.kind not in SKIP_KINDS
            and c.item_type != "paper"]


def free_bytes(path: Path) -> int:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def harvest(store: Store, http: Http, cfg: HarvestConfig, out=print) -> list[dict]:
    results = []
    for c in select(store, cfg):
        p = plan_for(c, cfg)
        size_s = f"{p.total/2**20:.1f} MB" if p.total else "unknown size"
        if not p.ok:
            out(f"SKIP  {c.id}: {p.reason}")
            results.append({"id": c.id, "status": "skipped", "reason": p.reason})
            continue
        need = (p.total or cfg.max_bytes) * (2 if cfg.extract else 1)
        free = free_bytes(cfg.raw_dir)
        if free - need < cfg.reserve_bytes:
            msg = f"insufficient disk: need ~{need/2**30:.2f} GB + reserve {cfg.reserve_bytes/2**30:.0f} GB, " \
                  f"free {free/2**30:.1f} GB"
            out(f"SKIP  {c.id}: {msg}")
            results.append({"id": c.id, "status": "skipped", "reason": msg})
            continue
        dest = cfg.raw_dir / c.id
        if cfg.dry_run:
            out(f"PLAN  {c.id} [{c.license} / {c.license_class}] {len(p.files)} file(s), {size_s} -> {dest}")
            for name, url, size in p.files[:10]:
                out(f"        {name}  ({(size or 0)/2**20:.1f} MB)  {url}")
            if len(p.files) > 10:
                out(f"        ... {len(p.files) - 10} more")
            results.append({"id": c.id, "status": "planned", "files": len(p.files), "bytes": p.total})
            continue
        results.append(_download(c, p, dest, http, cfg, out))
    if cfg.dry_run:
        out("(dry run — pass --execute to download)")
    return results


def _download(c: Candidate, p: Plan, dest: Path, http: Http, cfg: HarvestConfig, out) -> dict:
    files_dir = dest / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"id": c.id, "title": c.title, "source": c.source, "source_url": c.url, "doi": c.doi,
                "license": c.license, "license_class": c.license_class, "kind": c.kind, "score": c.score,
                "harvested_at": now_iso(), "tool": USER_AGENT, "files": []}
    budget = cfg.max_bytes
    sess = requests.Session()
    sess.headers["User-Agent"] = USER_AGENT
    for name, url, _ in p.files:
        host = urlsplit(url).netloc
        if host not in API_HOSTS and not http.robots_allowed(url):
            out(f"  robots.txt disallows {url}; skipping")
            continue
        auth, headers = None, {}
        if host == "www.kaggle.com":
            from .sources.repositories import KaggleSource
            auth = KaggleSource(http).creds
        if host == "api.github.com":
            from .sources.github import github_token
            tok = github_token()
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
        target = files_dir / _safe_name(name)
        part = target.with_suffix(target.suffix + ".part")
        h = hashlib.sha256()
        n = 0
        try:
            with sess.get(url, stream=True, timeout=(10, 120), auth=auth, headers=headers,
                          allow_redirects=True) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        n += len(chunk)
                        if n > budget:
                            raise IOError(f"size cap {cfg.max_bytes} bytes exceeded while downloading")
                        h.update(chunk)
                        f.write(chunk)
        except (requests.RequestException, IOError) as e:
            part.unlink(missing_ok=True)
            out(f"  FAILED {name}: {e}")
            manifest["files"].append({"name": name, "url": url, "error": str(e)[:200]})
            continue
        os.replace(part, target)
        os.chmod(target, 0o644)
        budget -= n
        entry = {"name": target.name, "url": url, "bytes": n, "sha256": h.hexdigest()}
        if cfg.extract and (is_archive_name(target.name) or target.name.endswith(".zip")):
            xdir = dest / "extracted" / re.sub(r"(\.tar)?\.[a-z0-9]+$", "", target.name)
            try:
                entry["extracted_files"] = safe_extract(target, xdir, max_total_bytes=cfg.max_bytes * 5)
                entry["extracted_to"] = str(xdir.relative_to(dest))
            except (UnsafeArchive, OSError, EOFError) as e:
                shutil.rmtree(xdir, ignore_errors=True)
                entry["extract_error"] = str(e)[:200]
                out(f"  refused to extract {target.name}: {e}")
        manifest["files"].append(entry)
        out(f"  got {target.name} ({n/2**20:.1f} MB) sha256={h.hexdigest()[:12]}…")
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    out(f"DONE  {c.id} -> {dest}")
    return {"id": c.id, "status": "downloaded", "dest": str(dest), "files": len(manifest["files"])}
