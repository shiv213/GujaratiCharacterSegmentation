"""SQLite-backed catalog with key-based de-duplication."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import sqlite3
from pathlib import Path

from .models import Candidate, now_iso
from .textutil import doi_to_key, normalize_url

TYPE_PRIORITY = {"dataset": 5, "repo": 4, "model": 3, "paper": 2, "link": 1}


def slug(s: str, n: int = 60) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-").lower()
    return s[:n].strip("-") or "x"


def dedup_keys(c: Candidate) -> list[str]:
    keys: list[str] = [f"{c.source}:{c.source_id}".lower()]
    for u in [c.url, *(c.extra.get("alt_urls") or [])]:
        n = normalize_url(u)
        if n:
            keys.append(n)
    keys += doi_to_key(c.doi)
    for alt in c.extra.get("alt_dois") or []:
        keys += doi_to_key(alt)
    if c.extra.get("arxiv_id"):
        keys.append("arxiv:" + re.sub(r"v\d+$", "", c.extra["arxiv_id"].lower()))
    if c.extra.get("fork_parent"):
        keys.append(normalize_url("https://github.com/" + c.extra["fork_parent"]))
    if c.item_type == "dataset" and c.source == "huggingface" and len(c.description or "") >= 200:
        # HF re-uploads/mirrors: identical card title + description under different owners
        sig = re.sub(r"\W", "", (c.title + c.description[:300]).lower())
        keys.append("mirror:" + hashlib.sha1(sig.encode()).hexdigest()[:16])
    if c.item_type == "dataset" and c.size_bytes and c.size_bytes > 1_000_000 and c.title:
        sig = re.sub(r"\W", "", c.title.lower()) + str(c.size_bytes)
        keys.append("mirror-size:" + hashlib.sha1(sig.encode()).hexdigest()[:16])
    if c.item_type == "paper" and c.title and len(c.title) > 25:
        keys.append("title:" + re.sub(r"[^a-z0-9]", "", c.title.lower())[:120])
    return list(dict.fromkeys(k for k in keys if k))


def merge(into: Candidate, new: Candidate) -> Candidate:
    """Merge `new` into `into` (same underlying item). Returns the merged record."""
    if TYPE_PRIORITY.get(new.item_type, 0) > TYPE_PRIORITY.get(into.item_type, 0):
        # adopt richer primary metadata, keep bookkeeping
        primary, other = new, into
        primary.id = into.id
        primary.first_seen = into.first_seen
    else:
        primary, other = into, new
    for attr in ("title", "license", "doi", "year", "download_url", "size_bytes"):
        if not getattr(primary, attr) and getattr(other, attr):
            setattr(primary, attr, getattr(other, attr))
    if len(other.description or "") > len(primary.description or "") and primary.item_type == other.item_type:
        primary.description = other.description
    if len(other.readme or "") > len(primary.readme or ""):
        primary.readme = other.readme
    if len(other.files) > len(primary.files):
        primary.files = other.files
    for attr in ("authors", "links", "queries", "found_via", "aliases"):
        setattr(primary, attr, list(dict.fromkeys([*getattr(primary, attr), *getattr(other, attr)])))
    alias = f"{other.source}:{other.source_id}"
    if alias != f"{primary.source}:{primary.source_id}" and alias not in primary.aliases:
        primary.aliases.append(alias)
    for k, v in other.extra.items():
        primary.extra.setdefault(k, v)
    primary.curated = primary.curated or other.curated
    if other.llm and not primary.llm:
        primary.llm = other.llm
    primary.last_seen = now_iso()
    return primary


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS candidates (id TEXT PRIMARY KEY, data TEXT NOT NULL, score REAL,
                                                   updated TEXT);
            CREATE TABLE IF NOT EXISTS keys (key TEXT PRIMARY KEY, id TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS queries (query TEXT NOT NULL, source TEXT NOT NULL, origin TEXT,
                                                last_run TEXT, n_results INTEGER, error TEXT,
                                                PRIMARY KEY (query, source));
            CREATE TABLE IF NOT EXISTS query_pool (query TEXT PRIMARY KEY, origin TEXT, priority REAL,
                                                   added TEXT);
            CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, started TEXT, finished TEXT,
                                             info TEXT);
        """)
        self.db.commit()

    # ------------------------------------------------------------ candidates
    def get(self, cid: str) -> Candidate | None:
        row = self.db.execute("SELECT data FROM candidates WHERE id=?", (cid,)).fetchone()
        if not row:
            row = self.db.execute(
                "SELECT c.data FROM keys k JOIN candidates c ON c.id=k.id WHERE k.key=?", (cid.lower(),)).fetchone()
        return Candidate.from_dict(json.loads(row[0])) if row else None

    def all(self) -> list[Candidate]:
        return [Candidate.from_dict(json.loads(r[0])) for r in
                self.db.execute("SELECT data FROM candidates ORDER BY score DESC")]

    def save(self, c: Candidate) -> None:
        self.db.execute("INSERT OR REPLACE INTO candidates (id, data, score, updated) VALUES (?,?,?,?)",
                        (c.id, json.dumps(c.to_dict(), ensure_ascii=False), c.score, now_iso()))
        for k in dedup_keys(c):
            self.db.execute("INSERT OR REPLACE INTO keys (key, id) VALUES (?,?)", (k, c.id))

    def upsert(self, c: Candidate) -> tuple[Candidate, bool]:
        """Insert or merge. Returns (stored candidate, is_new)."""
        keys = dedup_keys(c)
        ids = []
        for k in keys:
            row = self.db.execute("SELECT id FROM keys WHERE key=?", (k,)).fetchone()
            if row and row[0] not in ids:
                ids.append(row[0])
        if not ids:
            c.id = c.id or f"{c.source}-{slug(c.source_id)}"
            base, i = c.id, 2
            while self.db.execute("SELECT 1 FROM candidates WHERE id=?", (c.id,)).fetchone():
                c.id = f"{base}-{i}"; i += 1
            self.save(c)
            return c, True
        existing = [self.get(i) for i in ids]
        existing = [e for e in existing if e]
        merged = existing[0]
        for e in existing[1:]:  # new item bridged two records -> collapse them
            merged = merge(merged, e)
            self.db.execute("DELETE FROM candidates WHERE id=?", (e.id,))
            self.db.execute("UPDATE keys SET id=? WHERE id=?", (merged.id, e.id))
        merged = merge(merged, c)
        self.save(merged)
        return merged, False

    def commit(self):
        self.db.commit()

    # ------------------------------------------------------------ queries
    def query_last_run(self, query: str, source: str) -> str | None:
        row = self.db.execute("SELECT last_run FROM queries WHERE query=? AND source=?",
                              (query.lower(), source)).fetchone()
        return row[0] if row else None

    def record_query(self, query: str, source: str, origin: str, n: int, error: str | None = None):
        self.db.execute("INSERT OR REPLACE INTO queries VALUES (?,?,?,?,?,?)",
                        (query.lower(), source, origin, now_iso(), n, error))

    def is_stale(self, query: str, source: str, days: float) -> bool:
        lr = self.query_last_run(query, source)
        if not lr:
            return True
        age = _dt.datetime.now(_dt.timezone.utc) - _dt.datetime.fromisoformat(lr)
        return age.total_seconds() > days * 86400

    def add_to_pool(self, query: str, origin: str, priority: float) -> bool:
        q = query.strip()
        if not q:
            return False
        cur = self.db.execute("INSERT OR IGNORE INTO query_pool VALUES (?,?,?,?)",
                              (q.lower(), origin, priority, now_iso()))
        return cur.rowcount > 0

    def pool(self) -> list[tuple[str, str, float]]:
        return list(self.db.execute("SELECT query, origin, priority FROM query_pool ORDER BY priority DESC, added"))

    def query_log(self) -> list[tuple]:
        return list(self.db.execute(
            "SELECT query, source, origin, last_run, n_results, error FROM queries ORDER BY last_run DESC"))
