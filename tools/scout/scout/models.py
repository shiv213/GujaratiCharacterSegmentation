"""Core data model."""
from __future__ import annotations

import dataclasses
import datetime as _dt
from dataclasses import dataclass, field
from typing import Any

KINDS = (
    "offline_char", "online_stroke", "word", "line", "printed",
    "code_only", "paper_only", "irrelevant", "unknown",
)


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class FileEntry:
    name: str
    url: str | None = None
    size: int | None = None  # bytes
    checksum: str | None = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class Candidate:
    """A discovered item that may contain handwritten Gujarati data."""

    source: str                 # module that found it (github, zenodo, ...)
    source_id: str              # id within the source (owner/repo, record id, ...)
    url: str                    # human landing page
    title: str = ""
    description: str = ""
    item_type: str = "dataset"  # dataset | repo | model | paper | link
    authors: list[str] = field(default_factory=list)
    license: str | None = None
    doi: str | None = None
    year: int | None = None
    download_url: str | None = None
    files: list[FileEntry] = field(default_factory=list)
    size_bytes: int | None = None
    readme: str = ""            # excerpt only
    links: list[str] = field(default_factory=list)  # outbound links (papers -> datasets)
    extra: dict[str, Any] = field(default_factory=dict)
    # bookkeeping
    id: str = ""
    queries: list[str] = field(default_factory=list)
    found_via: list[str] = field(default_factory=list)  # e.g. "paper:openalex-W123"
    aliases: list[str] = field(default_factory=list)    # merged duplicate ids/urls
    first_seen: str = field(default_factory=now_iso)
    last_seen: str = field(default_factory=now_iso)
    # scoring
    score: float = 0.0
    heuristic_score: float = 0.0
    score_reasons: list[str] = field(default_factory=list)
    kind: str = "unknown"
    license_class: str = "unknown"
    llm: dict[str, Any] | None = None
    curated: bool = False

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Candidate":
        d = dict(d)
        d["files"] = [FileEntry(**f) for f in d.get("files", [])]
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def text(self) -> str:
        parts = [self.title, self.description, self.readme, " ".join(self.extra.get("tags", []) or [])]
        return "\n".join(p for p in parts if p)
