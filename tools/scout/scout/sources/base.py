from __future__ import annotations

import logging

from ..http import Http
from ..models import Candidate


class Source:
    """A pluggable discovery backend. Subclasses implement `search(query) -> list[Candidate]`."""

    name = "base"
    #: queries are pre-filtered: a source with narrow semantics may skip non-Latin queries etc.
    supports_non_latin = True

    def __init__(self, http: Http, limit: int = 20):
        self.http = http
        self.limit = limit
        self.log = logging.getLogger(f"scout.{self.name}")

    def available(self) -> tuple[bool, str]:
        """(usable, reason). Sources missing credentials return False and are skipped gracefully."""
        return True, ""

    def search(self, query: str) -> list[Candidate]:
        raise NotImplementedError

    def enrich(self, c: Candidate) -> Candidate:
        """Optionally fetch more detail (README, file list) for a promising candidate."""
        return c
