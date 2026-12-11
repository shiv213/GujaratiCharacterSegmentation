"""HTTP client: generic User-Agent, per-host rate limiting, retries, robots.txt, disk cache."""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import threading
import time
import urllib.robotparser
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import requests

log = logging.getLogger("scout.http")

USER_AGENT = "gujarati-hw-scout/0.1"

# Minimum seconds between requests per host (conservative, below documented limits).
DEFAULT_INTERVALS = {
    "api.github.com": 2.2,          # search API: 30/min authenticated, 10/min anon
    "huggingface.co": 0.5,
    "zenodo.org": 1.1,              # 60/min guest
    "api.figshare.com": 1.0,
    "api.openalex.org": 0.3,
    "api.semanticscholar.org": 3.5,  # shared anon pool; be gentle
    "export.arxiv.org": 3.1,        # arXiv asks for >=3s
    "api.datacite.org": 0.5,
    "www.kaggle.com": 1.0,
    "api.anthropic.com": 0.2,
}
DEFAULT_INTERVAL_OTHER = 1.5
# hosts whose anonymous pools are often exhausted: fail fast, retry on the next scheduled run
HOST_MAX_RETRIES = {"api.semanticscholar.org": 2}


class RobotsDisallowed(Exception):
    pass


class HttpError(Exception):
    def __init__(self, status: int, url: str, body: str = ""):
        super().__init__(f"HTTP {status} for {url}: {body[:200]}")
        self.status = status
        self.url = url


@dataclass
class Response:
    status: int
    url: str
    headers: dict
    content: bytes
    from_cache: bool = False

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.content)

    @property
    def content_type(self) -> str:
        return self.headers.get("content-type", "").lower()


class Http:
    def __init__(self, cache_dir: Path | None, ttl_hours: float = 24 * 7, offline: bool = False,
                 max_retries: int = 4, intervals: dict | None = None, sleep=time.sleep):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl_hours * 3600
        self.offline = offline
        self.max_retries = max_retries
        self.intervals = dict(DEFAULT_INTERVALS, **(intervals or {}))
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._last: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._lock = threading.Lock()
        self._sleep = sleep
        self.stats = {"requests": 0, "cache_hits": 0, "errors": 0}

    # ---------------------------------------------------------------- cache
    def _key(self, method: str, url: str, params, body, headers_for_key) -> str:
        blob = json.dumps([method, url, params or {}, body, headers_for_key or {}], sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _cache_path(self, key: str) -> Path | None:
        if not self.cache_dir:
            return None
        return self.cache_dir / key[:2] / f"{key}.json"

    def _cache_get(self, key: str, ttl: float) -> Response | None:
        p = self._cache_path(key)
        if not p or not p.exists():
            return None
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            return None
        if not self.offline and time.time() - d["ts"] > ttl:
            return None
        self.stats["cache_hits"] += 1
        return Response(d["status"], d["url"], d["headers"], base64.b64decode(d["body"]), from_cache=True)

    def _cache_put(self, key: str, r: Response) -> None:
        p = self._cache_path(key)
        if not p:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "ts": time.time(), "status": r.status, "url": r.url,
            "headers": {k: v for k, v in r.headers.items() if k in ("content-type", "link")},
            "body": base64.b64encode(r.content).decode(),
        }))
        os.replace(tmp, p)

    # ---------------------------------------------------------------- politeness
    def _throttle(self, host: str) -> None:
        with self._lock:
            interval = self.intervals.get(host, DEFAULT_INTERVAL_OTHER)
            wait = self._last.get(host, 0) + interval - time.monotonic()
            if wait > 0:
                self._sleep(wait)
            self._last[host] = time.monotonic()

    def robots_allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        base = f"{parts.scheme}://{parts.netloc}"
        if base not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.request("GET", base + "/robots.txt", check_robots=False, ttl=24 * 3600,
                                 raise_for_status=False, max_bytes=512_000)
                if r.status >= 500 or r.status in (401, 403):
                    rp.disallow_all = True  # per RFC 9309: treat as unreachable -> disallow
                elif r.status >= 400:
                    rp.allow_all = True
                else:
                    rp.parse(r.text.splitlines())
            except Exception as e:  # network failure -> be conservative
                log.debug("robots fetch failed for %s: %s", base, e)
                rp.disallow_all = True
            self._robots[base] = rp
        rp = self._robots[base]
        return rp.can_fetch(USER_AGENT, url)

    # ---------------------------------------------------------------- main API
    def request(self, method: str, url: str, *, params=None, json_body=None, headers=None,
                auth=None, check_robots: bool = False, ttl: float | None = None, cache: bool = True,
                raise_for_status: bool = True, max_bytes: int = 50_000_000,
                cache_key_headers: dict | None = None) -> Response:
        """Perform a request. `check_robots=True` for any non-API (HTML/PDF) fetch."""
        if check_robots and not self.robots_allowed(url):
            raise RobotsDisallowed(url)
        ttl = self.ttl if ttl is None else ttl
        key = self._key(method, url, params, json_body, cache_key_headers)
        if cache:
            hit = self._cache_get(key, ttl)
            if hit is not None:
                if raise_for_status and hit.status >= 400:
                    raise HttpError(hit.status, url, hit.text)
                return hit
        if self.offline:
            raise HttpError(599, url, "offline mode and not cached")
        host = urlsplit(url).netloc
        attempt = 0
        while True:
            self._throttle(host)
            self.stats["requests"] += 1
            try:
                resp = self.session.request(method, url, params=params, json=json_body, headers=headers,
                                            auth=auth, timeout=(10, 60), stream=True)
                content = b""
                for chunk in resp.iter_content(65536):
                    content += chunk
                    if len(content) > max_bytes:
                        resp.close()
                        raise HttpError(413, url, f"response exceeds {max_bytes} bytes")
            except requests.RequestException as e:
                attempt += 1
                if attempt > self.max_retries:
                    self.stats["errors"] += 1
                    raise HttpError(0, url, str(e)) from e
                self._sleep(min(60, 2 ** attempt))
                continue
            status = resp.status_code
            body_text = content[:4000].decode("utf-8", errors="replace")
            if status == 429 or status >= 500 or (status == 403 and "rate limit" in body_text.lower()):
                attempt += 1
                if attempt > HOST_MAX_RETRIES.get(host, self.max_retries):
                    self.stats["errors"] += 1
                    raise HttpError(status, url, body_text)
                wait = _retry_after(resp) or min(90, 3 * 2 ** attempt)
                log.info("%s %s -> %s; backing off %.0fs", method, host, status, wait)
                self._sleep(wait)
                continue
            # store the requested URL without params (params may carry API keys)
            r = Response(status, url, {k.lower(): v for k, v in resp.headers.items()}, content)
            if cache and status < 500 and status != 429:
                self._cache_put(key, r)
            if raise_for_status and status >= 400:
                self.stats["errors"] += 1
                raise HttpError(status, url, r.text)
            return r

    def get_json(self, url: str, **kw):
        return self.request("GET", url, **kw).json()

    def post_json(self, url: str, body, **kw):
        return self.request("POST", url, json_body=body, **kw).json()


def _retry_after(resp) -> float | None:
    ra = resp.headers.get("Retry-After")
    if ra:
        try:
            return min(120.0, float(ra))
        except ValueError:
            return None
    reset = resp.headers.get("X-RateLimit-Reset") or resp.headers.get("x-ratelimit-reset")
    if reset and resp.headers.get("X-RateLimit-Remaining", "1") == "0":
        try:
            return max(1.0, min(120.0, float(reset) - time.time() + 1))
        except ValueError:
            return None
    return None
