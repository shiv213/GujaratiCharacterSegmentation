"""Text helpers: Gujarati detection, license classification, link extraction, URL/DOI normalisation."""
from __future__ import annotations

import html
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

GUJ_RE = re.compile(r"[઀-૿]")


def gujarati_ratio(text: str) -> tuple[int, float]:
    """(count of Gujarati codepoints, fraction of letters that are Gujarati)."""
    if not text:
        return 0, 0.0
    n = len(GUJ_RE.findall(text))
    letters = sum(1 for c in text if c.isalpha()) or 1
    return n, n / letters


def strip_html(s: str) -> str:
    s = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


# ----------------------------------------------------------------- licenses
_LICENSE_PATTERNS = [
    # (regex, normalized id, class)
    (r"\bcc[-_ ]?0\b|cc0[-_ ]1\.0|public domain dedication|\bpddl\b", "CC0-1.0", "permissive"),
    (r"cc[-_ ]?by[-_ ]?nc[-_ ]?sa|attribution[- ]noncommercial[- ]sharealike", "CC-BY-NC-SA", "noncommercial"),
    (r"cc[-_ ]?by[-_ ]?nc[-_ ]?nd|attribution[- ]noncommercial[- ]noderiv", "CC-BY-NC-ND", "noncommercial"),
    (r"cc[-_ ]?by[-_ ]?nc|attribution[- ]non[- ]?commercial", "CC-BY-NC", "noncommercial"),
    (r"cc[-_ ]?by[-_ ]?nd|attribution[- ]noderiv", "CC-BY-ND", "noderivatives"),
    (r"cc[-_ ]?by[-_ ]?sa|attribution[- ]sharealike|share[- ]alike", "CC-BY-SA", "copyleft"),
    (r"\bcc[-_ ]?by\b|creative commons attribution(?! non)(?!-non)|\bodc[-_ ]?by\b", "CC-BY", "permissive"),
    (r"\bmit\b(?: license)?", "MIT", "permissive"),
    (r"apache[-_ ]?(?:license[-_ ]?)?(?:2|version 2)", "Apache-2.0", "permissive"),
    (r"\bbsd[-_ ]?[23]?", "BSD", "permissive"),
    (r"\bunlicense\b", "Unlicense", "permissive"),
    (r"\bisc\b license|^isc$", "ISC", "permissive"),
    (r"\bagpl", "AGPL", "copyleft"),
    (r"\blgpl", "LGPL", "copyleft"),
    (r"\bgpl", "GPL", "copyleft"),
    (r"\bodbl\b", "ODbL", "copyleft"),
    (r"\bmpl[-_ ]?2", "MPL-2.0", "copyleft"),
    (r"open data commons", "ODC", "permissive"),
    (r"for research purposes only|non[- ]commercial research|academic use only", "research-only", "noncommercial"),
]
_LICENSE_RES = [(re.compile(p, re.I), n, c) for p, n, c in _LICENSE_PATTERNS]
LICENSE_CLASSES = ("permissive", "copyleft", "noncommercial", "noderivatives", "unknown")


def classify_license(raw: str | None) -> tuple[str | None, str]:
    """Return (normalized license id, class). Class in LICENSE_CLASSES."""
    if not raw:
        return None, "unknown"
    s = str(raw).strip()
    if s.lower() in ("other", "unknown", "none", "noassertion", "other license", "unspecified", ""):
        return s or None, "unknown"
    for rx, name, cls in _LICENSE_RES:
        if rx.search(s):
            return name, cls
    return s, "unknown"


def detect_license_in_text(text: str) -> str | None:
    """Find an explicit license statement in README/description text."""
    if not text:
        return None
    m = re.search(r"(?i)(?:licen[cs]e[ds]?|released)\s*(?:under|:|is)?\s*(?:the\s+)?([^\n.;]{2,80})", text)
    if m:
        name, cls = classify_license(m.group(1))
        if cls != "unknown":
            return name
    for rx in (r"creativecommons\.org/licenses/([a-z\-]+)/", r"creativecommons\.org/publicdomain/zero"):
        m = re.search(rx, text, re.I)
        if m:
            return classify_license("cc-" + m.group(1) if m.groups() else "cc0")[0]
    return None


# ----------------------------------------------------------------- links
URL_RE = re.compile(r"""https?://[^\s<>"'\)\]\}]+""", re.I)
DATA_HOSTS = (
    "github.com", "gitlab.com", "zenodo.org", "figshare.com", "kaggle.com", "huggingface.co",
    "data.mendeley.com", "drive.google.com", "dropbox.com", "ieee-dataport.org", "osf.io",
    "dataverse", "archive.org", "bitbucket.org", "sourceforge.net", "tdil-dc.in", "tdil.meity.gov.in",
    "cvit.iiit.ac.in", "ilocr.iiit.ac.in", "onedrive.live.com", "1drv.ms", "box.com", "paperswithcode.com",
    "kaggle.com", "data.gov.in", "doi.org/10.5281", "doi.org/10.17632", "doi.org/10.6084",
)


def extract_urls(text: str) -> list[str]:
    out, seen = [], set()
    for m in URL_RE.finditer(text or ""):
        u = m.group(0).rstrip(".,;:")
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


_ITEM_PATTERNS = [
    r"^https://github\.com/[\w.\-]+/[\w.\-]+$",
    r"^https://gitlab\.com/[\w.\-]+/[\w.\-]+",
    r"^zenodo:\d+$", r"^mendeley:\w+$",
    r"^doi:10\.(?:5281|17632|6084|7910|21227|5061|17605|25919|34740|57745)/",  # data-repository DOI prefixes
    r"^https://huggingface\.co/datasets/[^/]+/[^/]+$",
    r"^https://kaggle\.com/datasets/[^/]+/[^/]+$",
    r"^https://(?:[\w-]+\.)?figshare\.com/(?:articles|s|ndownloader)/",
    r"^https://drive\.google\.com/(?:file|drive|open|uc)", r"^https://(?:dl\.)?dropbox\.com/(?:s|sh|scl)/",
    r"^https://ieee-dataport\.org/(?:documents|open-access)/",
    r"^https://osf\.io/\w{5}$", r"^https://archive\.org/details/",
    r"dataverse[\w.\-]*/(?:dataset|citation)", r"^https://(?:1drv\.ms|onedrive\.live\.com)/",
    r"^https://(?:www\.)?tdil-dc\.in/", r"^https://cvit\.iiit\.ac\.in/.*(?:data|research)",
    r"^https://ilocr\.iiit\.ac\.in/", r"^https://data\.gov\.in/(?:resource|catalog)/",
]
_ITEM_RES = [re.compile(p, re.I) for p in _ITEM_PATTERNS]
_GITHUB_RESERVED = {"about", "features", "pricing", "login", "join", "orgs", "topics", "sponsors", "site",
                    "marketplace", "settings", "apps", "collections", "trending", "explore", "security",
                    # platform-owned orgs linked from landing-page footers
                    "zenodo", "inveniosoftware", "figshare", "huggingface", "kaggle", "openalex", "ourresearch",
                    "allenai", "arxiv", "elsevier", "springernature", "ieee", "mendeley", "datacite", "cern"}


def is_data_link(url: str) -> bool:
    """True only for URLs that point at a specific dataset/repo/file — not platform boilerplate
    (about.zenodo.org, github.com/about, help pages ...)."""
    n = normalize_url(url) or ""
    if n.startswith("https://github.com/") and n.split("/")[3] in _GITHUB_RESERVED:
        return False
    return any(rx.search(n) for rx in _ITEM_RES)


DATASET_NAME_RE = re.compile(
    r"\b((?:[A-Z][\w\-]*[A-Z0-9][\w\-]*|[A-Z][a-z]+)(?:[ \-][A-Z][\w\-]+){0,3})\s+(?:dataset|database|corpus|benchmark)\b")


def extract_dataset_names(text: str) -> list[str]:
    names = []
    for m in DATASET_NAME_RE.finditer(text or ""):
        n = m.group(1).strip()
        if n.lower() in {"the", "this", "our", "a", "proposed", "new", "standard", "benchmark", "public", "large",
                         "in", "on", "we", "these", "for", "and", "with", "from", "using", "an"}:
            continue
        if len(n) < 3:
            continue
        names.append(n)
    return list(dict.fromkeys(names))


# ----------------------------------------------------------------- normalisation
_TRACKING = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "ref", "fbclid", "gclid"}


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    d = doi.strip().lower()
    d = re.sub(r"^(?:https?://)?(?:dx\.)?doi\.org/", "", d)
    d = re.sub(r"^doi:\s*", "", d)
    return d.rstrip(".") or None


def normalize_url(url: str | None) -> str | None:
    """Canonical form for dedup: https, no www, no fragment/tracking, no trailing slash, repo roots."""
    if not url:
        return None
    url = url.strip()
    if not re.match(r"^[a-z]+://", url, re.I):
        url = "https://" + url
    try:
        p = urlsplit(url)
    except ValueError:  # e.g. malformed IPv6 brackets in text-mined URLs
        return url.lower()
    host = p.netloc.lower().split("@")[-1]
    host = re.sub(r":(80|443)$", "", host)
    if host.startswith("www."):
        host = host[4:]
    path = re.sub(r"/{2,}", "/", p.path)
    query = urlencode(sorted((k, v) for k, v in parse_qsl(p.query) if k.lower() not in _TRACKING))
    if host in ("doi.org", "dx.doi.org") and normalize_doi(path.lstrip("/")):
        return "doi:" + normalize_doi(path.lstrip("/"))
    if host == "github.com":
        segs = [s for s in path.split("/") if s]
        if len(segs) >= 2:
            owner, repo = segs[0].lower(), segs[1].lower()
            repo = re.sub(r"\.git$", "", repo)
            return f"https://github.com/{owner}/{repo}"
    if host == "zenodo.org":
        m = re.match(r"^/(?:records?|deposit|api/records)/(\d+)", path)
        if m:
            return f"zenodo:{m.group(1)}"
    if host == "huggingface.co":
        segs = [s for s in path.split("/") if s]
        if segs and segs[0] in ("datasets", "spaces") and len(segs) >= 3:
            return f"https://huggingface.co/{segs[0]}/{segs[1].lower()}/{segs[2].lower()}"
        if len(segs) >= 2 and segs[0] not in ("datasets", "spaces", "papers", "docs", "api"):
            return f"https://huggingface.co/{segs[0].lower()}/{segs[1].lower()}"
    if host == "kaggle.com":
        segs = [s for s in path.split("/") if s]
        if len(segs) >= 3 and segs[0] == "datasets":
            return f"https://kaggle.com/datasets/{segs[1].lower()}/{segs[2].lower()}"
    if host == "arxiv.org":
        m = re.match(r"^/(?:abs|pdf)/([\w.\-/]+?)(?:v\d+)?(?:\.pdf)?$", path)
        if m:
            return f"arxiv:{m.group(1).lower()}"
    if host == "data.mendeley.com":
        m = re.match(r"^/datasets/(\w+)", path)
        if m:
            return f"mendeley:{m.group(1).lower()}"
    path = path.rstrip("/") or ""
    return urlunsplit(("https", host, path, query, ""))


def doi_to_key(doi: str | None) -> list[str]:
    """Repository-specific aliases for a DOI (e.g. Zenodo DOIs map to record ids)."""
    d = normalize_doi(doi)
    if not d:
        return []
    keys = ["doi:" + d]
    m = re.match(r"10\.5281/zenodo\.(\d+)", d)
    if m:
        keys.append(f"zenodo:{m.group(1)}")
    m = re.match(r"10\.17632/(\w+)", d)
    if m:
        keys.append(f"mendeley:{m.group(1).lower()}")
    m = re.match(r"10\.48550/arxiv\.(.+)", d)
    if m:
        keys.append(f"arxiv:{m.group(1)}")
    return keys
