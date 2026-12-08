"""Sources + pipeline + harvester against mocked HTTP (no network)."""
import io
import json
import re
import zipfile

import pytest
import responses

from scout.discover import DiscoverConfig, Discoverer
from scout.harvest import HarvestConfig, harvest, plan_for
from scout.http import USER_AGENT, Http
from scout.models import Candidate, FileEntry
from scout.sources.repositories import ZenodoSource
from scout.store import Store


@pytest.fixture
def http(tmp_path):
    return Http(tmp_path / "cache", sleep=lambda s: None)


ZEN_HIT = {
    "id": 777, "doi": "10.5281/zenodo.777", "conceptdoi": "10.5281/zenodo.776",
    "links": {"self_html": "https://zenodo.org/records/777"},
    "metadata": {"title": "Gujarati Handwritten Character Dataset", "description": "<p>Handwritten ગુજરાતી "
                 "characters, 30k images. Code: https://github.com/someone/guj-hw</p>",
                 "resource_type": {"type": "dataset"}, "license": {"id": "cc-by-4.0"},
                 "creators": [{"name": "A. Person"}], "publication_date": "2023-01-01"},
    "files": [{"key": "data.zip", "size": 1000, "links": {"self": "https://zenodo.org/api/records/777/files/data.zip/content"}}],
}


@responses.activate
def test_zenodo_parse_and_user_agent(http):
    responses.get("https://zenodo.org/api/records", json={"hits": {"hits": [ZEN_HIT]}})
    out = ZenodoSource(http).search("gujarati handwritten")
    assert len(out) == 1 and out[0].license == "cc-by-4.0" and out[0].files[0].size == 1000
    req = responses.calls[0].request
    assert req.headers["User-Agent"] == USER_AGENT
    assert "gujarati+AND+handwritten" in req.url
    # second call served from disk cache
    ZenodoSource(http).search("gujarati handwritten")
    assert len(responses.calls) == 1


@responses.activate
def test_http_retries_on_429(http):
    responses.get("https://zenodo.org/api/records", status=429, headers={"Retry-After": "1"})
    responses.get("https://zenodo.org/api/records", json={"hits": {"hits": []}})
    assert ZenodoSource(http).search("x") == []
    assert len(responses.calls) == 2


@responses.activate
def test_http_gives_up_cleanly_after_retries(http):
    from scout.http import HttpError
    responses.get("https://api.semanticscholar.org/graph/v1/paper/search", status=429, body="Too Many Requests")
    with pytest.raises(HttpError) as ei:
        http.get_json("https://api.semanticscholar.org/graph/v1/paper/search")
    assert ei.value.status == 429 and len(responses.calls) == 3  # 1 + 2 retries for this host


@responses.activate
def test_circuit_breaker_disables_failing_source(tmp_path, http):
    responses.get("https://api.semanticscholar.org/graph/v1/paper/search", status=429)
    store = Store(tmp_path / "c.sqlite")
    d = Discoverer(http, store, DiscoverConfig(sources=["semanticscholar"], max_queries=5, mine_papers=False))
    d.run()
    assert len(responses.calls) == 2 * 3  # two failing queries, then the source is skipped
    assert store.query_log() == []        # failed queries are retried on the next run


@responses.activate
def test_robots_respected(http):
    responses.get("https://blocked.example/robots.txt", body="User-agent: *\nDisallow: /\n")
    responses.get("https://open.example/robots.txt", status=404)
    assert not http.robots_allowed("https://blocked.example/paper.pdf")
    assert http.robots_allowed("https://open.example/paper.pdf")


@responses.activate
def test_pipeline_end_to_end(tmp_path, http, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    responses.get("https://zenodo.org/api/records", json={"hits": {"hits": [ZEN_HIT]}})
    responses.get("https://api.datacite.org/dois", json={"data": [{
        "id": "10.5281/zenodo.777", "attributes": {"titles": [{"title": "Gujarati Handwritten Character Dataset"}],
                                                   "url": "https://zenodo.org/doi/10.5281/zenodo.777",
                                                   "types": {"resourceTypeGeneral": "Dataset"}}}]})
    responses.get("https://export.arxiv.org/api/query", body="""<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2401.00001v1</id>
<title>Gujarati handwritten text recognition</title><summary>We release the GujHTR dataset at
https://zenodo.org/records/777 for handwritten Gujarati.</summary><published>2024-01-01</published>
<author><name>B. Writer</name></author></entry></feed>""")
    responses.get("https://zenodo.org/api/records/777", json=ZEN_HIT)
    responses.get(re.compile(r"https://arxiv\.org/robots\.txt"), body="User-agent: *\nDisallow: /\n")
    store = Store(tmp_path / "c.sqlite")
    cfg = DiscoverConfig(sources=["zenodo", "datacite", "arxiv"], max_queries=1, max_papers=5)
    summary = Discoverer(http, store, cfg).run()
    assert summary["queries_run"] == 1
    items = store.all()
    datasets = [c for c in items if c.item_type == "dataset"]
    assert len(datasets) == 1  # zenodo + datacite + paper-link all merged
    ds = datasets[0]
    assert ds.score > 60 and any(v.startswith("link-from:arxiv") for v in ds.found_via)
    paper = next(c for c in items if c.item_type == "paper")
    assert any("robots:" in s for s in paper.extra.get("fulltext_skipped", []))
    assert any("gujhtr" in q for q, _, _ in store.pool())
    # queries are tracked; a second run within the requery window moves on to the next query
    first = {q for q, *_ in store.query_log()}
    assert first == {"gujarati handwritten"}
    Discoverer(http, store, cfg).run()
    log = store.query_log()
    assert {q for q, *_ in log} == {"gujarati handwritten", "gujarati handwriting recognition"}
    assert len(log) == 6  # 2 queries x 3 sources, no repeats


def _zip_bytes():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("imgs/a.png", b"png")
    return buf.getvalue()


def _store_with(tmp_path, **kw):
    s = Store(tmp_path / "c.sqlite")
    base = dict(source="zenodo", source_id="777", url="https://zenodo.org/records/777", title="Guj HW",
                item_type="dataset", license="cc-by-4.0", license_class="permissive", kind="offline_char",
                score=80, files=[FileEntry("data.zip", "https://zenodo.org/api/records/777/files/data.zip/content",
                                           len(_zip_bytes()))])
    base.update(kw)
    s.upsert(Candidate(**base))
    s.commit()
    return s


def test_plan_license_and_size_gates():
    c = Candidate(source="x", source_id="1", url="u", license_class="unknown",
                  files=[FileEntry("a.zip", "https://h/a.zip", 10)])
    assert not plan_for(c, HarvestConfig()).ok
    assert plan_for(c, HarvestConfig(allow_unknown_license=True)).ok
    c.license_class = "noncommercial"
    assert not plan_for(c, HarvestConfig()).ok
    assert plan_for(c, HarvestConfig(licenses={"permissive", "noncommercial"})).ok
    c.license_class = "permissive"
    c.files[0].size = 3 * 2**30
    assert "exceeds cap" in plan_for(c, HarvestConfig()).reason


@responses.activate
def test_harvest_dry_run_downloads_nothing(tmp_path, http):
    s = _store_with(tmp_path)
    msgs = []
    res = harvest(s, http, HarvestConfig(min_score=50, raw_dir=tmp_path / "raw", reserve_bytes=0), out=msgs.append)
    assert res[0]["status"] == "planned" and not (tmp_path / "raw").exists()
    assert len(responses.calls) == 0


@responses.activate
def test_harvest_execute_writes_manifest(tmp_path, http):
    s = _store_with(tmp_path)
    responses.get("https://zenodo.org/api/records/777/files/data.zip/content", body=_zip_bytes())
    res = harvest(s, http, HarvestConfig(ids=["zenodo-777"], raw_dir=tmp_path / "raw", dry_run=False,
                                         reserve_bytes=0), out=lambda m: None)
    assert res[0]["status"] == "downloaded"
    man = json.loads((tmp_path / "raw/zenodo-777/manifest.json").read_text())
    assert man["license"] == "cc-by-4.0" and len(man["files"][0]["sha256"]) == 64
    assert man["files"][0]["extracted_files"] == 1
    assert (tmp_path / "raw/zenodo-777/extracted/data/imgs/a.png").exists()


@responses.activate
def test_harvest_enforces_cap_while_streaming(tmp_path, http):
    s = _store_with(tmp_path, files=[FileEntry("data.zip", "https://zenodo.org/f", None)])
    responses.get("https://zenodo.org/f", body=b"x" * 5000)
    harvest(s, http, HarvestConfig(ids=["zenodo-777"], raw_dir=tmp_path / "raw", dry_run=False, max_bytes=1000,
                                   reserve_bytes=0), out=lambda m: None)
    assert not any(p.is_file() and p.name != "manifest.json" for p in (tmp_path / "raw").rglob("*"))


def test_harvest_refuses_when_disk_low(tmp_path, http):
    s = _store_with(tmp_path)
    res = harvest(s, http, HarvestConfig(ids=["zenodo-777"], raw_dir=tmp_path / "raw",
                                         reserve_bytes=10**18), out=lambda m: None)
    assert res[0]["status"] == "skipped" and "disk" in res[0]["reason"]
