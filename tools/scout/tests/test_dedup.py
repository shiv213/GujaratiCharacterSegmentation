from scout.models import Candidate
from scout.store import Store, dedup_keys
from scout.textutil import normalize_doi, normalize_url


def test_normalize_url_variants():
    assert normalize_url("http://www.GitHub.com/Foo/Bar.git/") == "https://github.com/foo/bar"
    assert normalize_url("https://github.com/foo/bar/tree/main/data") == "https://github.com/foo/bar"
    assert normalize_url("https://zenodo.org/records/123?utm_source=x") == "zenodo:123"
    assert normalize_url("https://zenodo.org/record/123#files") == "zenodo:123"
    assert normalize_url("https://doi.org/10.5281/ZENODO.123") == "doi:10.5281/zenodo.123"
    assert normalize_url("https://arxiv.org/pdf/2101.00001v2") == normalize_url("https://arxiv.org/abs/2101.00001")
    assert normalize_url("https://example.org/a/?utm_campaign=z&b=1") == "https://example.org/a?b=1"


def test_normalize_doi():
    assert normalize_doi("https://doi.org/10.17632/ABC.1") == "10.17632/abc.1"
    assert normalize_doi("doi:10.1/x.") == "10.1/x"


def _c(source, sid, url, **kw):
    return Candidate(source=source, source_id=sid, url=url, **kw)


def test_store_merges_by_doi_and_url(tmp_path):
    s = Store(tmp_path / "c.sqlite")
    a, new_a = s.upsert(_c("zenodo", "123", "https://zenodo.org/records/123", title="Guj HW",
                           doi="10.5281/zenodo.123", item_type="dataset"))
    b, new_b = s.upsert(_c("datacite", "10.5281/zenodo.123", "https://zenodo.org/doi/10.5281/zenodo.123",
                           doi="10.5281/ZENODO.123", item_type="dataset", license="cc-by-4.0"))
    assert new_a and not new_b
    assert len(s.all()) == 1
    merged = s.all()[0]
    assert merged.license == "cc-by-4.0" and "datacite:10.5281/zenodo.123" in merged.aliases
    # a paper link pointing to the same record merges too
    _, new_c = s.upsert(_c("link", "x", "https://zenodo.org/record/123/", item_type="link"))
    assert not new_c and len(s.all()) == 1
    assert s.all()[0].item_type == "dataset"  # richer record stays primary


def test_github_forks_collapse_into_parent(tmp_path):
    s = Store(tmp_path / "c.sqlite")
    s.upsert(_c("github", "orig/gujhw", "https://github.com/orig/gujhw", item_type="repo"))
    fork = _c("github", "someone/gujhw", "https://github.com/someone/gujhw", item_type="repo",
              extra={"fork": True, "fork_parent": "orig/gujhw"})
    _, is_new = s.upsert(fork)
    assert not is_new and len(s.all()) == 1


def test_bridging_item_collapses_two_records(tmp_path):
    s = Store(tmp_path / "c.sqlite")
    s.upsert(_c("arxiv", "2101.00001", "https://arxiv.org/abs/2101.00001", item_type="paper",
                title="A long paper title about Gujarati handwriting"))
    s.upsert(_c("openalex", "W1", "https://doi.org/10.1/abc", doi="10.1/abc", item_type="paper", title="Other"))
    assert len(s.all()) == 2
    s.upsert(_c("semanticscholar", "s2", "https://s2/x", doi="10.1/abc", item_type="paper",
                title="S2", extra={"arxiv_id": "2101.00001"}))
    assert len(s.all()) == 1


def test_paper_title_key():
    c = _c("openalex", "W2", "https://x", item_type="paper", title="Gujarati Handwritten Numeral Recognition!")
    assert any(k.startswith("title:gujarati") for k in dedup_keys(c))


def test_is_data_link_rejects_boilerplate():
    from scout.textutil import is_data_link
    assert is_data_link("https://zenodo.org/records/123")
    assert is_data_link("https://github.com/foo/gujarati-hw/tree/main")
    assert is_data_link("https://doi.org/10.17632/abc123.1")
    assert not is_data_link("https://about.zenodo.org/policies")
    assert not is_data_link("https://help.zenodo.org/")
    assert not is_data_link("https://github.com/about/careers")
    assert not is_data_link("https://doi.org/10.1109/icdar.2019.1")  # paper DOI, not a data repository


def test_hf_mirrors_collapse(tmp_path):
    s = Store(tmp_path / "c.sqlite")
    desc = "Word-level handwritten Gujarati images from IIIT-INDIC-HW-WORDS. " * 6
    for owner in ("a", "b", "c"):
        s.upsert(_c("huggingface", f"datasets/{owner}/guj", f"https://huggingface.co/datasets/{owner}/guj",
                    item_type="dataset", title="Gujarati Handwritten Dataset", description=desc))
    assert len(s.all()) == 1 and len(s.all()[0].aliases) == 2
