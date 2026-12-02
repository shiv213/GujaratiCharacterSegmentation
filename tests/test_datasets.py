"""Dataset catalog, split, and archive checks. No network and no real images."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pytest

from gujarati_hcr.catalog import (
    MEET1265_ARCHIVES,
    MEET1265_CLASSES,
    MEET1265_IMAGES,
    MEET1265_VIEWER_ROWS,
    akshar_labels,
)
from gujarati_hcr.fetch import safe_extract, sha256_file
from gujarati_hcr.split import stratified_split
from gujarati_hcr.verify import DatasetVerificationError, verify_goel_tree, verify_meet_classes

ROOT = Path(__file__).resolve().parents[1]


def test_akshar_label_table_matches_published_ends():
    labels = akshar_labels()
    assert len(labels) == MEET1265_CLASSES == 432
    assert len(set(labels)) == 432
    assert labels[0] == "અ"
    assert labels[11] == "અં"
    assert labels[12] == "ક"
    assert labels[13] == "કા"
    assert labels[23] == "કઃ"
    assert labels[420] == "જ્ઞ"
    assert labels[431] == "જ્ઞઃ"
    assert MEET1265_IMAGES == 3330
    assert MEET1265_VIEWER_ROWS == 8230
    for spec in MEET1265_ARCHIVES.values():
        assert len(spec["sha256"]) == 64
        int(spec["sha256"], 16)


def test_singleton_class_stays_in_train():
    groups = {0: ["only"], 1: ["b", "c", "d", "e"]}
    train, test = stratified_split(groups, val_ratio=0.5, seed=1)
    assert ("only", 0) in train
    assert all(label != 0 for _, label in test)
    assert {label for _, label in train} == {0, 1}
    assert len(test) >= 1
    assert len(train) + len(test) == 5


def test_split_is_stable():
    groups = {index: [f"{index}-{item}" for item in range(8)] for index in range(3)}
    assert stratified_split(groups, seed=0) == stratified_split(groups, seed=0)


def test_verify_rejects_a_short_tree(tmp_path: Path):
    with pytest.raises(DatasetVerificationError):
        verify_meet_classes(tmp_path)
    with pytest.raises(DatasetVerificationError):
        verify_goel_tree(tmp_path)


def test_sha256_and_safe_extract(tmp_path: Path):
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"abc")
    assert sha256_file(payload) == hashlib.sha256(b"abc").hexdigest()

    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as archive:
        archive.writestr("preprocessed_images/box_0/a.png", b"png")
    safe_extract(good, tmp_path / "out")
    assert (tmp_path / "out" / "preprocessed_images" / "box_0" / "a.png").is_file()

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("../escape.txt", b"nope")
    with pytest.raises(ValueError, match="unsafe"):
        safe_extract(bad, tmp_path / "unzip")


def test_restricted_sets_are_documented_and_not_fetched():
    docs = (ROOT / "DATASETS.md").read_text(encoding="utf-8")
    assert "https://ilocr.iiit.ac.in/dataset/16/" in docs
    assert "ieee-dataport.org" in docs
    assert "Apache-2.0" in docs or "Apache 2.0" in docs
    code = "\n".join(
        path.read_text(encoding="utf-8")
        for path in list((ROOT / "src" / "gujarati_hcr").rglob("*.py"))
        + list((ROOT / "scripts").rglob("*.py"))
    )
    assert "ilocr.iiit.ac.in" not in code
    assert "ieee-dataport.org" not in code
    assert not (ROOT / "scripts" / "fetch_iiit.py").exists()
    assert not (ROOT / "scripts" / "fetch_phdindic.py").exists()
