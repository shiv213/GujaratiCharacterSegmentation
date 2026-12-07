"""The committed CPU run must match the percentages in BASELINE_RESULTS.md."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def test_committed_runs_match_the_writeup():
    digits = _load("goel_digits.json")
    akshar = _load("meet1265_akshar.json")
    text = (ROOT / "BASELINE_RESULTS.md").read_text(encoding="utf-8")

    assert digits["test_size"] == 2400
    assert digits["train_size"] == 5600
    assert digits["num_classes"] == 10
    assert digits["device"] == "cpu"
    assert f"{digits['test_accuracy'] * 100:.2f}%" in text
    assert sum(row["correct"] for row in digits["per_class"]) == 2383
    assert {row["support"] for row in digits["per_class"]} == {240}

    assert akshar["test_size"] == 782
    assert akshar["train_size"] == 2548
    assert akshar["num_classes"] == 432
    assert akshar["augment"] is True
    assert akshar["invert"] is True
    assert akshar["classes_with_zero_test_support"] == 0
    assert sum(row["support"] for row in akshar["per_class"]) == 782
    assert sum(row["correct"] for row in akshar["per_class"]) == 53
    assert f"{akshar['test_accuracy'] * 100:.2f}%" in text
    assert f"{akshar['macro_accuracy'] * 100:.2f}%" in text

    with (ROOT / "results" / "meet1265_per_class.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 432
    assert {row["index"] for row in rows} == {str(index) for index in range(432)}

    synthetic = _load("synthetic_pretrain.json")
    assert synthetic["test_size"] == 782
    assert synthetic["train_size"] == 2548
    assert synthetic["zero_shot_correct"] == 21
    assert synthetic["finetune_correct"] == 61
    assert synthetic["synthetic_images"] == 6048
    assert synthetic["seed"] == 0
    assert f"{synthetic['zero_shot_test_accuracy'] * 100:.2f}%" in text
    assert f"{synthetic['finetune_test_accuracy'] * 100:.2f}%" in text
