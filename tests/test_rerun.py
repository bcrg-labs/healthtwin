import json
import shutil
from pathlib import Path

from healthtwin import rerun

ROOT = Path(__file__).resolve().parents[1]


def test_cells_are_the_leaves_with_their_paths():
    doc = {"a": {"b": 1, "c": [0.5, {"d": None}]}, "e": "text", "f": True}
    assert dict(rerun.cells(doc)) == {"a.b": 1, "a.c[0]": 0.5, "a.c[1].d": None, "e": "text", "f": True}


def test_equal_documents_have_no_difference():
    doc = {"x": {"by_730d": 0.0167, "median_day": None, "n": 60}, "ok": True}
    assert rerun.compare(doc, json.loads(json.dumps(doc))) == {
        "cells": 4, "differ": 0, "largest_difference": None, "examples": []}


def test_differences_are_counted_and_the_largest_is_reported():
    a = {"x": {"rate": 0.0500, "median_day": 120, "n": 60}, "y": [1, 2], "ok": True, "only_here": 1}
    b = {"x": {"rate": 0.0333, "median_day": None, "n": 60}, "y": [1, 5], "ok": False}
    out = rerun.compare(a, b)
    assert out["cells"] == 7 and out["differ"] == 5
    assert out["largest_difference"] == 3
    assert out["examples"] == ["ok", "only_here", "x.median_day", "x.rate", "y[1]"]


def test_folders_identical_to_the_committed_results(tmp_path):
    run = tmp_path / "run"
    shutil.copytree(ROOT / "results" / "quick", run)
    names = sorted(p.name for p in run.glob("*.json"))
    check = rerun.compare_folders(run, ROOT / "results" / "quick", names)
    assert check["files_compared"] == len(names) >= 6 and check["cells_differ"] == 0
    assert all(f["status"] == "identical" and f["differ"] == 0 for f in check["files"].values())
    assert check["cells_compared"] == sum(f["cells"] for f in check["files"].values()) > 1000
    assert rerun.summary(check) == f"identical ({len(names)} files)"


def test_folders_with_a_changed_number_a_reformatted_file_and_missing_files(tmp_path):
    run, committed = tmp_path / "run", tmp_path / "committed"
    run.mkdir(); committed.mkdir()
    doc = {"cells": {"a": {"by_730d": 0.25, "n": 60}, "b": {"by_730d": 0.5, "n": 60}}}
    for name in ("changed.json", "reformatted.json", "only_committed.json"):
        (committed / name).write_text(json.dumps(doc, indent=1))
    changed = json.loads(json.dumps(doc)); changed["cells"]["b"]["by_730d"] = 0.5167
    (run / "changed.json").write_text(json.dumps(changed, indent=1))
    (run / "reformatted.json").write_text(json.dumps(doc))
    (run / "only_run.json").write_text(json.dumps(doc))
    check = rerun.compare_folders(run, committed, ["changed.json", "reformatted.json", "only_committed.json",
                                                   "only_run.json"])
    status = {name: row["status"] for name, row in check["files"].items()}
    assert status == {"changed.json": "differs", "reformatted.json": "same numbers",
                      "only_committed.json": "not written by this run", "only_run.json": "no committed file"}
    assert check["files_compared"] == 2 and check["cells_differ"] == 1 and check["cells_compared"] == 8
    assert abs(check["largest_difference"] - 0.0167) < 1e-12
    assert rerun.summary(check) == ("1 cell differs, largest difference 0.0167; "
                                    "not compared: only_committed.json, only_run.json")


def test_summary_without_anything_to_compare_and_without_a_number(tmp_path):
    assert rerun.summary(rerun.compare_folders(tmp_path, tmp_path, ["x.json"])) == "nothing to compare"
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    (tmp_path / "a" / "f.json").write_text('{"ok": true, "m": null}')
    (tmp_path / "b" / "f.json").write_text('{"ok": false, "m": 3}')
    check = rerun.compare_folders(tmp_path / "a", tmp_path / "b", ["f.json"])
    assert rerun.summary(check) == "2 cells differ, no number among them"
