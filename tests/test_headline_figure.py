import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
QUICK = ROOT / "results" / "quick"


@pytest.fixture(scope="module")
def headline():
    spec = importlib.util.spec_from_file_location("make_headline_figure", ROOT / "scripts" / "make_headline_figure.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def data(headline):
    return headline.load(QUICK)


def test_points_are_the_medians_of_e2(data, headline):
    e2 = json.loads((QUICK / "e2_frontier.json").read_text())["package_profile"]
    budgets = e2["setup"]["budgets_bpm2"]
    assert set(data["rms"]) == {f"D={b}|{d}" for b in budgets for d in headline.DESIGNS}
    n_points = 0
    for (kind, design, tier), pts in data["curves"].items():
        want = []
        for b in budgets:
            cell = e2["power"][f"D={b}|{kind}|{design}|{tier}"]
            if cell["median_day"] is not None:
                want.append((math.sqrt(e2["distortion"][f"D={b}|{design}"]["realised_mse"]), cell["median_day"]))
        assert pts == want
        n_points += len(pts)
    assert len(data["curves"]) == 3 * 3 * 2 and n_points > 6
    for design in headline.DESIGNS:
        sizes = [data["rms"][f"D={b}|{design}"] for b in budgets]
        assert sizes == sorted(sizes) and 0.3 < sizes[0] < sizes[-1] < 1.3


def test_group_point_and_framing_bars_come_from_e5_and_e3(data, headline):
    e5 = json.loads((QUICK / "e5_crowd.json").read_text())["package_profile"]
    e3 = json.loads((QUICK / "e3_framing.json").read_text())["package_profile"]
    assert data["group"][1] == e5["crowd"]["cheat_same|group20"]["median_day"]
    assert data["group"][0] == data["rms"][f"D={e5['setup']['budget_bpm2']}|{e5['setup']['design']}"]
    last = f"by_{e3['setup']['horizons'][-1]}d"
    by_name = {name: (naive, sealed) for name, _, naive, sealed in data["framing"]}
    assert list(by_name) == ["A1", "A3", "A4"]
    assert by_name["A1"] == (e3["attacks"]["A1_naive_timing|public"][last], 0.0)
    assert by_name["A3"] == (e3["attacks"]["A3_no_cutoff|public"][last], e3["attacks"]["A3_with_cutoff|public"][last])
    assert by_name["A4"] == (e3["attacks"]["A4_pair_all_days|public"][last], 0.0)
    assert all(naive > sealed for naive, sealed in by_name.values())


def test_figure_is_drawn_and_saved(data, headline, tmp_path):
    fig = headline.make(data)
    assert len(fig.axes) == 4
    assert [ax.get_title(loc="left") for ax in fig.axes] == [t for _, t in headline.PANELS] + ["Framing an honest service"]
    assert all(ax.get_yscale() == "log" for ax in fig.axes[:3])
    paths = headline.save(fig, tmp_path, "headline")
    assert [p.name for p in paths] == ["headline.png", "headline.svg"] and all(p.stat().st_size > 5000 for p in paths)
    svg = paths[1].read_text()
    assert "CC BY 4.0" in svg and "\u2014" not in svg
    again = headline.save(headline.make(data), tmp_path / "again", "headline")
    assert again[1].read_text() == svg


def test_results_without_dither_sizes_are_refused(headline, tmp_path):
    for name in ("e2_frontier.json", "e3_framing.json", "e5_crowd.json"):
        doc = json.loads((QUICK / name).read_text())
        doc["package_profile"].pop("distortion", None)
        (tmp_path / name).write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="no realised dither sizes"):
        headline.load(tmp_path)
