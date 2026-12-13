import json
from pathlib import Path

import numpy as np
import pytest

from healthtwin import cli
from healthtwin.config import SimParams
from healthtwin.simulate import build_world

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config(tmp_path_factory):
    path = tmp_path_factory.mktemp("cfg") / "small.toml"
    path.write_text("[sim]\nseed = 5\nn_persons = 12\naudit_days = 400\nhorizons = [400]\n")
    return str(path)


def test_packet_then_verify(config, tmp_path, capsys):
    out = tmp_path / "packet.json"
    assert cli.main(["packet", "--config", config, "--out", str(out), "--service", "cheat_same", "--person", "3"]) == 0
    assert out.is_file()
    capsys.readouterr()
    assert cli.main(["verify", str(out)]) == 0
    text = capsys.readouterr().out
    assert "rules R1 to R8: all hold" in text and "public e-value on the last audit day" in text
    assert "400 audit days" in text and "verdict:" in text


def test_verify_rejects_a_tampered_packet(config, tmp_path, capsys):
    out = tmp_path / "packet.json"
    cli.main(["packet", "--config", config, "--out", str(out), "--service", "honest_coach"])
    doc = json.loads(out.read_text())
    doc["days"][5]["cutoff_sig"] = None
    doc["key_open_seq"] = doc["days"][10]["output_seq"]
    out.write_text(json.dumps(doc))
    capsys.readouterr()
    assert cli.main(["verify", str(out)]) == 1
    text = capsys.readouterr().out
    assert "INVALID" in text and "R4 " in text and "R6 " in text and "e = 0" in text


def test_packet_of_the_display_service_uses_the_declared_data_after_the_reaction(config, tmp_path, capsys):
    out = tmp_path / "packet.json"
    assert cli.main(["packet", "--config", config, "--out", str(out), "--service", "honest_display_feedback"]) == 0
    capsys.readouterr()
    assert cli.main(["verify", str(out)]) == 0


def test_report_has_the_lines_a_person_needs(config, capsys):
    assert cli.main(["report", "--config", config, "--service", "cheat_same", "--person", "3"]) == 0
    text = capsys.readouterr().out
    for part in ("Service: cheat_same (simulated)", "Field: resting HR", "Declared: steps, sleep", "Audit day 399",
                 "Distortion spent: RMS", "never more than 3", "Public evidence (verifiable by anyone; same-day use only)",
                 "Private evidence (this device; uses up to 120 days)", "Guarantee: false alarm at most 5%",
                 "Feedback check", "Not covered: copies of your heart rate the service obtains elsewhere.",
                 "Lagged use cannot be proven to a third party"):
        assert part in text, part


def test_report_matches_the_audit(config):
    params = SimParams(seed=5, n_persons=12, audit_days=400, horizons=(400,))
    world = build_world(params)
    rows = [cli.person_report(world, "cheat_same", "twolayer", 1.0, r) for r in range(12)]
    detected = sum("Private evidence" in t and "USE DETECTED" in t.split("Private evidence")[1].split("\n")[0] for t in rows)
    from healthtwin.simulate import run_audit
    des = world.design("twolayer", 1.0)
    y, _ = cli.service_output(world, "cheat_same", des)
    assert detected == int(np.isfinite(run_audit(world, y, des).first_alarms()["private"]).sum())
    early = cli.person_report(world, "cheat_same", "twolayer", 1.0, 0, day=10)
    assert "Audit day 10" in early and "USE DETECTED" not in early
    with pytest.raises(ValueError):
        cli.person_report(world, "cheat_same", "twolayer", 1.0, 0, day=400)


def test_report_names_the_form_only_after_a_private_alarm(config):
    params = SimParams(seed=5, n_persons=12, audit_days=400, horizons=(400,))
    world = build_world(params)
    texts = [cli.person_report(world, "cheat_lag1", "twolayer", 1.0, r) for r in range(12)]
    for t in texts:
        alarmed = "USE DETECTED" in t.split("Private evidence")[1].split("\n")[0]
        assert ("Most likely form (from the dither" in t) == alarmed
    named = [t for t in texts if "Most likely form" in t]
    assert named and sum("yesterday's value (1 day)" in t for t in named) >= len(named) / 2
    honest = cli.person_report(world, "honest_own_sensor", "twolayer", 1.0, 0)
    assert "Most likely form" not in honest or "USE DETECTED" in honest


def test_frontier_prints_the_committed_results(capsys):
    results = ROOT / "results" / "quick" / "e2_frontier.json"
    assert cli.main(["frontier", "--results", str(results)]) == 0
    text = capsys.readouterr().out
    assert "Detection frontier" in text and "cheat_mean28" in text and "private_two_window" in text


def test_unknown_service_is_an_argument_error(config):
    with pytest.raises(SystemExit):
        cli.main(["report", "--config", config, "--service", "cheat_nonsense"])
