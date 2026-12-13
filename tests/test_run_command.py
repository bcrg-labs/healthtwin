import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CELL = "honest_coach|twolayer|public"


@pytest.fixture(scope="module")
def run():
    spec = importlib.util.spec_from_file_location("healthtwin_run_command", ROOT / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def story_data():
    from healthtwin import pagedata
    return json.dumps({"real": False, "data": pagedata.build(False, 2, synthea_size=(8, 300))})


@pytest.fixture
def site(tmp_path, story_data):
    folder = tmp_path / "site"
    shutil.copytree(ROOT / "results" / "quick", folder / "run" / "quick")
    shutil.copytree(ROOT / "results" / "proto", folder / "run" / "proto")
    (folder / "run" / "page_data.json").write_text(story_data)
    return folder


def spoil(path: Path, stat: str) -> None:
    doc = json.loads(path.read_text())
    doc["package_profile"]["validity"][CELL][stat] = 0.9
    path.write_text(json.dumps(doc))


def test_default_arguments_are_a_quick_synthetic_run(run):
    args = run.parse_args([])
    assert (args.full, args.real, args.page_only, args.no_open, args.strict) == (False,) * 5
    assert args.profile == "quick" and run.site_dir(args) == ROOT / "site"


def test_each_flag(run):
    assert run.parse_args(["--full"]).profile == "reproduce"
    assert run.parse_args(["--page-only", "--no-open"]).page_only
    assert run.parse_args(["--no-open"]).no_open
    assert run.parse_args(["--full", "--strict"]).strict
    real = run.parse_args(["--real"])
    assert real.real and run.site_dir(real) == ROOT / "site-real"
    assert run.site_dir(run.parse_args(["--full"])) == ROOT / "site"


def test_unknown_arguments_are_refused(run, capsys):
    for argv in (["--fast"], ["extra"], ["--full=yes"]):
        with pytest.raises(SystemExit) as err:
            run.parse_args(argv)
        assert err.value.code == 2
    assert "usage: run.py" in capsys.readouterr().err


def test_help_names_every_flag_and_hides_the_internal_ones(run, capsys):
    with pytest.raises(SystemExit):
        run.parse_args(["--help"])
    text = capsys.readouterr().out
    for flag in ("--full", "--real", "--page-only", "--no-open", "--strict"):
        assert flag in text
    assert "--_resumed" not in text and "--_site" not in text


def test_the_experiments_are_those_of_the_makefile_in_the_same_order(run):
    makefile = (ROOT / "Makefile").read_text()
    names = [name for name, _ in run.EXPERIMENTS]
    for profile in ("quick", "reproduce"):
        pattern = rf"experiments/(\w+)\.py --config configs/{profile}\.toml --out results/{profile}\n"
        assert re.findall(pattern, makefile) == names, profile
        assert run.PROFILES[profile]["config"] == f"configs/{profile}.toml"
    assert re.search(r"^run:\n\t\$\(PY\) run\.py\n", makefile, flags=re.M)


def test_the_interpreter_of_an_environment_on_windows_and_elsewhere(run):
    venv = Path("some") / ".venv"
    assert run.venv_python(venv, windows=False) == venv / "bin" / "python"
    assert run.venv_python(venv, windows=True) == venv / "Scripts" / "python.exe"


def test_the_manifest_names_the_environment_as_a_reader_types_it(run):
    assert run.environment(run.ROOT / ".venv", windows=False) == {"folder": ".venv", "healthtwin": ".venv/bin/healthtwin"}
    assert run.environment(run.ROOT / ".venv.nosync", windows=False)["healthtwin"] == ".venv.nosync/bin/healthtwin"
    assert run.environment(run.ROOT / ".venv", windows=True) == {"folder": ".venv", "healthtwin": ".venv\\Scripts\\healthtwin"}
    here = run.environment()
    assert here["healthtwin"].startswith(here["folder"]) and here["healthtwin"].endswith("healthtwin")


def test_an_existing_environment_is_used_as_the_makefile_does(run, tmp_path):
    assert run.venv_dir(tmp_path, home=tmp_path / "nobody") == tmp_path / ".venv"
    (tmp_path / ".venv").mkdir()
    assert run.venv_dir(tmp_path) == tmp_path / ".venv"
    (tmp_path / ".venv.nosync").mkdir()
    assert run.venv_dir(tmp_path) == tmp_path / ".venv.nosync"


def test_a_new_environment_in_an_icloud_folder_gets_the_nosync_name(run, tmp_path, monkeypatch):
    home = tmp_path / "home"
    repo = home / "Desktop" / "work" / "healthtwin"
    repo.mkdir(parents=True)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert not run.in_icloud_folder(repo, home)
    (home / "Library" / "Mobile Documents" / "com~apple~CloudDocs" / "Desktop").mkdir(parents=True)
    assert run.in_icloud_folder(repo, home)
    assert run.venv_dir(repo, home) == repo / ".venv.nosync"
    elsewhere = home / "code" / "healthtwin"
    elsewhere.mkdir(parents=True)
    assert not run.in_icloud_folder(elsewhere, home) and run.venv_dir(elsewhere, home) == elsewhere / ".venv"
    drive = home / "Library" / "Mobile Documents" / "com~apple~CloudDocs" / "healthtwin"
    drive.mkdir()
    assert run.in_icloud_folder(drive, home)
    monkeypatch.setattr(sys, "platform", "linux")
    assert not run.in_icloud_folder(repo, home)


def test_an_old_python_is_told_what_is_needed_and_nothing_is_written(run, tmp_path, monkeypatch, capsys):
    assert run.python_is_new_enough((3, 11)) and run.python_is_new_enough((3, 13, 1))
    assert not run.python_is_new_enough((3, 10, 12)) and not run.python_is_new_enough((2, 7))
    monkeypatch.setattr(run, "python_is_new_enough", lambda version=None: False)
    assert run.main(["--no-open", "--_site", str(tmp_path / "site")]) == 1
    assert "needs Python 3.11 or newer" in capsys.readouterr().out
    assert not (tmp_path / "site").exists()


def test_the_file_parses_on_old_pythons_and_imports_the_standard_library_only():
    tree = ast.parse((ROOT / "run.py").read_text())
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            top.add(node.module.split(".")[0])
    assert top <= set(sys.stdlib_module_names) and "tomllib" not in top
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.JoinedStr, ast.AnnAssign, ast.Match, ast.NamedExpr)), node.lineno
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.returns is None and not any(a.annotation for a in node.args.args), node.name


def test_a_ready_environment_is_used_without_installing(run, tmp_path, monkeypatch):
    python = run.venv_python(tmp_path / ".venv")
    python.parent.mkdir(parents=True)
    python.write_text("")
    monkeypatch.setattr(run, "venv_dir", lambda: tmp_path / ".venv")
    monkeypatch.setattr(run, "environment_is_ready", lambda p: True)
    log = run.Log(tmp_path / "log.txt", echo=False)
    monkeypatch.setattr(log, "run", lambda *a, **k: pytest.fail("nothing has to be run"))
    assert run.set_up(run.parse_args([]), log) == python
    assert "nothing to install" in log.path.read_text()


def test_a_failed_install_stops_the_run_and_shows_the_last_lines(run, tmp_path, monkeypatch, capsys):
    python = run.venv_python(tmp_path / ".venv")
    monkeypatch.setattr(run, "venv_dir", lambda: tmp_path / ".venv")
    monkeypatch.setattr(run, "environment_is_ready", lambda p: False)
    log = run.Log(tmp_path / "log.txt")
    calls = []

    def fake(cmd, **kw):
        calls.append([str(c) for c in cmd])
        if "venv" in calls[-1]:
            python.parent.mkdir(parents=True)
            python.write_text("")
            return 0, []
        return 1, ["ERROR: no network"]

    monkeypatch.setattr(log, "run", fake)
    assert run.set_up(run.parse_args([]), log) is None
    assert calls[0][1:3] == ["-m", "venv"] and calls[1][-4:] == ["-c", "constraints.txt", "-e", ".[proto]"]
    out = capsys.readouterr().out
    assert "FAILED: the packages could not be installed" in out and "ERROR: no network" in out
    assert "Their versions are fixed in constraints.txt" in out and "for Python 3.11 to 3.14 (this is Python 3." in out


def test_constraints_pin_every_package_that_healthtwin_asks_for(run):
    import tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    asked = project["dependencies"] + [d for extra in project["optional-dependencies"].values() for d in extra]
    pins = run.pinned()
    number = lambda v: tuple(int(x) for x in re.findall(r"\d+", v))
    for requirement in asked:
        name = run.package_name(re.match(r"[A-Za-z0-9._-]+", requirement).group(0))
        assert name in pins, f"{name} is not pinned in constraints.txt"
        for op, bound in re.findall(r"(>=|<)\s*([0-9.]+)", requirement):
            assert (number(pins[name]) >= number(bound)) if op == ">=" else (number(pins[name]) < number(bound)), requirement
    lines = [l.strip() for l in (ROOT / "constraints.txt").read_text(encoding="utf-8").splitlines()]
    body = [l for l in lines if l and not l.startswith("#")]
    assert len(body) == len(pins) and all(re.fullmatch(r"[A-Za-z0-9._-]+==[0-9][A-Za-z0-9.]*", l) for l in body)
    assert run.package_name("pydantic_core") == run.package_name("Pydantic.Core") == "pydantic-core"


def test_run_py_and_ci_install_with_the_same_constraints_file(run):
    assert run.CONSTRAINTS == "constraints.txt" and (ROOT / run.CONSTRAINTS).is_file()
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    installs = [l.strip() for l in ci.splitlines() if "pip install" in l]
    assert installs == ['run: python -m pip install -c constraints.txt -e ".[dev]"']
    source = (ROOT / "run.py").read_text(encoding="utf-8")
    assert '"pip", "install", "--disable-pip-version-check", "-c", CONSTRAINTS' in source
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert run.PINNED_FOR == "Python 3.11 to 3.14" and "constraints.txt" in readme
    tested = ("Tested with Python 3.11 and 3.13 on macOS and with Python 3.11 on Linux in CI; the pinned packages have "
              "wheels for 3.11 to 3.14.")
    assert readme.count(tested) == 2 and "Python 3.11 to 3.14" not in readme
    assert 'python-version: "3.11"' in ci and run.MIN_PYTHON == (3, 11)


def test_the_manifest_says_whether_the_packages_are_the_pinned_ones(run, site):
    m = manifest_of(run, site)
    assert m["packages"] == run.packages() and m["packages"]["constraints"] == "constraints.txt"
    pins = run.pinned()
    same = run.packages({"numpy": pins["numpy"], "scipy": pins["scipy"], "something-else": "1.0"})
    assert same == {"constraints": "constraints.txt", "as_pinned": True, "differ": {}}
    other = run.packages({"numpy": "1.26.0", "scipy": pins["scipy"]})
    assert other["as_pinned"] is False and other["differ"] == {"numpy": {"installed": "1.26.0", "pinned": pins["numpy"]}}


def test_the_environment_of_the_tests_holds_the_pinned_versions(run):
    state = run.packages()
    assert state["as_pinned"], ("install the pinned versions: pip install -c constraints.txt -e \".[dev]\"; "
                                f"differing: {state['differ']}")


def test_the_summary_of_a_run_lists_every_claim_with_its_verdict(run, site, capsysbinary):
    spec = importlib.util.spec_from_file_location("run_summary", ROOT / "scripts" / "run_summary.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    m = manifest_of(run, site)
    m["tamper_check"] = {"refused_as_specified": 5, "of": 5, "unaltered_valid": True}
    lines = script.summary(m)
    table = [l for l in lines if l.startswith("| ") and not l.startswith("| #") and not l.startswith("| ---")]
    assert len(table) == len(m["claims"]) == 9
    for k, (row, claim) in enumerate(zip(table, m["claims"]), start=1):
        assert row.startswith(f"| {k} | {claim['title']} | {claim['kind']} | {claim['verdict']} | {claim['verdict_from']} |")
    text = "\n".join(lines)
    assert "Run complete; quick profile (60 persons, 2 years)" in text and "numpy " + m["versions"]["numpy"] in text
    assert "Tamper check: 5 of 5 altered copies refused as specified; the unaltered copy is valid." in text
    assert f"experiments against the committed quick results: {m['rerun_check']['summary']}." in text
    assert f"prototype files against the committed ones: {m['rerun_check']['prototype_files']['summary']}." in text
    assert "is not a failure" in text and "open `site/index.html`" in text
    run.write_manifest(site, m)
    assert script.main(["--site", str(site)]) == 0
    assert capsysbinary.readouterr().out.decode("utf-8") == text + "\n"
    assert script.main(["--site", str(site / "nowhere")]) == 0
    assert "wrote no manifest" in capsysbinary.readouterr().out.decode("utf-8")


def test_every_program_the_run_starts_reads_and_writes_utf8(run, tmp_path):
    assert run.child_env({"A": "b"}) == {"A": "b", "PYTHONUTF8": "1"}
    assert run.child_env()["PYTHONUTF8"] == "1" and run.child_env()["PATH"] == os.environ["PATH"]
    log = run.Log(tmp_path / "log.txt", echo=False)
    code, tail = log.run([sys.executable, "-c", "import sys; print(sys.flags.utf8_mode, '\u2212\u00b7')"])
    assert code == 0 and tail == ["1 \u2212\u00b7"]
    source = (ROOT / "run.py").read_text(encoding="utf-8")
    assert 'cwd=str(ROOT), env=child_env())' in source


def test_the_log_keeps_everything_and_the_terminal_the_short_lines(run, tmp_path, capsys):
    log = run.Log(tmp_path / "site" / "run_log.txt")
    log.say("a line for both")
    log.note("a line for the file")
    code, tail = log.run([sys.executable, "-c", "print('from the program'); import sys; sys.exit(3)"])
    assert code == 3 and tail == ["from the program"]
    assert capsys.readouterr().out == "a line for both\n"
    text = log.path.read_text()
    assert "a line for both\na line for the file\n" in text and "  from the program\n" in text
    again = run.Log(log.path, append=True, echo=False)
    again.say("second start")
    assert log.path.read_text().startswith("a line for both") and "second start" in log.path.read_text()
    assert run.Log(log.path, echo=False).path.read_text() == ""


def test_personal_paths_do_not_reach_the_log(run, tmp_path):
    home = Path.home()
    line = f"wrote {ROOT / 'site' / 'run' / 'x.json'} and {home / 'elsewhere' / 'y'} and {tmp_path / 'site' / 'z'}"
    assert run.scrub(line, site=tmp_path / "site") == "wrote <repo>/site/run/x.json and ~/elsewhere/y and <site>/z"
    log = run.Log(tmp_path / "site" / "run_log.txt", echo=False)
    log.say(line)
    log.run([sys.executable, "-c", f"print({str(ROOT)!r})"])
    text = log.path.read_text()
    assert str(ROOT) not in text and str(home) not in text and "<repo>" in text


def test_a_quick_run_reports_committed_verdicts_and_never_target_not_met(run, site):
    spoil(site / "run" / "quick" / "e1_validity.json", "by_730d")
    args = run.parse_args(["--no-open", "--_site", str(site)])
    head, lines, data, _ = run.claim_lines(args, site / "run")
    assert len(lines) == len(data) == 9 and "committed full run" in head[0]
    assert lines[0].startswith("  1. An honest service is not accused: Target met. ")
    assert "This run: 1 of 48 numbers outside their targets." in lines[0]
    assert "Identical. This run: identical." in lines[6]
    assert data[0]["verdict"] == "Target met" and data[0]["verdict_from"] == "committed results"
    this_run = json.dumps([d["this_run"] for d in data])
    assert all(d["this_run"]["verdict"] is None for d in data)
    for word in ("Target not met", "Differs"):
        assert word not in "\n".join(lines) and word not in this_run
    spoiled = [i for c in data[0]["this_run"]["checks"] for i in c["items"] if i["passed"] is False]
    assert [(i["entry"], i["stat"], i["value"]) for i in spoiled] == [(CELL, "by_730d", 0.9)]


def test_a_full_run_gives_its_own_verdicts(run, site):
    shutil.copytree(ROOT / "results" / "reproduce", site / "run" / "reproduce")
    args = run.parse_args(["--full", "--no-open", "--_site", str(site)])
    head, lines, data, _ = run.claim_lines(args, site / "run")
    assert "this run's own" in head[0]
    assert lines[0].startswith("  1. An honest service is not accused: Target met. Committed: Target met.")
    assert all(d["verdict_from"] == "this run" for d in data)
    spoil(site / "run" / "reproduce" / "e1_validity.json", "by_1825d")
    _, lines, data, _ = run.claim_lines(args, site / "run")
    assert lines[0].startswith("  1. An honest service is not accused: Target not met. Committed: Target met.")
    assert data[0]["verdict"] == "Target not met" and data[0]["committed"]["verdict"] == "Target met"
    assert lines[3].startswith("  4. ") and "Target met. Committed: Target met." in lines[3]


def test_a_claim_without_results_has_no_verdict(run, site):
    (site / "run" / "quick" / "e5_crowd.json").unlink()
    args = run.parse_args(["--no-open", "--_site", str(site)])
    _, lines, data, _ = run.claim_lines(args, site / "run")
    assert lines[1].endswith("Target met. This run: not measured in the quick profile.")
    assert lines[6].endswith("Identical. This run: not available (no results file e5_crowd.json).")
    (site / "run" / "proto" / "equality.json").unlink()
    _, lines, data, _ = run.claim_lines(args, site / "run")
    assert lines[7].endswith("Identical. This run: not available (no results file proto/equality.json).")
    assert data[7]["verdict"] == "Identical" and data[7]["this_run"]["verdict"] is None
    shutil.copytree(ROOT / "results" / "reproduce", site / "run" / "reproduce")
    full = run.parse_args(["--full", "--no-open", "--_site", str(site)])
    _, lines, data, _ = run.claim_lines(full, site / "run")
    assert "no verdict (no results file proto/equality.json)" in lines[7] and data[7]["verdict"] is None
    assert lines[8].startswith("  9. An altered evidence packet is refused: Target met. Committed: Target met.")


def finished_run(run, site, argv):
    run.write_manifest(site, manifest_of(run, site, [a for a in argv if a == "--full"]))
    args = run.parse_args(["--page-only", "--no-open", "--_site", str(site), *argv])
    log = run.Log(site / "run_log.txt", echo=False)
    return run.run_inside(args, log, time.time(), 0.0), log.path.read_text()


def test_target_not_met_is_a_result_and_the_exit_code_stays_0_without_strict(run, site):
    shutil.copytree(ROOT / "results" / "reproduce", site / "run" / "reproduce")
    spoil(site / "run" / "reproduce" / "e1_validity.json", "by_1825d")
    code, text = finished_run(run, site, ["--full"])
    assert code == 0 and "1. An honest service is not accused: Target not met." in text


def test_strict_ends_with_2_when_a_target_is_not_met(run, site):
    shutil.copytree(ROOT / "results" / "reproduce", site / "run" / "reproduce")
    code, text = finished_run(run, site, ["--full", "--strict"])
    assert code == 0 and "--strict:" not in text
    spoil(site / "run" / "reproduce" / "e1_validity.json", "by_1825d")
    code, text = finished_run(run, site, ["--full", "--strict"])
    assert code == 2 and '--strict: 1 claim with the verdict "Target not met"; exit code 2.' in text


def test_strict_counts_a_difference_in_an_equality_check(run, site):
    shutil.copytree(ROOT / "results" / "reproduce", site / "run" / "reproduce")
    path = site / "run" / "reproduce" / "e3_framing.json"
    doc = json.loads(path.read_text())
    doc["reference_comparison"]["all_match"] = False
    path.write_text(json.dumps(doc))
    code, text = finished_run(run, site, ["--full", "--strict"])
    assert code == 2 and '--strict: 1 claim with the verdict "Differs"; exit code 2.' in text


def test_strict_does_not_fail_a_quick_run_on_its_noisy_numbers_or_on_a_missing_result(run, site):
    spoil(site / "run" / "quick" / "e1_validity.json", "by_730d")
    (site / "run" / "proto" / "equality.json").unlink()
    code, text = finished_run(run, site, ["--strict"])
    assert code == 0 and "1 of 48 numbers outside their targets" in text
    assert "This run: not available (no results file proto/equality.json)" in text


def manifest_of(run, site, argv=()):
    args = run.parse_args(["--no-open", "--_site", str(site), *argv])
    log = run.Log(site / "run_log.txt", echo=False)
    check = run.rerun_check(args, log, site / "run")
    _, _, data, cf = run.claim_lines(args, site / "run")
    steps = [{"step": "environment", "seconds": 0.4}, {"step": "experiments", "seconds": 33.9}]
    proto = dict(packet_valid=True, public_e_value=0.3869, public_alarm=False, verify_exit_code=0, audit_days=60,
                 seed=20261115, verify_equals_the_auditor=True)
    return run.build_manifest(args, site, 1795300000.0, 1795300091.5, steps, data, cf, check, proto, "complete")


def test_the_manifest_holds_what_a_reader_needs_to_repeat_the_run(run, site):
    m = manifest_of(run, site)
    assert m["status"] == "complete" and m["command"] == "run.py --no-open"
    assert set(m["git"]) == {"commit", "dirty"}
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    if head.returncode == 0:
        assert m["git"]["commit"] == head.stdout.strip() and isinstance(m["git"]["dirty"], bool)
    import numpy
    import scipy
    v = m["versions"]
    assert (v["numpy"], v["scipy"]) == (numpy.__version__, scipy.__version__)
    assert v["python"] == ".".join(str(x) for x in sys.version_info[:3]) and v["platform"]
    assert m["profile"] == "quick" and m["data"] == "synthetic only"
    assert m["environment"] == run.environment()
    assert m["seeds"]["sim.seed"] == 20261115 and m["seeds"]["e2.service_seed"] == 4
    assert m["seeds"]["negative_control.service_seed"] == 4 and m["seeds"]["prototype.seed"] == 20261115
    assert (m["started_utc"], m["ended_utc"], m["seconds"]) == ("2026-11-21T22:26:40Z", "2026-11-21T22:28:11Z", 91.5)
    assert [s["step"] for s in m["steps"]] == ["environment", "experiments"]
    assert all(isinstance(s["seconds"], float) for s in m["steps"])
    assert m["rerun_check"]["summary"] == "identical (7 files)"
    assert m["rerun_check"]["prototype_files"]["summary"] == "identical (5 files)"
    assert [c["id"] for c in m["claims"]][:2] == ["validity", "same_day_public"]


def test_the_manifest_lists_the_sha256_of_every_results_file(run, site):
    import hashlib
    m = manifest_of(run, site)
    mine, committed = m["results_files_sha256"]["this_run"], m["results_files_sha256"]["committed"]
    on_disk = {p.relative_to(site).as_posix() for p in (site / "run").rglob("*.json")}
    assert set(mine) == on_disk and "run/proto/packet.json" in mine and "run/quick/negative_control.json" in mine
    assert "run/page_data.json" in mine
    for key, digest in mine.items():
        assert digest == hashlib.sha256((site / key).read_bytes()).hexdigest()
    for name in ("e1_validity.json", "e2_frontier.json", "e3_framing.json", "e5_crowd.json", "negative_control.json"):
        assert f"results/reproduce/{name}" in committed and f"results/quick/{name}" in committed
    for key, digest in committed.items():
        assert digest == hashlib.sha256((ROOT / key).read_bytes()).hexdigest()


def test_the_manifest_holds_no_personal_path(run, site):
    path = run.write_manifest(site, manifest_of(run, site))
    text = path.read_text()
    assert path == site / "run_manifest.json" and json.loads(text)["manifest_version"] == 1
    for private in (str(ROOT), str(site), str(Path.home())):
        assert private not in text


def test_a_real_run_says_that_its_output_must_not_be_passed_on(run, site):
    m = manifest_of(run, site, ["--real"])
    assert "do not redistribute" in m["data"] and "PMData download" in m["network"]
    assert m["command"] == "run.py --real --no-open"


def test_page_only_needs_an_earlier_run_and_then_changes_no_result(run, site, capsys):
    args = run.parse_args(["--page-only", "--no-open", "--_site", str(site)])
    log = run.Log(site / "run_log.txt", echo=True)
    assert run.run_inside(args, log, time.time(), 0.0) == 1
    assert "needs the results of an earlier run" in capsys.readouterr().out
    manifest = run.write_manifest(site, manifest_of(run, site))
    before = {p: p.read_bytes() for p in site.rglob("*.json")}
    t0 = time.time()
    assert run.run_inside(args, run.Log(site / "run_log.txt", append=True), time.time(), 0.0) == 0
    assert time.time() - t0 < 10
    out = capsys.readouterr().out
    assert "Steps 2 to 5 are skipped" in out and "  8. The prototype computes" in out
    assert {p: p.read_bytes() for p in site.rglob("*.json")} == before and manifest in before
    page = (site / "index.html").read_text()
    assert "[6/6] Page:" in out and "The page:" in out and page.lstrip().startswith("<!doctype html>")
    assert "What just ran" in page and "Quick: 60 synthetic people, 2 years" in page


def test_the_comparison_with_the_experiment_code_covers_60_days_and_with_full_730_more(run, tmp_path, monkeypatch):
    def outcome(argv, all_equal=True, fail=None):
        args = run.parse_args(["--no-open", "--_site", str(tmp_path / "site"), *argv])
        log = run.Log(tmp_path / "log.txt", echo=False)
        calls = []

        def fake(cmd, **kw):
            cmd = [str(c) for c in cmd]
            calls.append(cmd)
            if fail and fail in " ".join(cmd):
                return 1, ["boom"]
            if "experiments/proto_equality.py" in cmd:
                folders = [cmd[k + 1] for k, c in enumerate(cmd) if c == "--run"]
                out = Path(cmd[cmd.index("--out") + 1])
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps({"all_equal": all_equal, "numbers_compared": 447 * len(folders),
                                           "numbers_differing": 0 if all_equal else 2,
                                           "runs": [{"audit_days": 730 if f.endswith("proto_730") else 60} for f in folders]}))
            return 0, []
        monkeypatch.setattr(log, "run", fake)
        return run.prototype_equality(args, log, "python", tmp_path / "site" / "run"), calls, log.path.read_text()

    proto = str(tmp_path / "site" / "run" / "proto")
    result, calls, text = outcome([])
    assert len(calls) == 1 and calls[0][:2] == ["python", "experiments/proto_equality.py"]
    assert calls[0][2:] == ["--run", proto, "--out", proto + "/equality.json"]
    assert result == {"all_equal": True, "numbers_compared": 447, "numbers_differing": 0, "audit_days": [60]}
    assert "(60 audit days): 447 numbers compared, all equal" in text and "730" not in text

    result, calls, text = outcome(["--full"])
    assert calls[0] == ["python", "-m", "healthtwin.cli", "proto", "--out", proto + "_730", "--constants", "experiment",
                        "--days", "730"]
    assert calls[1][2:] == ["--run", proto, "--run", proto + "_730", "--out", proto + "/equality.json"]
    assert result["audit_days"] == [60, 730] and "(60 and 730 audit days): 894 numbers compared, all equal" in text

    result, _, text = outcome([], all_equal=False)
    assert result["all_equal"] is False and "2 DIFFER" in text
    for fail, message in (("--days 730", "FAILED: the prototype over 730 audit days"),
                          ("proto_equality.py", "FAILED: the comparison of the prototype with the code of the experiments")):
        result, _, text = outcome(["--full"], fail=fail)
        assert result is None and message in text


def test_real_without_a_folder_explains_and_does_nothing(run, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "real_data_setting", lambda: None)
    assert run.main(["--real", "--no-open", "--_site", str(tmp_path / "site-real")]) == 1
    out = capsys.readouterr().out
    assert "HEALTHTWIN_REAL_DIR" in out and "Nothing was downloaded and nothing was run." in out
    assert not (tmp_path / "site-real").exists()


def test_the_download_is_never_started_without_a_yes(run, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "real_data_setting", lambda: tmp_path / "real")
    assert not run.real_data_present(tmp_path / "real")
    args = run.parse_args(["--real"])
    log = run.Log(tmp_path / "log.txt", echo=False)
    monkeypatch.setattr(log, "run", lambda *a, **k: pytest.fail("nothing may be downloaded or run"))
    assert run.get_real_data(args, log, sys.executable, tmp_path / "run") is False
    assert "CC BY 4.0" in log.path.read_text() and "no terminal to ask on" in log.path.read_text()
    monkeypatch.setattr(sys, "stdin", type("Tty", (), {"isatty": staticmethod(lambda: True)})())
    for answer in ("n", "", "maybe"):
        assert run.get_real_data(args, log, sys.executable, tmp_path / "run", ask=lambda q: answer) is False
    assert not (tmp_path / "real").exists() and not (tmp_path / "run").exists()


@pytest.mark.slow
def test_the_whole_command_runs_and_writes_manifest_and_log(tmp_path):
    site = tmp_path / "site"
    cmd = [sys.executable, str(ROOT / "run.py"), "--no-open", "--_site", str(site)]
    done = subprocess.run(cmd + ["--_resumed", f"{time.time()!r},0.0"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    for k in range(2, 7):
        assert f"[{k}/6] " in done.stdout
    assert done.stdout.count("\n  ") >= 8 and "  8. The prototype computes" in done.stdout
    page = (site / "index.html").read_text()
    assert "The page:" in done.stdout and "Re-run check:" in page and "numbers identical to the committed quick results" in page
    m = json.loads((site / "run_manifest.json").read_text())
    assert m["status"] == "complete" and m["prototype"]["packet_valid"]
    assert [s["step"] for s in m["steps"]] == ["environment", "experiments", "prototype", "tamper check",
                                              "re-run check", "page"]
    assert m["rerun_check"]["files_compared"] == 7
    step = [s for s in m["steps"] if s["step"] == "tamper check"][0]
    assert step["seconds"] > 0 and "status" not in step
    assert m["tamper_check"] == {"refused_as_specified": 5, "of": 5, "unaltered_valid": True, "altered_audit_day": 30,
                                 "packet_holds_nothing_of_the_twins_record": True}
    assert "[4/6] Tamper check: five altered copies" in done.stdout
    assert "5 of 5 altered copies refused as specified; the unaltered copy is valid" in done.stdout
    assert sorted(p.name for p in (site / "run" / "proto").iterdir()) == [
        "contents.json", "equality.json", "on_device_record.json", "packet.json", "tamper.json", "timings.json",
        "verify.json"]
    assert m["prototype"]["equality"] == {"all_equal": True, "numbers_compared": 447, "numbers_differing": 0,
                                          "audit_days": [60]}
    assert "computed with the code of the experiments (60 audit days): 447 numbers compared, all equal" in done.stdout
    assert not (site / "run" / "proto_730").exists()
    assert "none is the true heart rate, the heart rate that was sent or the nudge" in done.stdout
    verdicts = json.loads((site / "run" / "proto" / "tamper.json").read_text())
    assert verdicts["unaltered"]["equals_healthtwin_verify"] is True
    assert {"run/proto/tamper.json", "run/proto/verify.json"} <= set(m["results_files_sha256"]["this_run"])
    log = (site / "run_log.txt").read_text()
    assert "E1 validity: 60 persons" in log and str(ROOT) not in log
    again = subprocess.run(cmd + ["--page-only", "--_resumed", f"{time.time()!r},0.0"], cwd=ROOT,
                           capture_output=True, text=True)
    assert again.returncode == 0 and "Steps 2 to 5 are skipped" in again.stdout
