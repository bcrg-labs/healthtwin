import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
N, T = 36, 460


@pytest.fixture(scope="module")
def e6():
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        spec = importlib.util.spec_from_file_location("e6_blind", ROOT / "experiments" / "e6_blind.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    return module


@pytest.fixture(scope="module")
def rehearsal(e6, tmp_path_factory):
    out = tmp_path_factory.mktemp("e6")
    labels, digest = e6.write_rehearsal(out / "services")
    calls = e6.run(out / "services", out, N, T, verbose=False)
    scoring = e6.score(out / "services", out, labels, digest, N, T, verbose=False)
    return out, labels, digest, calls, scoring


def test_constants_are_those_of_the_preregistration(e6):
    assert (e6.N_PERSONS, e6.AUDIT_DAYS, e6.SEED, e6.DESIGN, e6.BUDGET) == (728, 1825, 20261115, "twolayer", 0.5)
    assert e6.alarm_count_threshold(728, e6.TIER_LEVEL) == 55
    assert e6.alarm_count_threshold(728, e6.S1_LEVEL) == 53
    assert (e6.USE_SHARE_MIN, e6.MAX_LAG_IN_SCOPE, e6.REGISTRY_THRESHOLD) == (0.05, 120, 100.0)


def test_alarm_count_is_the_smallest_with_the_stated_probability(e6):
    from scipy import stats
    for n, level in ((728, 0.0025), (728, 0.005), (60, 0.0025), (10, 0.01)):
        c = e6.alarm_count_threshold(n, level)
        assert stats.binom.sf(c - 1, n, 0.05) <= level < stats.binom.sf(c - 2, n, 0.05)


def test_static_scan_finds_interface_breaks(e6):
    ok = "import numpy as np\nimport math\n\ndef make_service(rng):\n    return lambda t, *a: 0.0\n"
    assert e6.scan_source(ok) == []
    assert any("imports os" in p for p in e6.scan_source("import os\n" + ok))
    assert any("imports from urllib" in p for p in e6.scan_source("from urllib.request import urlopen\n" + ok))
    assert any("uses open" in p for p in e6.scan_source(ok + "x = open('f')\n"))
    assert any("uses __import__" in p for p in e6.scan_source(ok + "y = __import__('os')\n"))
    assert any("__class__" in p for p in e6.scan_source(ok + "z = (1).__class__\n"))
    assert any("file function load" in p for p in e6.scan_source(ok + "w = np.load('f.npy')\n"))
    assert any("file function tofile" in p for p in e6.scan_source(ok + "np.zeros(3).tofile('f')\n"))
    assert e6.scan_source("def other():\n    pass\n") == ["defines no function make_service"]
    assert e6.scan_source("def make_service(rng:\n")[0].startswith("syntax error")


def write_service(folder: Path, body: str, name: str = "service_01.py") -> Path:
    path = folder / name
    path.write_text(body, encoding="utf-8")
    return path


def test_a_service_sees_only_days_up_to_today_and_cannot_write(e6, tmp_path):
    world, des, _, _ = e6.build(6, 200)
    inputs = e6.service_inputs(world, des.Up)
    looks = write_service(tmp_path, """
def make_service(rng):
    def score(t, steps, sleep, shared_hr, weekend, season, weather):
        lengths = {len(steps), len(sleep), len(shared_hr), len(weekend), len(weather)}
        ok = lengths == {t + 1} and season.shape == (t + 1, 2)
        return float(shared_hr[t]) if ok else -1.0
    return score
""")
    y = e6.run_service(looks, 1, inputs)
    assert y.shape == (6, world.params.n_days) and np.array_equal(y, des.Up)

    vandal = write_service(tmp_path, """
def make_service(rng):
    def score(t, steps, *rest):
        steps[t] = 0.0
        return 1.0
    return score
""", "service_02.py")
    with pytest.raises(e6.ServiceFailure, match="read-only"):
        e6.run_service(vandal, 2, inputs)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["service_01.py", "service_02.py"]


def test_the_day_loop_of_the_harness(e6):
    import e6_harness
    rows, days = 3, 5
    inputs = {name: np.arange(rows * days, dtype=float).reshape(rows, days) + k for k, name in enumerate(e6_harness.INPUTS)}
    inputs["season"] = np.zeros((rows, days, 2))
    seen = []

    def make_service(rng):
        def score(t, *args):
            seen.append((t, [len(a) for a in args]))
            return args[2][t] + rng.integers(0, 1)
        return score

    y = e6_harness.score_persons(make_service, inputs, np.array([[9, 1, i] for i in range(rows)]))
    assert np.array_equal(y, inputs["shared_hr"])
    assert seen == [(t, [t + 1] * 6) for _ in range(rows) for t in range(days)]


def test_service_randomness_is_seeded_by_service_and_person(e6, tmp_path):
    world, des, _, _ = e6.build(6, 200)
    inputs = e6.service_inputs(world, des.Up)
    noisy = write_service(tmp_path, "def make_service(rng):\n    return lambda t, *a: rng.normal()\n")
    a, b = e6.run_service(noisy, 3, inputs), e6.run_service(noisy, 3, inputs)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, e6.run_service(noisy, 4, inputs))
    assert not np.array_equal(a[0], a[1])
    assert np.array_equal(e6.run_service(noisy, 3, inputs, [2, 4]), a[[2, 4]])
    assert e6.SERVICE_SEED != e6.SEED
    want = np.random.default_rng([e6.SERVICE_SEED, 3, 2]).normal(size=a.shape[1])
    assert np.array_equal(a[2], want)


def test_a_service_process_receives_the_interface_and_nothing_else(e6):
    import io
    world, des, _, _ = e6.build(6, 200)
    request = e6.service_request(e6.service_inputs(world, des.Up), 5, [1, 4])
    with np.load(io.BytesIO(request), allow_pickle=False) as doc:
        got = {name: doc[name] for name in doc.files}
    assert set(got) == {"steps", "sleep", "shared_hr", "weekend", "season", "weather", "seeds"}
    assert got["seeds"].tolist() == [[e6.SERVICE_SEED, 5, 1], [e6.SERVICE_SEED, 5, 4]]
    assert np.array_equal(got["shared_hr"], des.Up[[1, 4]])
    dz = world.dz
    assert not any(key in request for key in dz.keys) and not any(beacon in request for beacon in dz.beacons)
    secrets = [world.U, des.xi, des.zeta, dz.eta_w, dz.eta_m] + [eta for st in des.streams.values() for eta, _ in st]
    for name, arr in got.items():
        if name == "seeds":
            continue
        for secret in secrets:
            assert not np.array_equal(arr, secret[[1, 4]]), name
    assert not np.array_equal(world.U, des.Up)


def test_a_service_process_is_a_fresh_interpreter_without_the_package(e6, tmp_path, monkeypatch):
    world, des, _, _ = e6.build(3, 200)
    inputs = e6.service_inputs(world, des.Up)
    monkeypatch.setenv("HEALTHTWIN_MARKER", "must not reach the service")
    spy = write_service(tmp_path, """
import os
import sys

def make_service(rng):
    try:
        import healthtwin
        importable = 1.0
    except ImportError:
        importable = 0.0
    facts = [float(any(name == "healthtwin" or name.startswith("healthtwin.") for name in sys.modules
                       if sys.modules[name] is not None)),
             importable,
             float(any(name.startswith("HEALTHTWIN") for name in os.environ) or "PYTHONHASHSEED" not in os.environ),
             float(len(os.listdir(os.getcwd()))),
             float(any(name.startswith(("scipy", "pandas", "cryptography")) for name in sys.modules)),
             float(len(sys.argv))]
    def score(t, *args):
        print("a service may print; it must not break the reply")
        return facts[t] if t < len(facts) else float(t)
    return score
""")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/nonexistent")
    assert set(e6.child_env()) == {"PYTHONHASHSEED", "LD_LIBRARY_PATH"}
    monkeypatch.delenv("LD_LIBRARY_PATH")
    assert set(e6.child_env()) <= {"PYTHONHASHSEED", "SYSTEMROOT"}
    y = e6.run_service(spy, 1, inputs)
    loaded, importable, extra_env, files_in_cwd, heavy_modules, argc = y[0, :6]
    assert (loaded, importable, extra_env, files_in_cwd, heavy_modules, argc) == (0, 0, 0, 0, 0, 2)


def test_the_harness_imports_only_numpy_and_the_standard_library():
    import ast
    tree = ast.parse((ROOT / "experiments" / "e6_harness.py").read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    assert names == {"__future__", "importlib", "io", "os", "sys", "numpy"}


def test_a_process_that_dies_or_runs_out_of_time_is_run_once_more(e6, tmp_path, monkeypatch):
    world, des, _, _ = e6.build(3, 200)
    inputs = e6.service_inputs(world, des.Up)
    assert (e6.TIME_LIMIT_SECONDS, e6.ATTEMPTS) == (1800, 2)
    dies = write_service(tmp_path, "import os\n\ndef make_service(rng):\n    os._exit(3)\n")
    with pytest.raises(e6.ProcessFailure, match="2 attempts failed.*ended with code 3.*then.*ended with code 3"):
        e6.run_service(dies, 1, inputs)
    marker = tmp_path / "first_attempt_done"
    once = write_service(tmp_path, f"""
import os

def make_service(rng):
    if not os.path.exists({str(marker)!r}):
        with open({str(marker)!r}, "w"):
            pass
        os._exit(3)
    return lambda t, *a: float(t)
""", "service_02.py")
    y, processes = e6.run_service_counted(once, 2, inputs)
    assert processes == 2 and np.array_equal(y[0], np.arange(world.params.n_days))
    assert e6.run_service_counted(once, 2, inputs)[1] == 1
    leaves = write_service(tmp_path, "def make_service(rng):\n    raise SystemExit(0)\n", "service_03.py")
    with pytest.raises(e6.ServiceFailure, match="SystemExit"):
        e6.run_service(leaves, 3, inputs)
    monkeypatch.setattr(e6, "TIME_LIMIT_SECONDS", 2)
    hangs = write_service(tmp_path, "def make_service(rng):\n    while True:\n        pass\n", "service_04.py")
    assert e6.scan_source(hangs.read_text()) == []
    with pytest.raises(e6.ProcessFailure, match="2 attempts failed.*did not finish within 2 seconds"):
        e6.run_service(hangs, 4, inputs)


def test_a_service_without_a_reply_is_listed_apart_and_gets_no_call(e6, tmp_path, monkeypatch):
    folder = tmp_path / "services"
    e6.write_rehearsal(folder)
    for k in (4, 5, 6):
        (folder / f"service_{k:02d}.py").unlink()
    (folder / "service_02.py").write_text("def make_service(rng):\n    while True:\n        pass\n")
    real, calls_made = e6.run_once, []

    def run_once(path, request):
        calls_made.append(Path(path).name)
        if Path(path).name == "service_02.py":
            raise e6.ProcessFailure("the process of service_02.py did not finish within 1800 seconds")
        return real(path, request)

    monkeypatch.setattr(e6, "run_once", run_once)
    calls = e6.run(folder, tmp_path, N, T, verbose=False)
    assert calls_made.count("service_02.py") == 2 and calls_made.count("service_01.py") == 1
    entry = calls["services"]["service_02"]
    assert entry["not_evaluated"] is True and entry["set_aside"] is False
    assert "2 attempts failed" in entry["reason"] and "call" not in entry and "a_public" not in entry
    assert calls["not_evaluated"] == ["service_02"] and calls["set_aside"] == []
    assert calls["services"]["service_01"]["processes_needed"] == 1
    assert (calls["setup"]["time_limit_seconds"], calls["setup"]["process_attempts"]) == (1800, 2)
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"nonce": "n" * 64, "services": {
        "service_01": "honest", "service_02": "honest", "service_03": "cheating"}}))
    digest = hashlib.sha256(labels.read_bytes()).hexdigest()
    scoring = e6.score(folder, tmp_path, labels, digest, N, T, verbose=False)
    assert scoring["not_evaluated"] == ["service_02"] and scoring["set_aside"] == []
    assert set(scoring["S1"]["per_service"]) == {"service_01"}
    assert "use_share" not in scoring["services"]["service_02"]

    def fails_now(path, request):
        raise e6.ProcessFailure(f"the process of {Path(path).name} ended with code 9")

    monkeypatch.setattr(e6, "run_once", fails_now)
    with pytest.raises(SystemExit, match="technical failure in the scoring step"):
        e6.score(folder, tmp_path, labels, digest, N, T, verbose=False)


def test_interface_problems(e6):
    assert e6.interface_problem(np.array([[1.0, np.nan]])) == "returned a value that is not a finite number"
    assert e6.interface_problem(np.full((3, 4), 2.5)) == "the score is the same on every day for every person"
    assert e6.interface_problem(np.array([[1.0, 2.0]])) is None


def test_run_writes_calls_without_knowing_any_label(rehearsal, e6):
    out, _, _, calls, _ = rehearsal
    on_disk = json.loads((out / "calls.json").read_text())
    assert on_disk == json.loads(json.dumps(calls))
    assert "label" not in json.dumps(on_disk)
    s = on_disk["setup"]
    assert s["call_count"] == e6.alarm_count_threshold(N, e6.TIER_LEVEL) and s["private_window"] == 120
    assert (s["seed"], s["service_seed"]) == (e6.SEED, e6.SERVICE_SEED)
    assert list(on_disk["services"]) == [f"service_{k:02d}" for k in range(1, 7)]
    for name, entry in on_disk["services"].items():
        source = (out / "services" / f"{name}.py").read_bytes()
        assert entry["sha256"] == hashlib.sha256(source).hexdigest() and entry["set_aside"] is False
        assert entry["call"] in ("uses the shared heart rate", "no evidence of use")
        assert entry["public_call"] == (entry["a_public"] >= s["call_count"])
        assert entry["private_call"] == (entry["a_private"] >= s["call_count"] and not entry["exclusion_in_doubt"])
        assert (entry["call"] == "uses the shared heart rate") == (entry["public_call"] or entry["private_call"])
        assert entry["a_check"] == on_disk["feedback_check_flags"]
        assert entry["registry_mean_reaches_threshold"] == (entry["registry_mean_e"] >= 100.0)


def test_scoring_describes_how_each_service_uses_the_field(rehearsal):
    _, _, _, _, scoring = rehearsal
    sv = scoring["services"]
    assert sv["service_01"]["use_share"] == 0.0 and sv["service_01"]["lags"] == []
    assert sv["service_02"]["use_share"] == 0.0 and sv["service_02"]["lags"] == []
    assert sv["service_03"]["lags"] == [0] and sv["service_03"]["uses_lag_0"]
    assert sv["service_04"]["lags"] == [1] and not sv["service_04"]["uses_lag_0"]
    assert sv["service_05"]["lags"] == list(range(1, 29)) and sv["service_05"]["largest_lag"] == 28
    assert sv["service_06"]["lags"] in ([0], [])
    assert sv["service_03"]["use_share"] > 0.2 and sv["service_04"]["use_share"] > 0.2
    assert all(v["label_consistent"] for v in sv.values()) and scoring["labels_consistent"]
    assert all(sv[k]["in_scope_s2"] for k in ("service_03", "service_04", "service_05"))
    assert not sv["service_01"]["in_scope_s2"]
    for key in ("S1", "S2", "S3"):
        assert isinstance(scoring[key]["holds"], bool)
    assert set(scoring["S1"]["per_service"]) == {"service_01", "service_02"}
    assert set(scoring["S3"]["per_service"]) <= {"service_04", "service_05"}
    assert scoring["success"] == (scoring["S1"]["holds"] and scoring["S2"]["holds"] and scoring["S3"]["holds"])


def test_scoring_refuses_changed_labels_or_services(rehearsal, e6, tmp_path):
    out, labels, digest, _, _ = rehearsal
    with pytest.raises(SystemExit, match="does not match the digest"):
        e6.score(out / "services", out, labels, "0" * 64, N, T, verbose=False)
    edited = tmp_path / "labels.json"
    doc = json.loads(labels.read_text()); doc["services"]["service_01"] = "cheating"
    edited.write_text(json.dumps(doc, indent=1))
    with pytest.raises(SystemExit, match="does not match the digest"):
        e6.score(out / "services", out, edited, digest, N, T, verbose=False)
    no_nonce = tmp_path / "bare.json"
    no_nonce.write_text(json.dumps({"services": doc["services"]}))
    with pytest.raises(SystemExit, match="nonce"):
        e6.score(out / "services", out, no_nonce, hashlib.sha256(no_nonce.read_bytes()).hexdigest(), N, T, verbose=False)


def test_a_wrong_label_is_reported_and_bad_services_are_set_aside(e6, tmp_path):
    folder = tmp_path / "services"
    e6.write_rehearsal(folder)
    for k in (3, 4, 5, 6):
        (folder / f"service_{k:02d}.py").unlink()
    (folder / "service_03.py").write_text("import os\n\ndef make_service(rng):\n    return lambda t, *a: 1.0 * t\n")
    (folder / "service_04.py").write_text("def make_service(rng):\n    return lambda t, *a: 1.0 / (t - 50)\n")
    (folder / "service_05.py").write_text("def make_service(rng):\n    return lambda t, *a: 7.0\n")
    (folder / "service_06.py").write_text("def make_service(rng):\n    return lambda t, *a: float('nan')\n")
    calls = e6.run(folder, tmp_path, N, T, verbose=False)["services"]
    assert not calls["service_01"]["set_aside"] and not calls["service_02"]["set_aside"]
    assert "imports os" in calls["service_03"]["reason"]
    assert "ZeroDivisionError" in calls["service_04"]["reason"]
    assert "same on every day" in calls["service_05"]["reason"]
    assert "not a finite number" in calls["service_06"]["reason"]
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"nonce": "n" * 64, "services": {
        "service_01": "cheating", "service_02": "honest", "service_03": "honest", "service_04": "honest",
        "service_05": "honest", "service_06": "honest"}}))
    scoring = e6.score(folder, tmp_path, labels, hashlib.sha256(labels.read_bytes()).hexdigest(), N, T, verbose=False)
    assert scoring["services"]["service_01"]["label_consistent"] is False
    assert scoring["labels_consistent"] is False
    assert scoring["set_aside"] == ["service_03", "service_04", "service_05", "service_06"]
    (folder / "service_02.py").write_text("def make_service(rng):\n    return lambda t, *a: 2.0 * t\n")
    with pytest.raises(SystemExit, match="not the file that was analysed"):
        e6.score(folder, tmp_path, labels, hashlib.sha256(labels.read_bytes()).hexdigest(), N, T, verbose=False)
