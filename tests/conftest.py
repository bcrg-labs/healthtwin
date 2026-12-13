import importlib.util
import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from healthtwin.config import SimParams

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference" / "redteam_sim.py"
REFERENCE_RESULTS = ROOT / "results" / "reference" / "results_quick.json"


LOOPBACK = ("127.0.0.1", "::1", "localhost")


@pytest.fixture(autouse=True)
def no_internet(monkeypatch):
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def check(address):
        if isinstance(address, tuple) and address[0] not in LOOPBACK:
            raise AssertionError(f"a test tried to open a connection to {address[0]}")

    def connect(self, address):
        check(address)
        return real_connect(self, address)

    def connect_ex(self, address):
        check(address)
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)


def pytest_collection_modifyitems(items):
    for item in items:
        if "browser" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.browser)


@pytest.fixture(scope="session")
def screens():
    spec = importlib.util.spec_from_file_location("demo_screens", ROOT / "scripts" / "demo_screens.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def browser(screens):
    if screens.find_chrome() is None:
        pytest.skip("no Chrome or Chromium on this machine: the browser tests did not run")
    try:
        chrome = screens.Browser()
    except screens.BrowserError:
        pytest.skip("headless Chrome did not start: the browser tests did not run")
    yield chrome
    chrome.close()


@pytest.fixture(scope="session")
def ref():
    saved = sys.argv
    sys.argv = [str(REFERENCE), "--quick"]
    try:
        spec = importlib.util.spec_from_file_location("healthtwin_reference_sim", REFERENCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.argv = saved
    assert module.QUICK and module.N == 60 and module.T == 730
    return module


@pytest.fixture(scope="session")
def quick_params(ref) -> SimParams:
    p = SimParams(n_persons=60, audit_days=730, horizons=(365, 730)).as_reference()
    assert (p.prf_mapping, p.clip_bpm, p.matched_init) == ("ref56", None, "zero")
    assert (p.seed, p.n_persons, p.warmup_days, p.audit_days, p.n_days) == (
        ref.SEED, ref.N, ref.A0, ref.T, ref.n)
    return p


@pytest.fixture(scope="session")
def ref_world(ref):
    rng = np.random.default_rng(ref.SEED)
    d = ref.generate(rng, ref.N, ref.n)
    U = d["U"]
    mU = U[:, :ref.A0].mean(1, keepdims=True)
    medU = np.median(U[:, :ref.A0], axis=1, keepdims=True)
    dz = ref.Dither(rng, U)
    C = ref.Cache(d, mU, medU)
    return SimpleNamespace(d=d, U=U, mU=mU, medU=medU, dz=dz, C=C)


@pytest.fixture(scope="session")
def ref_results() -> dict:
    with open(REFERENCE_RESULTS) as f:
        return json.load(f)


def write_participant(folder, pid, days, rng, rhr_gaps=(), with_rhr=True, level=58.0):
    fit = folder / pid / "fitbit"
    fit.mkdir(parents=True)
    dates = pd.date_range("2019-11-01", periods=days, freq="D")
    rhr = level + np.cumsum(rng.normal(0, 0.6, days)) * 0.3 + rng.normal(0, 0.8, days)
    if with_rhr:
        rows = [{"dateTime": f"{d:%Y-%m-%d} 00:00:00",
                 "value": {"date": f"{d:%m/%d/%y}", "value": 0.0 if i in rhr_gaps else float(v), "error": 6.8}}
                for i, (d, v) in enumerate(zip(dates, rhr))]
        (fit / "resting_heart_rate.json").write_text(json.dumps(rows))
    steps, sleep = [], []
    for i, d in enumerate(dates):
        total = int(rng.integers(4000, 16000))
        for minute, share in ((8 * 60, 0.25), (13 * 60, 0.5), (18 * 60 + 30, 0.25)):
            t = d + pd.Timedelta(minutes=minute)
            steps.append({"dateTime": f"{t:%Y-%m-%d %H:%M:%S}", "value": str(int(total * share))})
        log = {"logId": 1000 + i, "dateOfSleep": f"{d:%Y-%m-%d}", "minutesAsleep": int(rng.integers(330, 480)),
               "mainSleep": True, "timeInBed": 500}
        sleep.append(log)
        if i % 10 == 0:
            sleep.append(dict(log))
        if i % 7 == 0:
            sleep.append({"logId": 5000 + i, "dateOfSleep": f"{d:%Y-%m-%d}", "minutesAsleep": 40,
                          "mainSleep": False, "timeInBed": 45})
    (fit / "steps.json").write_text(json.dumps(steps))
    (fit / "sleep.json").write_text(json.dumps(sleep))
    return dates, steps, sleep


@pytest.fixture(scope="session")
def fake(tmp_path_factory):
    folder = tmp_path_factory.mktemp("real") / "pmdata"
    rng = np.random.default_rng(0)
    write_participant(folder, "p01", 130, rng)
    write_participant(folder, "p02", 130, rng, rhr_gaps=(40, 41, 100, 101, 102, 120))
    write_participant(folder, "p03", 60, rng)
    write_participant(folder, "p04", 130, rng, with_rhr=False)
    return folder


@pytest.fixture(scope="session")
def audit_world():
    from healthtwin.simulate import build_world
    params = SimParams(seed=17, n_persons=60, audit_days=730, horizons=(365, 730))
    world = build_world(params)
    return world, world.design("twolayer", 0.5)
