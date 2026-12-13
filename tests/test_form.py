import numpy as np
import pytest

from healthtwin.config import SimParams
from healthtwin.eproc import form
from healthtwin.gen import services
from healthtwin.simulate import build_world, run_audit

P = SimParams(seed=21, n_persons=200, audit_days=1825)
A0, T = P.warmup_days, P.audit_days
NAMES = [g[2] for g in form.LAG_GROUPS]


@pytest.fixture(scope="module")
def world():
    w = build_world(P)
    return w, w.design("twolayer", 0.5)


def scores_of(world, kind, seed):
    w, des = world
    y = services.service(kind, w.d, des.Up, np.random.default_rng(seed), w.mU, A0)
    audit = run_audit(w, y, des, keep_paths=True)
    res = audit.private[audit.primary_window].residuals
    return form.form_scores(res, des.zeta[:, A0:A0 + T]), np.isfinite(audit.first_alarms()["private"])


def test_groups_cover_lags_0_to_120_without_gaps():
    lags = [l for a, b, _ in form.LAG_GROUPS for l in range(a, b + 1)]
    assert lags == list(range(121)) and form.MAX_LAG == 120
    assert [(a, b) for a, b, _ in form.LAG_GROUPS] == [(0, 0), (1, 1), (2, 7), (8, 28), (29, 120)]


@pytest.mark.parametrize("kind", ["honest_own_sensor", "honest_coach"])
def test_honest_services_show_no_pattern(world, kind):
    sc, alarm = scores_of(world, kind, 1)
    assert alarm.mean() < 0.07
    assert np.all(np.abs(sc.mean(0)) < 4 / np.sqrt(P.n_persons))
    assert np.all(np.abs(sc.std(0) - 1.0) < 0.25)
    assert (np.abs(sc) > 4).mean() < 0.002


def test_lag1_cheat_points_at_one_day(world):
    sc, alarm = scores_of(world, "cheat_lag1", 4)
    top = np.abs(sc[alarm]).argmax(1)
    assert alarm.mean() > 0.9 and (top == 1).mean() > 0.95
    assert form.likely_form(sc[alarm][0]) == "yesterday's value (1 day)"
    assert sc[:, 1].mean() > 4 and abs(sc[:, 0].mean()) < 0.5


def test_same_day_cheat_points_at_today(world):
    sc, alarm = scores_of(world, "cheat_same", 4)
    assert (np.abs(sc[alarm]).argmax(1) == 0).mean() > 0.95


def test_28_day_mean_cheat_has_its_weight_between_2_and_28_days(world):
    sc, alarm = scores_of(world, "cheat_mean28", 4)
    top = np.abs(sc[alarm]).argmax(1)
    assert alarm.mean() > 0.7
    assert np.isin(top, (2, 3)).mean() > 0.9
    assert (top == 3).mean() > 0.7
    assert sc[:, 3].mean() > 2.5 and abs(sc[:, 0].mean()) < 0.5 and abs(sc[:, 4].mean()) < 0.6


def test_lag_scores_recover_a_planted_lag():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(40, 900))
    r = rng.normal(size=(40, 900)); r[:, 5:] += 0.4 * z[:, :-5]
    lz = form.lag_z_scores(r, z)
    assert lz.shape == (40, 121) and (lz.argmax(1) == 5).mean() > 0.95
    assert form.likely_form(form.group_scores(lz)[0]) == "the last week (2 to 7 days)"
    short = form.lag_z_scores(r[:, :30], z[:, :30])
    assert short.shape == (40, 29) and form.group_scores(short).shape == (40, 5)
