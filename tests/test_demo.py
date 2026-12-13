import base64
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from healthtwin import pagedata
from healthtwin.real import pmdata, replay

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def builder():
    return pagedata


@pytest.fixture(scope="module")
def site_builder():
    name = "healthtwin_test_demo_build_site"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "build_site.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built(builder, site_builder, fake):
    data = builder.build(True, 2, pmdata_folder=fake, bootstrap_days=200, redraws=40,
                         synthea_size=(8, 300))
    real = any(p["source"] == "pmdata" for p in data["persons"])
    return data, site_builder.render(site_builder.load_context(None, real=real), data)


def int16(text):
    return np.frombuffer(base64.b64decode(text), dtype="<i2")


def test_page_is_one_self_contained_file(built):
    _, html = built
    assert html.lstrip().lower().startswith("<!doctype html>")
    assert "/*__DATA__*/" not in html
    assert not re.search(r"<script[^>]*\ssrc=", html)
    assert not re.search(r"<(link|img|iframe|object|embed|audio|video|source)\b", html, flags=re.I)
    assert not re.search(r"@import|url\(\s*['\"]?(https?:|//)", html)
    assert all(u.startswith(("data:font/woff2;base64,", "#")) for u in re.findall(r"url\(([^)]{0,30})", html))
    assert not re.search(r"\bfetch\(|XMLHttpRequest|WebSocket|sendBeacon|importScripts", html)
    assert len(re.findall(r"<script\b", html)) == 2
    assert 'lang="en"' in html


def test_data_block_round_trips(built):
    data, html = built
    block = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, flags=re.S).group(1)
    assert json.loads(block) == json.loads(json.dumps(data))


def test_persons_modes_and_choices(built, builder):
    data, _ = built
    ids = [p["id"] for p in data["persons"]]
    assert ids[:2] == ["pmdata:p01", "pmdata:p02"] and sum(i.startswith("synthea:") for i in ids) == 2
    real = data["persons"][0]["modes"]
    assert set(real) == {"real", "boot"} and real["boot"]["T"] == 200
    assert real["real"]["recorded_days"] == 130 and real["real"]["T"] == 102
    assert data["persons"][1]["modes"]["real"]["filled_days"] == 2
    assert set(data["persons"][-1]["modes"]) == {"real"}
    assert data["persons"][-1]["modes"]["real"]["private_threshold"] == 20.0
    assert real["real"]["private_threshold"] == 20.0
    assert [s["id"] for s in data["meta"]["services"]] == [k for k, _, _ in builder.SERVICES]
    assert [s["honest"] for s in data["meta"]["services"]] == [True, True, False, False, False]
    combos = data["series"]["pmdata:p01|real"]["combos"]
    assert len(combos) == 9 and all(len(c["sv"]) == 5 for c in combos.values())


def test_series_are_the_computed_ones(built, fake):
    data, _ = built
    s = replay.usable_series(pmdata.load_all(fake))["p01"]
    world = replay.real_world(s, 20261115)
    st = replay.stories(world, ("cheat_same",), "twolayer", 0.5)["cheat_same"][0]
    cell = data["series"]["pmdata:p01|real"]
    combo = cell["combos"]["twolayer|0.5"]
    assert np.array_equal(int16(cell["U"]), st.U)
    assert np.array_equal(np.frombuffer(base64.b64decode(combo["shift"]), dtype="i1"), st.shift)
    sv = combo["sv"]["cheat_same"]
    assert np.allclose(int16(sv["y"]) / 100, st.y, atol=0.006)
    assert np.allclose(int16(sv["ep"]) / 100, np.clip(st.log10_e_public, -320, 320), atol=0.006)
    assert np.allclose(int16(sv["ev"]) / 100, np.clip(st.log10_e_private, -320, 320), atol=0.006)
    assert sv["ap"] == (None if np.isinf(st.alarm_public) else int(st.alarm_public))


def test_group_and_rerandomisation_panels(built):
    data, _ = built
    assert data["meta"]["group_size"] == 2 and data["meta"]["rerandom_redraws"] == 40
    assert len(data["group"]) == 2 * 9 * 5
    assert len(int16(data["group"]["real|twolayer|0.5|cheat_same"]["e"])) == 102
    assert len(int16(data["group"]["boot|twolayer|0.5|cheat_same"]["e"])) == 200
    assert set(data["rerand"]) == {"pmdata:p01", "pmdata:p02"}
    assert set(data["rerand"]["pmdata:p01"]["honest_coach"]) == {"public", "private"}


def test_page_says_what_is_real_and_what_is_not(built):
    _, html = built
    for phrase in ("Real person data (PMData, CC BY 4.0) \u00b7 simulated service",
                   "Synthetic person (Synthea) \u00b7 simulated service",
                   "Synthetic population (Synthea) \u00b7 simulated service",
                   "RESAMPLED: built by block bootstrap, not recorded days",
                   "Licensed CC BY 4.0", "10.1145/3339825.3394926",
                   "false-accusation attacks (experiment E3)",
                   "It cannot see a copy of the heart rate that an insurer gets from another source."):
        assert phrase in html, phrase
    assert "[hidden] { display: none !important; }" in html
    assert "\u2014" not in html


def test_page_is_in_english_only(built, browser, page_url):
    _, html = built
    page = html.split('<script id="data" type="application/json">', 1)[0] + html.split("</script>", 1)[1]
    assert '<html lang="en"' in page and "const TEXT = {" in page
    for gone in ("I18N", "b-lang", "Intl.", "tr-TR", "TR_TEXT", "fromData", "Turkish"):
        assert gone not in page, gone
    assert not re.search("[\u015f\u011f\u0131\u0130\u015e\u011e\u00e7\u00f6\u00fc\u00c7\u00d6\u00dc]", page)
    assert 'const pct = v => (100 * v).toFixed(v < 0.1 && v > 0 ? 1 : 0) + "%";' in page
    for fragment in ("#lang=tr", "#view=explore&lang=tr&day=3", "#view=story&scene=4&lang=tr"):
        assert browser.open(page_url + fragment, 1280, 720) == "ok" and not browser.errors
        assert browser.evaluate("document.documentElement.lang") == "en"
        assert browser.evaluate("document.getElementById('tabs').textContent.replace(/\\s+/g, ' ').trim()") == "Claims What it means Story Explore The seal Reproduce"
    assert browser.evaluate("[state.view, state.scene]") == ["story", 3]
    assert browser.evaluate("document.getElementById('sc-title').textContent") == "Cheating insurer"


def test_story_uses_the_committed_results(built, builder):
    data, _ = built
    story = data["story"]
    assert story["person"]["id"] in [p["id"] for p in data["persons"]] and isinstance(story["person"]["by_rule"], bool)
    n = story["numbers"]
    assert n == builder.story_numbers() and len(n["sources"]) == 4
    e2 = json.loads((ROOT / n["sources"][1]).read_text())["package_profile"]
    last = f"by_{e2['setup']['horizons'][-1]}d"
    assert n["tiers"][1] == {"kind": "cheat_lag1", "public": e2["power"]["D=0.5|cheat_lag1|twolayer|public"][last],
                             "private": e2["power"]["D=0.5|cheat_lag1|twolayer|private"][last]}
    assert n["crowd"]["single"] == e2["power"]["D=0.5|cheat_same|twolayer|public"]["median_day"]
    assert n["passive"]["without_nudge"] > 10 * n["passive"]["with_nudge"]
    assert all(naive > 0.5 and sealed <= 0.05 for naive, sealed in (n["framing"][a] for a in ("A1", "A3", "A4")))


def test_story_person_prefers_real_data_and_a_public_alarm(builder):
    sv = lambda honest, cheat: {"combos": {"twolayer|0.5": {"sv": {
        "honest_coach": {"ap": honest[0], "av": honest[1]}, "cheat_same": {"ap": cheat[0], "av": cheat[1]}}}}}
    person = lambda pid, source, modes: {"id": pid, "source": source, "modes": {m: {} for m in modes}}
    persons = [person("a", "pmdata", ("real", "boot")), person("b", "pmdata", ("real", "boot")),
               person("c", "pmdata", ("real", "boot")), person("s", "synthea", ("real",))]
    series = {"a|real": sv((None, None), (None, 40)), "a|boot": sv((None, None), (30, 20)),
              "b|real": sv((None, None), (67, None)), "b|boot": sv((None, None), (90, 50)),
              "c|real": sv((50, None), (10, 10)), "c|boot": sv((None, None), (5, 5)),
              "s|real": sv((None, None), (3, 3))}
    met = lambda pid, mode: {"id": pid, "mode": mode, "by_rule": True}
    assert builder.story_person(persons, series) == met("b", "real")
    del series["b|real"]; persons[1]["modes"].pop("real")
    assert builder.story_person(persons, series) == met("a", "real")
    series["a|real"] = sv((None, None), (None, None))
    assert builder.story_person(persons, series) == met("c", "boot")
    assert builder.story_person([], {}) is None
    quiet = {key: sv((None, None), (None, None)) for key in series}
    assert builder.story_person(persons, quiet) == {"id": "a", "mode": "real", "by_rule": False}


def test_scene_4_says_how_often_a_redrawn_key_ends_in_an_alarm(built, builder):
    data, html = built
    person, red = data["story"]["person"], data["story"]["redraws"]
    if person["mode"] == "real" and person["id"] in data["rerand"]:
        rates = [r["cheat_same"] for r in data["rerand"].values()]
        assert red["person"] == data["rerand"][person["id"]]["cheat_same"]
        assert red["participants"] == len(rates) and red["n"] == data["meta"]["rerandom_redraws"]
        for tier in ("public", "private"):
            assert red["mean"][tier] == round(sum(r[tier] for r in rates) / len(rates), 4)
        T = next(p for p in data["persons"] if p["id"] == person["id"])["modes"]["real"]["T"]
        assert red["audit_days"] == T
    else:
        assert red is None
    persons = [{"id": "a", "modes": {"real": {"T": 9}}}, {"id": "s", "modes": {"real": {"T": 9}}}]
    rerand = {"a": {"cheat_same": {"public": 0.5, "private": 0.25}}}
    assert builder.story_redraws({"id": "a", "mode": "boot", "by_rule": True}, persons, rerand, 10) is None
    assert builder.story_redraws({"id": "s", "mode": "real", "by_rule": True}, persons, rerand, 10) is None
    assert builder.story_redraws(None, persons, rerand, 10) is None
    assert builder.story_redraws({"id": "a", "mode": "real", "by_rule": True}, persons, rerand, 10) == {
        "n": 10, "kind": "cheat_same", "audit_days": 9, "person": {"public": 0.5, "private": 0.25},
        "participants": 1, "mean": {"public": 0.5, "private": 0.25}}
    for phrase in ("The key of this scene was not picked by hand.", "If the secret key is drawn again",
                   'id="sc-side"', 'id="sc-fine"'):
        assert phrase in html, phrase


def test_evidence_is_gray_until_the_alarm(built):
    _, html = built
    assert ".h-fill { fill: var(--context); } .h-fill.alarm { fill: var(--alarm); }" in html
    assert '"rotate(' not in html and "USE DETECTED" in html
    assert ".gauge i { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 6px; background: var(--context); }" in html
    vault = html.split("function vaultPane", 1)[1].split("function hrPanes", 1)[0]
    assert "--trace" not in vault and vault.count('color: "--context"') == 2


def test_each_colour_has_one_meaning(built):
    _, html = built
    css = html.split("<style>", 1)[1].split("</style>", 1)[0]
    tokens = lambda block: dict(re.findall(r"(--[\w-]+): (#[0-9A-Fa-f]{6})", block))
    light, dark = tokens(css.split(":root {", 1)[1].split("}", 1)[0]), tokens(css.split(':root[data-theme="dark"] {', 1)[1].split("}", 1)[0])
    for theme in (light, dark):
        assert len({theme[k] for k in ("--trace", "--alarm", "--context", "--strong")}) == 4
    assert ".h-heart { fill: var(--strong);" in css and ".h-sil { fill: var(--context);" in css and "animation: beat" in css
    used = lambda token: sorted(" ".join(sel.split()) for sel in re.findall(r"([^{}]+)\{[^{}]*var\(--" + token + r"\)", css))
    assert used("alarm") == sorted([".h-fill.alarm", ".gauge.alarm i", ".state-alarm", ".h-label", ".h-stamp-a",
                                    ".pill.not", ".check .out", ".rule .st.out"])
    assert used("trace") == sorted([".h-lock", ".h-lockarc", ".h-chip", ".brand svg", ".big-nudge b", ".cmp .b i.nudge",
                                    ".steps .detail b.nudge"])
    code = html.split("</style>", 1)[1]
    assert "--honest" not in html and code.count("var(--trace)") == 4
    assert "button.primary { background: var(--ink);" in css and ":focus-visible { outline: 2px solid var(--ink);" in css
    assert 'button[aria-pressed="true"] { background: var(--panel);' in css
    assert re.findall(r'color: "--trace", kind: "(\w+)"', code) == ["step", "bars"]
    story = code.split("function renderStory", 1)[1].split("const FIT", 1)[0]
    assert '"--trace"' not in story and story.count('"--alarm"') == 3 and story.count('"--strong"') == 6


def test_steps_and_sleep_are_those_of_the_person(built, fake):
    data, _ = built
    s = replay.usable_series(pmdata.load_all(fake))["p01"]
    world = replay.real_world(s, 20261115)
    A0, T = world.params.warmup_days, world.params.audit_days
    cell = data["series"]["pmdata:p01|real"]
    steps = np.frombuffer(base64.b64decode(cell["steps"]), dtype="<u2")
    assert np.array_equal(steps, np.clip(np.rint(world.d["steps"][0, A0:A0 + T]), 0, 65535))
    assert np.array_equal(int16(cell["sleep"]), np.rint(world.d["sleep"][0, A0:A0 + T]))


def test_screenshot_script_names_its_views_and_keeps_them_under_demo(screens, monkeypatch, tmp_path):
    names = [s[0] for s in screens.SHOTS]
    assert len(names) == len(set(names)) == 21 and all(n.split("_1")[0].endswith("_en") for n in names)
    assert {(w, h) for _, w, h, _, _ in screens.SHOTS} == {(1280, 720), (1280, 600), (1512, 860), (1440, 900)}
    page = tmp_path / "index.html"
    page.write_text("<!doctype html>", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["demo_screens.py", "--page", str(page), "--out", str(tmp_path / "pictures")])
    with pytest.raises(SystemExit, match="under demo/screens/"):
        screens.main()
    assert not (tmp_path / "pictures").exists()
    monkeypatch.setenv(screens.CHROME_VAR, str(tmp_path / "no-such-chrome"))
    with pytest.raises(screens.ConfigError):
        screens.find_chrome()
    monkeypatch.setenv(screens.CHROME_VAR, str(page))
    assert screens.find_chrome() == str(page)
    assert screens.foreign_requests(["file:///a/index.html", "data:,x", "https://example.org/f.js"],
                                    "file:///a/index.html#view=story") == ["https://example.org/f.js"]


WINDOWS = [(1280, 600), (1280, 720), (1440, 900), (1512, 860), (1920, 1080)]




def test_the_picture_of_the_readme_is_taken_only_from_a_synthetic_run_at_a_clean_commit(screens, tmp_path):
    assert screens.README_PICTURE == ROOT / "figures" / "page_claims.png"
    assert screens.README_VIEW == (1280, 800, "view=claims&theme=light")
    page = tmp_path / "index.html"
    page.write_text("<!doctype html><p>synthea:1</p>", encoding="utf-8")
    with pytest.raises(SystemExit, match="is not the page of a run"):
        screens.run_of(page)
    good = {"data": "synthetic only", "status": "complete", "git": {"commit": "0123456789abcdef", "dirty": False}}
    write = lambda **change: (tmp_path / "run_manifest.json").write_text(json.dumps({**good, **change}))
    write()
    assert screens.run_of(page)["git"]["commit"] == "0123456789abcdef"
    write(git={"commit": "0123456789abcdef", "dirty": True})
    with pytest.raises(SystemExit, match="uncommitted changes"):
        screens.run_of(page)
    write(git={"commit": None, "dirty": None})
    with pytest.raises(SystemExit, match="uncommitted changes"):
        screens.run_of(page)
    write(data="synthetic and real (PMData); do not redistribute")
    with pytest.raises(SystemExit, match="real participants"):
        screens.run_of(page)
    write(status="failed in the prototype")
    with pytest.raises(SystemExit, match="did not finish"):
        screens.run_of(page)
    write()
    page.write_text('<!doctype html><script>{"id":"pmdata:p01"}</script>', encoding="utf-8")
    with pytest.raises(SystemExit, match="real participants"):
        screens.run_of(page)


def test_the_readme_starts_with_run_it_and_shows_the_page():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    sections = re.findall(r"^## (.+)$", text, flags=re.M)
    assert sections[:2] == ["Run it", "Status"] and "Limits" in sections
    run_it = text.split("## Run it", 1)[1].split("\n## ", 1)[0]
    assert run_it.lstrip().startswith("```sh\npython3 run.py") and "on Windows: py run.py" in run_it
    for said in ("Python 3.11 or newer", "wheels for 3.11 to 3.14", "`constraints.txt`", "`site/index.html`", "`healthtwin-page`",
                 "[docs/for_reviewers.md](docs/for_reviewers.md)", "Every person\nis synthetic and every service is simulated."):
        assert said in run_it, said
    assert "(figures/page_claims.png)" in run_it
    data = (ROOT / "figures" / "page_claims.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) < 1_000_000
    assert (int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")) == (1280, 800)
    assert "*The first screen of the page after `python3 run.py`, in a window of 1280 by 800:" in run_it
    assert "the idea, the nine claims and whether they held. Every person\nis synthetic" in run_it
    assert not re.search(r"at commit `[0-9a-f]{7,40}`", run_it)


@pytest.mark.parametrize("width,height", WINDOWS)
def test_page_runs_in_a_browser(built, screens, browser, page_url, width, height):
    data, _ = built
    boot = browser.open(page_url + "#selftest&open=d-table,d-rerand,d-e2,d-e3", width, height)
    n_checks = 8 + 2 + 5 * 2 * 2 + 3 * 3
    assert boot == f"ok selftest {n_checks}"
    assert not browser.errors
    assert all(r == page_url or r.startswith("data:font/woff2;base64,") for r in browser.requests)
    assert screens.foreign_requests(browser.requests, page_url) == []
    dom = browser.evaluate("document.documentElement.outerHTML")
    assert re.search(r'<div id="boot-error"[^>]*hidden', dom)
    rows = lambda table: re.search(rf'<table id="{table}">(.*?)</table>', dom, flags=re.S).group(1).count("<tr")
    assert rows("e2-tbl") == 1 + len(data["e2"]["rows"]) > 5
    assert rows("e3-tbl") == 1 + len(data["e3"]["rows"]) == 7
    assert rows("r-tbl") == 6 and rows("tbl") > 10
    assert len(re.findall(r'aria-label="Scene \d"', dom)) == 8
    assert "<path" in re.search(r'<svg id="c-vault".*?</svg>', dom, flags=re.S).group(0)
    assert "h-heart" in re.search(r'<svg id="x-hero".*?</svg>', dom, flags=re.S).group(0)


def test_story_is_locked_to_the_window_on_a_presentation_screen(browser, page_url):
    below = "Math.round(document.getElementById('b-next').getBoundingClientRect().bottom - window.innerHeight)"
    for width, height, locked in ((1280, 720, True), (1280, 600, True), (1280, 540, True), (900, 540, True),
                                  (1280, 539, False), (899, 720, False)):
        for scene in (2, 4, 5):
            assert browser.open(page_url + f"#view=story&scene={scene}&day=99999", width, height) == "ok"
            assert browser.evaluate("fits()") is locked
            if locked:
                assert browser.evaluate(below) <= 0, (width, height, scene)
                assert browser.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert browser.evaluate("FIT") == "(min-width: 900px) and (min-height: 540px)"


def test_story_keys_and_the_box_about_the_person(built, browser, page_url):
    T = story_days(built[0])
    space = lambda: browser.key(" ", "Space", 32, " ")
    focus = lambda ident: browser.evaluate(f"document.getElementById('{ident}').focus()")
    assert browser.open(page_url + "#view=story&scene=4", 1280, 720) == "ok"
    browser.evaluate("""(() => { DATA.story.person.by_rule = true;
        DATA.story.redraws = DATA.story.redraws || { n: 40, kind: "cheat_same", audit_days: 9, participants: 2,
            person: { public: 0.5, private: 0.25 }, mean: { public: 0.5, private: 0.25 } };
        renderAll(); })()""")
    space()
    browser.wait(0.7)
    assert browser.evaluate("state.splaying") and browser.evaluate("state.sday") > 0
    space()
    assert not browser.evaluate("state.splaying")
    focus("b-next")
    space()
    assert browser.evaluate("[state.scene, state.splaying]") == [3, True]
    space()
    assert browser.evaluate("[state.scene, state.splaying]") == [3, False]
    focus("b-splay")
    space()
    assert browser.evaluate("state.splaying") is True
    space()
    assert browser.evaluate("state.splaying") is False
    assert browser.evaluate("window.scrollY") == 0

    card = "[document.getElementById('sc-side').hidden, document.getElementById('sc-side').classList.contains('pending'), " \
           "getComputedStyle(document.getElementById('sd-body')).visibility, document.getElementById('sd-k').textContent]"
    browser.click(*browser.centre("#b-sstart"))
    hidden, pending, shown, title = browser.evaluate(card)
    assert (hidden, pending, shown) == (False, True, "hidden") and title.startswith("When the run ends")
    width_before = browser.evaluate("document.getElementById('sc-stage').clientWidth")
    browser.click(*browser.centre("#b-send"))
    hidden, pending, shown, title = browser.evaluate(card)
    assert (hidden, pending, shown) == (False, False, "visible") and title.startswith("If the secret key is drawn again")
    assert browser.evaluate("document.getElementById('sc-stage').clientWidth") == width_before

    box = "[document.getElementById('b-how').getAttribute('aria-expanded'), document.getElementById('sc-how').hidden]"
    assert browser.evaluate(box) == ["false", True]
    focus("b-how")
    browser.key("Enter", "Enter", 13, "\r")
    assert browser.evaluate(box) == ["true", False]
    assert "not picked by hand" in browser.evaluate("document.getElementById('sc-how').textContent")
    assert browser.evaluate("document.getElementById('sc-how').getBoundingClientRect().top") >= 0
    browser.key("Escape", "Escape", 27)
    assert browser.evaluate(box) == ["false", True] and browser.evaluate("document.activeElement.id") == "b-how"
    space()
    assert browser.evaluate(box) == ["true", False] and not browser.evaluate("state.splaying")
    space()
    assert browser.evaluate(box) == ["false", True]
    browser.click(*browser.centre("#b-how"))
    assert browser.evaluate(box) == ["true", False]
    browser.click(*browser.centre("#sc-title"))
    assert browser.evaluate(box) == ["false", True]
    browser.click(*browser.centre("#b-how"))
    browser.key("ArrowRight", "ArrowRight", 39)
    assert browser.evaluate("state.scene") == 4 and browser.evaluate(box) == ["false", True]
    space()
    assert browser.evaluate("[state.splaying, window.scrollY]") == [False, 0]
    browser.key("ArrowLeft", "ArrowLeft", 37)
    assert browser.evaluate("[state.scene, state.sday]") == [3, 0]

    below = "Math.round(document.getElementById('sources').getBoundingClientRect().bottom - window.innerHeight)"
    assert browser.evaluate(below) > 0
    browser.click(*browser.centre("#b-sources"))
    browser.wait(0.3)
    assert browser.evaluate(below) <= 0 and browser.evaluate("window.scrollY") > 0
    assert "It cannot see a copy of the heart rate" in browser.evaluate("document.getElementById('sources').textContent")
    assert not browser.errors


def test_explore_keeps_player_vault_states_and_the_day_in_sight(browser, page_url):
    box = lambda selector: browser.evaluate("(() => { const r = document.querySelector(%r).getBoundingClientRect();"
                                            " return [r.top, r.bottom, r.left, r.right]; })()" % selector)
    assert browser.open(page_url + "#view=explore&day=99999", 1440, 900) == "ok"
    for selector in ("#f-person", "#f-mode", "#scenarios", "#b-play", "#b-start", "#b-end", "#f-day", "#t-day",
                     "#g-pub", "#g-pub-state", "#g-priv", "#g-priv-state", "#x-hero", "#c-vault"):
        top, bottom, left, right = box(selector)
        assert 0 <= top < bottom <= 900 and 0 <= left < right <= 1440, selector
    assert box("#x-hero")[3] <= box("#c-vault")[2]
    groups = "Array.from(document.querySelectorAll('#scenarios .fld')).map(g => [g.querySelector('.cap').textContent, g.querySelectorAll('button').length])"
    assert browser.evaluate(groups) == [["Honest", 2], ["Cheating", 3]]
    advanced = "['f-person', 'f-mode', 'f-design', 'f-budget', 'f-win', 'f-speed'].map(i => !!document.getElementById(i).closest('#d-adv'))"
    assert browser.evaluate(advanced) == [False, False, True, True, True, True]
    height = "document.getElementById('c-vault').getBoundingClientRect().height"
    before = browser.evaluate(height)
    browser.evaluate("renderAll(); renderAll(); renderAll()")
    assert browser.evaluate(height) == before and abs(box("#x-hero-card")[1] - box("#x-vault-card")[1]) <= 2
    browser.evaluate("window.scrollTo(0, 1200)")
    browser.wait(0.1)
    assert browser.evaluate("window.scrollY") > 500 and box("#x-sticky")[0] == 0
    for selector in ("#b-play", "#f-day", "#t-day", "#g-pub-state", "#g-priv-state"):
        top, bottom, _, _ = box(selector)
        assert 0 <= top < bottom <= 130, selector
    browser.open(page_url + "#view=explore&day=99999", 700, 900)
    assert browser.evaluate("document.documentElement.scrollWidth") <= 700
    assert box("#c-vault")[0] >= box("#x-hero")[1]
    assert not browser.errors


@pytest.fixture(scope="module")
def page_url(built, tmp_path_factory):
    page = tmp_path_factory.mktemp("demo") / "index.html"
    page.write_text(built[1], encoding="utf-8")
    return page.as_uri()


def story_days(data):
    person = data["story"]["person"]
    return next(p for p in data["persons"] if p["id"] == person["id"])["modes"][person["mode"]]["T"]


def test_a_run_starts_on_day_0_and_the_buttons_move_it(built, browser, page_url):
    T = story_days(built[0])
    click = lambda selector: browser.click(*browser.centre(selector))
    assert browser.open(page_url + "#view=story&scene=4", 1280, 720) == "ok"
    assert browser.evaluate("[state.sday, state.splaying]") == [0, False]
    assert browser.evaluate("document.querySelectorAll('#sc-svg .h-fill.alarm, #sc-svg .h-stamp').length") == 0
    click("#b-send")
    assert browser.evaluate("state.sday") == T - 1
    click("#b-sstart")
    assert browser.evaluate("state.sday") == 0
    click("#b-splay")
    browser.wait(0.7)
    assert browser.evaluate("state.splaying") and 0 < browser.evaluate("state.sday") < T - 1
    click("#b-splay")
    assert not browser.evaluate("state.splaying")
    assert browser.evaluate("STORY_SECONDS") == 18
    assert abs(browser.evaluate(f"storySpeed({T})") * 18 - (T - 1)) < 1e-9
    assert abs(browser.evaluate("storySpeed(1825)") * 18 - 1824) < 1e-9
    click("#b-send"); click("#b-prev")
    assert browser.evaluate("[state.scene, state.sday]") == [2, 0]
    browser.open(page_url + "#view=story&scene=4&day=7", 1280, 720)
    assert browser.evaluate("state.sday") == 7
    browser.open(page_url + "#view=story&scene=4&day=99999", 1280, 720)
    assert browser.evaluate("state.sday") == T - 1

    assert browser.open(page_url + "#view=explore", 1440, 900) == "ok"
    assert browser.evaluate("[state.day, state.playing]") == [0, False]
    assert browser.evaluate("document.querySelectorAll('#x-hero .h-fill.alarm, #x-hero .h-stamp, .gauge.alarm').length") == 0
    browser.open(page_url + "#view=explore&day=5", 1440, 900)
    assert browser.evaluate("state.day") == 5
    click('#scenarios button[data-service="honest_coach"]')
    assert browser.evaluate("[state.service, state.day]") == ["honest_coach", 5]
    choose = "(() => {{ const s = document.getElementById('{0}'); s.value = '{1}'; s.dispatchEvent(new Event('change')); }})()"
    browser.evaluate(choose.format("f-budget", "1"))
    assert browser.evaluate("[state.budget, state.day]") == [1, 5] and not browser.errors
    assert browser.evaluate("document.getElementById('s-group').hidden") is False
    browser.evaluate(choose.format("f-person", "1"))
    assert browser.evaluate("[state.person, state.day]") == [1, 0]
    last = browser.evaluate("personAt(state.person).modes[state.mode].T - 1")
    click("#b-end")
    assert browser.evaluate("state.day") == last
    browser.evaluate("document.querySelector('#f-mode button[data-mode=boot]').click()")
    assert browser.evaluate("[state.mode, state.day]") == ["boot", 0]
    click("#b-play")
    browser.wait(0.5)
    assert browser.evaluate("state.playing") and browser.evaluate("state.day") > 0
    click("#b-start")
    assert browser.evaluate("[state.day, state.playing]") == [0, False]
    assert not browser.errors


def test_synthea_only_build_has_no_group(builder):
    data = builder.build(False, 1, synthea_size=(6, 200))
    assert [p["source"] for p in data["persons"]] == ["synthea"]
    assert data["group"] == {} and data["rerand"] == {} and data["meta"]["group_size"] == 0
    assert "pmdata" not in "".join(data["series"])


def test_framing_panel_carries_the_e3_table(built, builder):
    data, html = built
    e3 = builder.load_e3()
    assert e3 is not None and data["e3"] == e3
    assert [r["rule"] for r in e3["rows"]] == ["-", "R2", "none", "none", "R4", "R5"]
    assert len(e3["key"]["sealed"]) == 2 and len(e3["key"]["leaked"]) == 2
    assert 'id="e3-tbl"' in html and 'id="e2-tbl"' in html
    assert builder.load_e2()["labels"] == builder.KIND_LABELS


STILL_EXPLORE = """(() => {
  const top = id => Math.round(100 * document.getElementById(id).getBoundingClientRect().top) / 100;
  const out = { combos: 0, days: 0, changes: 0, texts: {}, moved: [], person: personAt(state.person).id };
  const keep = [state.service, state.mode, state.day];
  for (const b of document.querySelectorAll("#scenarios button")) for (const mode in personAt(state.person).modes) {
    state.service = b.dataset.service; state.mode = mode; state.day = 0; state.playing = false; renderAll();
    window.scrollTo(0, 400);
    const T = personAt(state.person).modes[mode].T; let first = null, last = "";
    for (let day = 0; day < T; day++) {
      state.day = day; renderExplore();
      // while it plays the button reads "Pause", and "Play" again on the last day
      document.getElementById("b-play").textContent = day < T - 1 ? t("pause") : t("play");
      const text = ["g-pub-state", "g-pub-s", "g-priv-state", "g-priv-s"].map(i => document.getElementById(i).textContent).join(" | ");
      for (const i of ["g-pub-state", "g-priv-state"]) out.texts[document.getElementById(i).textContent] = true;
      if (text !== last) { out.changes++; last = text; }
      const now = [document.getElementById("x-sticky").getBoundingClientRect().height, top("f-day"), top("g-pub"), top("g-priv"), window.scrollY];
      if (first === null) first = now;
      else if (now.join() !== first.join() && out.moved.length < 5) out.moved.push([b.dataset.service, mode, day, first, now, text]);
      out.days++;
    }
    out.combos++;
  }
  [state.service, state.mode, state.day] = keep; out.texts = Object.keys(out.texts).sort(); renderAll(); window.scrollTo(0, 0);
  return out;
})()"""
STILL_STORY = """(() => {
  const out = { days: 0, moved: [] }, T = storyData("honest_coach").T, bar = document.getElementById("sc-progress");
  let first = null;
  for (let day = 0; day < T; day++) {
    state.sday = day; renderStory();
    const r = bar.getBoundingClientRect(), now = [Math.round(100 * r.top) / 100, r.height, r.width, window.scrollY];
    if (first === null) first = now; else if (now.join() !== first.join() && out.moved.length < 5) out.moved.push([day, first, now]);
    out.days++;
  }
  state.sday = 0; renderStory();
  return out;
})()"""
STILL_WINDOWS = ((1100, 700), (1280, 800), (1440, 900), (1920, 1080), (390, 844))


@pytest.mark.parametrize("width,height", STILL_WINDOWS)
def test_nothing_moves_in_explore_while_a_run_plays(built, browser, page_url, width, height):
    data, _ = built
    assert browser.open(page_url + "#view=explore", width, height) == "ok" and not browser.errors
    got = browser.evaluate(STILL_EXPLORE)
    person = next(p for p in data["persons"] if p["id"] == got["person"])
    assert set(person["modes"]) == {"real", "boot"}
    assert got["combos"] == 5 * 2 and got["days"] == 5 * sum(m["T"] for m in person["modes"].values())
    assert got["texts"] == ["ALARM", "building", "no evidence yet"] and got["changes"] > 100
    assert got["moved"] == [], got["moved"]
    assert not browser.errors


@pytest.mark.parametrize("width,height", STILL_WINDOWS)
@pytest.mark.parametrize("scene", (3, 4))
def test_the_progress_bar_of_the_story_stays_where_it_is(built, browser, page_url, scene, width, height):
    assert browser.open(page_url + f"#view=story&scene={scene}", width, height) == "ok" and not browser.errors
    got = browser.evaluate(STILL_STORY)
    assert got["days"] == story_days(built[0]) and got["moved"] == [], got["moved"]
