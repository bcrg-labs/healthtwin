import hashlib
import html
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from healthtwin import claims as cl

ROOT = Path(__file__).resolve().parents[1]
CELL = "honest_coach|twolayer|public"


def load(name):
    key = "healthtwin_test_" + name.replace(".", "_").replace("/", "_")
    spec = importlib.util.spec_from_file_location(key, ROOT / name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def site_builder():
    return load("scripts/build_site.py")


@pytest.fixture(scope="module")
def run():
    return load("run.py")


def make_site(run, folder: Path, profile: str = "quick") -> Path:
    shutil.copytree(ROOT / "results" / profile, folder / "run" / profile)
    shutil.copytree(ROOT / "results" / "proto", folder / "run" / "proto")
    args = run.parse_args(["--no-open", "--_site", str(folder)] + (["--full"] if profile == "reproduce" else []))
    log = run.Log(folder / "run_log.txt", echo=False)
    check = run.rerun_check(args, log, folder / "run")
    _, _, data, cf = run.claim_lines(args, folder / "run")
    proto = dict(packet_valid=True, public_e_value=0.3869, public_alarm=False, verify_exit_code=0, audit_days=60,
                 seed=20261115, verify_equals_the_auditor=True)
    steps = [{"step": "environment", "seconds": 0.4}, {"step": "experiments", "seconds": 33.9},
             {"step": "tamper check", "seconds": 12.2}]
    run.write_manifest(folder, run.build_manifest(args, folder, 1795300000.0, 1795300091.5, steps, data, cf, check,
                                                  proto, "complete"))
    return folder


@pytest.fixture(scope="module")
def small_data():
    from healthtwin import pagedata
    return pagedata.build(False, 2, synthea_size=(8, 300))


@pytest.fixture(scope="module")
def quick_page(site_builder, run, small_data, tmp_path_factory):
    site = make_site(run, tmp_path_factory.mktemp("quick") / "site")
    ctx = site_builder.load_context(site)
    return site, ctx, site_builder.render(ctx, small_data)


def rows_of(page: str) -> list[str]:
    body = page.split('aria-label="Claims">', 1)[1].split('</ol>', 1)[0]
    return body.split('<details class="claim" ')[1:]


def text_of(fragment: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


def test_the_page_is_one_file_that_loads_nothing(quick_page):
    _, _, page = quick_page
    assert page.lstrip().lower().startswith("<!doctype html>") and 'lang="en"' in page
    assert not re.search(r"<script[^>]*\ssrc=", page)
    assert not re.search(r"<(link|img|iframe|object|embed|audio|video|source)\b", page, flags=re.I)
    assert not re.search(r"@import|\bfetch\(|XMLHttpRequest|WebSocket|sendBeacon|importScripts", page)
    urls = [u for u in re.findall(r"url\(([^)]{0,40})", page) if not u.startswith("#")]
    assert len(urls) == 4 and all(u.startswith("data:font/woff2;base64,") for u in urls)
    assert not re.search(r"""(src|href)=["'](https?:)?//""", page)
    assert len(re.findall(r"<script\b", page)) == 2
    assert not re.search(r"__[A-Z_]+__", page)


def test_the_mock_up_syntax_and_its_network_fonts_are_not_copied(quick_page):
    _, _, page = quick_page
    for trace in ("<x-dc", "<sc-for", "<sc-if", "{{", "DCLogic", "fonts.googleapis", "JetBrains", "support.js"):
        assert trace not in page, trace
    assert page.count("@font-face") == 4 and '"Inter"' in page and '"Space Grotesk"' in page
    assert "--mono: ui-monospace," in page


def test_the_embedded_fonts_are_the_committed_files(site_builder):
    css = site_builder.font_css()
    for name in site_builder.FONT_FACES:
        data = (ROOT / "fonts" / name).read_bytes()
        assert __import__("base64").b64encode(data).decode() in css, name
    assert set(site_builder.FONT_FACES) == {p.name for p in (ROOT / "fonts").glob("*.woff2")}


def test_the_opening_number_is_counted_from_the_verdicts(site_builder, quick_page, tmp_path):
    _, ctx, page = quick_page
    met, with_result, pending = site_builder.tally(ctx)
    words = [cl.verdict(ctx.cf, r) for r in ctx.committed]
    assert (met, with_result, pending) == (sum(w in ("Target met", "Identical") for w in words),
                                           sum(w is not None for w in words), words.count(None))
    big, small = site_builder.tally_text(ctx)
    assert f'<b class="num">{big}</b>' in page and small in page
    if pending:
        assert small == f"claims with a result meet their target in the committed full run · {pending} pending"
    results = tmp_path / "results"
    shutil.copytree(ROOT / "results" / "reproduce", results / "reproduce")
    (results / "proto").mkdir()
    (results / "proto" / "equality.json").write_text(json.dumps({"all_equal": True}))
    (results / "proto" / "tamper.json").write_text(json.dumps({"refused_as_specified": 5, "unaltered_valid": True}))
    done = site_builder.load_context(None, results=results)
    assert site_builder.tally(done) == (9, 9, 0)
    assert site_builder.tally_text(done) == ("9 of 9", "claims meet their target in the committed full run")
    (results / "proto" / "equality.json").write_text(json.dumps({"all_equal": False}))
    assert site_builder.tally_text(site_builder.load_context(None, results=results))[0] == "8 of 9"
    (results / "proto" / "equality.json").write_text(json.dumps({"all_equal": True}))
    for doc in ({"refused_as_specified": 4, "unaltered_valid": True}, {"refused_as_specified": 5, "unaltered_valid": False}):
        (results / "proto" / "tamper.json").write_text(json.dumps(doc))
        spoiled = site_builder.load_context(None, results=results)
        assert site_builder.tally_text(spoiled)[0] == "8 of 9"
        assert cl.verdict(spoiled.cf, spoiled.committed[8]) == "Target not met"


def test_every_claim_has_its_row_with_target_numbers_and_verdict(quick_page):
    _, ctx, page = quick_page
    rows = rows_of(page)
    assert len(rows) == 9
    kinds = {"design target": "Design target", "pre-specified": "Pre-specified", "equality check": "Equality check"}
    for k, (row, result) in enumerate(zip(rows, ctx.committed)):
        claim = result.claim
        assert f'id="claim-{claim.id}"' in row and f'<span class="no">{k + 1}</span>' in row
        text = text_of(row)
        assert claim.title in text and claim.target_short in text and kinds[claim.kind] in text
        assert 'href="../configs/claims.toml"' in row
        word = cl.verdict(ctx.cf, result)
        assert (word or "Result pending") in text
        headline = cl.headline_text(result)
        if headline:
            assert headline[:1].upper() + headline[1:] in text
        n = len(result.checks)
        assert row.count('<div class="check">') == n and f'data-checks="{n}"' in row
    assert [("Pre-specified" in text_of(r)) for r in rows] == [False] * 5 + [True] + [False] * 2 + [True]
    assert "pill pending" not in "".join(rows)


def test_a_claim_without_a_results_file_is_pending_and_nothing_is_made_up(site_builder, small_data, tmp_path):
    results = tmp_path / "results"
    shutil.copytree(ROOT / "results" / "reproduce", results / "reproduce")
    ctx = site_builder.load_context(None, results=results)
    assert site_builder.tally(ctx) == (7, 7, 2)
    assert site_builder.tally_text(ctx) == ("7 of 7", "claims with a result meet their target in the committed full run · 2 pending")
    rows = rows_of(site_builder.render(ctx, small_data))
    for k in (7, 8):
        assert "pill pending" in rows[k] and "Result pending" in text_of(rows[k]) and "result pending" in text_of(rows[k])
        assert "Identical" not in text_of(rows[k]) and "Target met" not in text_of(rows[k])
    assert "pill pending" not in "".join(rows[:7])


def test_every_claim_is_closed_when_the_page_loads(site_builder, quick_page):
    _, _, page = quick_page
    rows = rows_of(page)
    assert site_builder.OPEN_BY_DEFAULT is None
    for row in rows:
        assert re.match(r'id="claim-\w+"><summary>', row) and " open" not in row.split("<summary>", 1)[0]
        assert re.search(r'</summary><div class="checks" id="checks-\w+" data-checks="\d">', row)
    assert ">1 check<" in rows[7] and ">3 checks<" in rows[0]
    assert len(re.findall(r"<details\b[^>]*\sopen\b", page)) == 0


def test_each_row_leads_with_one_plain_line_whose_numbers_are_read_from_the_results(site_builder, quick_page, tmp_path):
    _, ctx, page = quick_page
    lines = [text_of(row.split("<summary>", 1)[1].split("</summary>", 1)[0]) for row in rows_of(page)]
    e1 = json.loads((ROOT / "results" / "reproduce" / "e1_validity.json").read_text())["package_profile"]
    e2 = json.loads((ROOT / "results" / "reproduce" / "e2_frontier.json").read_text())["package_profile"]["power"]
    e3 = json.loads((ROOT / "results" / "reproduce" / "e3_framing.json").read_text())["package_profile"]["attacks"]
    e5 = json.loads((ROOT / "results" / "reproduce" / "e5_crowd.json").read_text())["package_profile"]["crowd"]
    control = json.loads((ROOT / "results" / "reproduce" / "negative_control.json").read_text())["cells"]
    equality = json.loads((ROOT / "results" / "proto" / "equality.json").read_text())
    share = lambda value: cl.number_text(value, "share")
    horizons = ("by_365d", "by_730d", "by_1825d")
    vaults = {name: v for name, v in e1["validity"].items() if name.endswith(("|public", "|private"))}
    honest = [v[h] for name, v in vaults.items() if name.startswith(("honest_coach|", "honest_insurer|",
              "honest_own_sensor|", "honest_weather|")) for h in horizons]
    own = [v[h] for name, v in vaults.items() if name.startswith("honest_own_sensor|") for h in horizons]
    sealed = [e3[name][h] for name in ("A0_control|public", "A2_tier_mimic|public", "A2_sleep_mimic|public",
                                       "A3_with_cutoff|public") for h in horizons]
    groups = e5["cheat_lag1|group20"]
    assert len(honest) == 72 and len(own) == 18 and groups["by_1825d"] == 0
    within = "limit 5%, within sampling error"
    assert lines == [
        f"1 An honest service is not accused: highest false-alarm share {share(max(honest))} ({within}) Target met",
        f"2 Use of today's value can be proven to anyone: a group of 20 proves it in a median of "
        f"{e5['cheat_same|group20']['median_day']:g} days (limit 60) Target met",
        f"3 Past use stays private: public evidence never flags it (0 of {groups['n']} groups), while the person's own "
        f"device catches it in {share(e2['D=0.5|cheat_mean28|twolayer|private']['by_1825d'])} (target at least 80%) Target met",
        f"4 Watching alone is not enough: it wrongly accuses the honest service for "
        f"{share(e1['passive_drsign']['honest_own_sensor']['by_1825d'])} of people; with the nudge at most {share(max(own))} "
        f"({within}) Target met",
        f"5 An honest service cannot be framed: a framing attempt ends in a rejected packet, or succeeds in at most "
        f"{share(max(sealed))} ({within}) Target met",
        f"6 It is the nudge that does the work: when the test is set up so the nudge cannot help, detection falls to chance "
        f"({share(control['cheat_same|sent_value|private']['by_1825d'])} and "
        f"{share(control['cheat_mean28|sent_value|private']['by_1825d'])}, {within}) Target met",
        "7 The package computes what the reference simulation computes: equal in 4 of 4 files, 158 cells compared Identical",
        f"8 The prototype computes what the experiments compute: all {equality['numbers_compared']:,} numbers identical Identical",
        "9 An altered evidence packet is refused: 5 of 5 altered copies refused as specified; the unaltered copy is valid Target met"]
    assert "4.95%" in lines[0] and "43 days" in lines[1] and "84.1%" in lines[2] and "71.7%" in lines[3] and "6,126" in lines[7]
    assert all("—" not in line for line in lines)
    results = tmp_path / "results"
    shutil.copytree(ROOT / "results" / "reproduce", results / "reproduce")
    shutil.copytree(ROOT / "results" / "proto", results / "proto")
    path = results / "reproduce" / "e5_crowd.json"
    doc = json.loads(path.read_text())
    doc["package_profile"]["crowd"]["cheat_lag1|group20"]["by_1825d"] = 1 / 36
    doc["package_profile"]["crowd"]["cheat_same|group20"]["median_day"] = 75
    path.write_text(json.dumps(doc))
    (results / "proto" / "equality.json").write_text(json.dumps({"all_equal": True}))
    (results / "proto" / "tamper.json").unlink()
    other = site_builder.load_context(None, results=results)
    said = [site_builder.plain_result(other, r) for r in other.committed]
    assert said[1] == ("Use of today's value can be proven to anyone", "75 days")
    assert cl.verdict(other.cf, other.committed[1]) == "Target not met"
    assert said[2] == ("What can be proven to others, and what only the person sees",
                       "Public 1 of 36 groups; private, 28-day mean 84.1%")
    assert cl.verdict(other.cf, other.committed[2]) == "Target met"
    assert said[7] == ("The prototype computes what the experiments compute", "every compared number identical")
    assert said[8] == ("An altered evidence packet is refused", "result pending")


def test_the_idea_is_drawn_in_three_steps_under_the_question(quick_page):
    _, _, page = quick_page
    section = page.split('id="view-claims"', 1)[1].split('id="view-means"', 1)[0]
    strip = section.split('<ol class="idea"', 1)[1].split("</ol>", 1)[0]
    steps = re.findall(r'<li class="step"><svg class="pic" aria-hidden="true" viewBox="0 0 40 40">.*?</svg><div><b>([^<]*)</b><span>([^<]*)</span></div></li>', strip)
    assert [html.unescape(title) for title, _ in steps] == [
        "Your twin shares a value", "It adds a small, secret nudge", "Does the service's score follow the nudge?"]
    assert all(line and len(line) < 60 and line.count(".") == 1 for _, line in steps)
    assert strip.count('<li class="to" aria-hidden="true">') == 2
    marks = ['id="h-claims"', '<ol class="idea"', '<div class="count">', 'aria-label="What just ran"', 'aria-label="Claims">',
             'id="claims-more"', '<div class="goto">']
    places = [section.index(m) for m in marks]
    assert places == sorted(places) and all(section.count(m) == 1 for m in marks)
    more = text_of(section.split('id="claims-more"', 1)[1].split("</details>", 1)[0])
    assert "A person's digital twin adds a small, secret nudge (dither) to one value it shares." in more
    assert "Quick numbers come from 60 people over 2 years, so they are noisy." in more and "Result pending" in more


def test_the_top_of_each_section_holds_at_most_two_sentences_and_the_rest_is_behind_show_more(quick_page):
    _, _, page = quick_page
    main = page.split('<main id="main">')[1].split("</main>")[0]
    for view in ("means", "seal", "reproduce"):
        section = main.split(f'id="view-{view}"', 1)[1]
        lede = text_of(re.search(r'</h1>\s*<p class="lede">(.*?)</p>', section, flags=re.S).group(1))
        assert 1 <= len(re.findall(r"[.?!](?: |$)", lede)) <= 2 and len(lede) < 170, (view, lede)
    claims = main.split('id="view-claims"', 1)[1].split('id="view-means"', 1)[0]
    assert '<p class="lede">' not in claims.split('aria-label="Claims">', 1)[0]
    assert main.count("<summary>Show more") == 5
    for mark, hidden in (('id="seal-more"', "as three programs talking over HTTP"),
                         ('id="reproduce-more"', "the re-run check compares yours with the committed ones"),
                         ('id="seal-full"', "One route stays open and is reported, not hidden")):
        assert hidden in text_of(main.split(mark, 1)[1].split("</details>", 1)[0]), mark
    tamper = main.split('id="tamper-h"', 1)[1].split("</section>", 1)[0]
    assert "its day 57 is audit day 30" in text_of(tamper.split("<summary>Show more</summary>", 1)[1].split("</details>", 1)[0])


def test_the_design_in_use_leads_the_checks_of_claim_4(quick_page):
    _, ctx, page = quick_page
    result = ctx.committed[3]
    text = text_of(rows_of(page)[3])
    lead = cl.lead_text(result.checks[1])
    assert lead.startswith("Two-layer nudge, the design in use: private ") and lead in text
    assert text.index(lead) < text.index("All designs and horizons:")
    assert "Passive " in text and "vaults, highest" in text


def test_the_page_does_not_show_when_a_target_was_written(quick_page):
    _, ctx, page = quick_page
    for claim in ctx.cf.claims:
        if claim.criteria_note:
            assert claim.criteria_note not in page and claim.criteria_note[:40] not in page
    assert "criteria_written" not in page and "criteria_note" not in page and "2026-11-15" not in page
    assert page.count(ctx.cf.meta["page_note"]) == 1
    visible = text_of(page.split('<main id="main">')[1].split("</main>")[0])
    for word in ("pre-stated", "written before", "prespecified"):
        assert word not in visible.lower()
    assert visible.count("Pre-specified") == 3 and visible.lower().count("pre-registered") == 1
    assert text_of(seal_of(page)).count("Pre-specified") == 1


def test_a_quick_run_never_shows_target_not_met_in_a_row(site_builder, run, tmp_path, small_data):
    site = make_site(run, tmp_path / "site")
    path = site / "run" / "quick" / "e1_validity.json"
    doc = json.loads(path.read_text())
    doc["package_profile"]["validity"][CELL]["by_730d"] = 0.9
    path.write_text(json.dumps(doc))
    page = site_builder.render(site_builder.load_context(site), small_data)
    rows = rows_of(page)
    assert all("pill not" not in row and "Target not met" not in row and "Differs" not in row for row in rows)
    assert "90.0%" in text_of(rows[0]) and "1 of 48 numbers outside their targets" in text_of(rows[0])
    assert "Target met" in text_of(rows[0])


def test_a_full_run_shows_its_own_verdicts_next_to_the_committed_numbers(site_builder, run, tmp_path, small_data):
    site = make_site(run, tmp_path / "site", "reproduce")
    path = site / "run" / "reproduce" / "e1_validity.json"
    doc = json.loads(path.read_text())
    doc["package_profile"]["validity"][CELL]["by_1825d"] = 0.9
    path.write_text(json.dumps(doc))
    ctx = site_builder.load_context(site)
    page = site_builder.render(ctx, small_data)
    rows = rows_of(page)
    assert ctx.own_is_decisive and "pill not" in rows[0] and "Target not met" in text_of(rows[0])
    assert "Committed: " in text_of(rows[0]) and 'class="val num out"' in rows[0]
    assert "pill met" in rows[1]
    head = page.split('<div class="crow head"', 1)[1].split("</div>", 1)[0]
    assert "This run" in head and "Committed" in head and ">this run<" in head and ">committed results<" in head
    assert "claims meet their target in this run" in page and '<b class="num">8 of 9</b>' in page
    assert "python3 run.py --full</code></div></div></details></aside>" not in page


def test_what_just_ran_comes_from_the_manifest(site_builder, quick_page):
    site, ctx, page = quick_page
    box = page.split('aria-label="What just ran"', 1)[1].split("</aside>", 1)[0]
    card = text_of(box)
    m = json.loads((site / "run_manifest.json").read_text())
    rounds = len(json.loads((ROOT / "data" / "drand" / "quicknet.json").read_text())["rounds"])
    assert "Quick: 60 synthetic people, 2 years" in card and "92 s" in card
    assert f"{rounds} real drand rounds, read from data/drand" in card
    assert "Network during the run None. The first setup installs Python packages with pip." in card
    assert (m["git"]["commit"] or "not a git checkout")[:7] in card
    n = m["rerun_check"]["cells_compared"]
    assert n > 1000 and f"Re-run check: {n:,} of {n:,} numbers identical to the committed quick results." in card
    line = text_of(box.split("<summary>", 1)[1].split("</summary>", 1)[0])
    assert line == (f"Ran {site_builder.ran_where()} in 92 s, synthetic data only, {n:,} of {n:,} numbers identical to the "
                    f"committed results. What just ran")
    assert box.startswith('><details id="ran-details"><summary>') and box.count("<details") == 1
    assert "python3 run.py --full</code></div></div></details>" in box
    assert text_of(box.split("</summary>", 1)[1]).startswith("python3 run.py Profile Quick: 60 synthetic people, 2 years")
    rest = page.replace(html.escape(site_builder.verify_command(ctx)), "")
    assert str(ROOT) not in page and str(site) not in rest and str(Path.home()) not in rest


def test_without_a_run_the_page_says_so(site_builder, tmp_path, small_data):
    ctx = site_builder.load_context(tmp_path / "nothing-here")
    page = site_builder.render(ctx, small_data)
    assert "No run: this page was built from the committed results only" in page
    assert "Nothing ran on this machine: the page shows the committed results." in page and "Ran on " not in page
    assert all("no run" in text_of(row) for row in rows_of(page))
    assert ">no run<" in page
    assert "The seal, checked on the committed run" in page and "This page was built without a run" in page


def test_the_cards_quote_the_call_and_answer_with_numbers_from_the_results(site_builder, quick_page):
    _, ctx, page = quick_page
    section = page.split('id="view-means"', 1)[1].split('id="view-story"', 1)[0]
    for quote in ("what your privacy claim protects", "against whom", "what it means for one person over a lifetime",
                  "its cost in usefulness", "allow verification by the person the data are about",
                  "encryption or secure computation presented as a privacy guarantee"):
        assert f"“{quote}”" in section
    e1 = json.loads((ROOT / "results" / "reproduce" / "e1_validity.json").read_text())["package_profile"]
    e2 = json.loads((ROOT / "results" / "reproduce" / "e2_frontier.json").read_text())["package_profile"]["power"]
    e5 = json.loads((ROOT / "results" / "reproduce" / "e5_crowd.json").read_text())["package_profile"]["crowd"]
    f = site_builder.facts(ctx)
    assert f["nudge_rms"] == pytest.approx(e1["distortion"]["twolayer"]["realised_mse"] ** 0.5)
    assert f["within_sd"] == e1["population"]["within_sd_median"]
    text = text_of(section)
    assert f"{f['nudge_rms']:.2f} bpm typical size of the nudge" in text
    assert f"Ordinary day-to-day change {f['within_sd']:.2f}" in text
    assert f"{e1['distortion']['twolayer']['sd_28day_mean_shift']:.2f} bpm typical shift of the 28-day mean" in text
    assert f"{100 * e1['distortion']['twolayer']['frac_days_changed']:.0f}% of days changed at all" in text
    assert cl.number_text(e2["D=0.5|cheat_same|twolayer|public"]["by_1825d"], "share") + " caught using today's value" in text
    assert f"in a median of {e5['cheat_same|group20']['median_day']} days" in text
    assert "watch's own error" not in text.lower() and "4 to 5" not in text


def test_the_heading_of_the_cost_card_follows_the_numbers(site_builder, tmp_path):
    results = tmp_path / "results"
    shutil.copytree(ROOT / "results" / "reproduce", results / "reproduce")
    ctx = site_builder.load_context(None, results=results)
    assert "Smaller than an ordinary day-to-day change" in site_builder.cost_card(ctx)
    path = results / "reproduce" / "e1_validity.json"
    doc = json.loads(path.read_text())
    doc["package_profile"]["population"]["within_sd_median"] = 0.5
    path.write_text(json.dumps(doc))
    card = site_builder.cost_card(site_builder.load_context(None, results=results))
    assert "Smaller than" not in card and '<h2 id="q4">The cost in usefulness</h2>' in card
    real = site_builder.cost_card(ctx, {"nudge_rms": 0.71, "within_sd": 3.4, "n": 14})
    assert "Nudge, PMData participants" in real and "For the 14 real PMData participants" in real


def test_sources_are_named_once_per_card_or_section(quick_page):
    _, _, page = quick_page
    main = page.split('<main id="main">')[1].split("</main>")[0]
    badges = re.findall(r'<span class="src">([^<]+)</span>', main)
    assert set(badges) == {"committed results", "quick profile", "this run"}
    assert 4 <= len(badges) <= 14
    assert len(re.findall(r'<span class="src">', seal_of(page))) == 6
    means = main.split('id="view-means"', 1)[1].split('id="view-story"', 1)[0]
    assert means.count('class="src"') == 3 and means.count('class="qcard"') == 4
    assert not re.search(r"<b[^>]*>[^<]*</b>\s*<span class=\"src\">", main)


def seal_of(page: str) -> str:
    return page.split('id="view-seal"', 1)[1].split('id="view-reproduce"', 1)[0]


def proto_file(site: Path, name: str) -> dict:
    return json.loads((site / "run" / "proto" / name).read_text())


def spoiled_page(site_builder, run, small_data, folder: Path, name: str, change):
    site = make_site(run, folder)
    path = site / "run" / "proto" / name
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))
    return site_builder.render(site_builder.load_context(site), small_data)


def test_the_seal_section_has_its_parts_in_the_order_of_the_mock_up(site_builder, quick_page):
    _, _, page = quick_page
    section = seal_of(page)
    marks = ['id="seal-counters"', 'id="day-h"', 'id="tamper-h"', 'id="rules-h"', 'id="seal-a2"', 'id="packet-h"',
             'id="packet-check"', 'id="seal-equality"', 'id="seal-verify"']
    places = [section.index(m) for m in marks]
    assert places == sorted(places) and all(section.count(m) == 1 for m in marks)
    text = text_of(section)
    assert "The seal, checked on this run" in text and "just ran this for 60 days as three programs" in text
    assert "Not part of the run yet" not in text and "No prototype run" not in text
    for card in re.findall(r'<section class="panel-card[^>]*>(.*?)</section>', section, flags=re.S):
        assert 'class="src"' in card or "In the packet: anyone can recompute" in card, text_of(card)[:60]
    assert site_builder.PROTOTYPE_LABEL in text and "not constant time" in text


def test_the_four_counters_are_counted_by_the_run(site_builder, run, small_data, quick_page, tmp_path):
    site, _, page = quick_page
    counters = re.findall(r'<div class="sstat"><b class="num">([^<]*)</b><span>([^<]*)</span></div>', seal_of(page))
    verdict, tamper = proto_file(site, "verify.json"), proto_file(site, "tamper.json")
    checked = verdict["checked"]
    assert counters == [
        (f"{checked['beacon_rounds']['verified']} / {checked['beacon_rounds']['of']}", "drand rounds verified"),
        (f"{checked['vrf_proofs']['verified']} / {checked['vrf_proofs']['of']}", "VRF proofs verified"),
        (f"{verdict['rules_of_validity']['hold']} / {verdict['rules_of_validity']['of']}", "rules of validity hold"),
        (f"{tamper['refused_as_specified']} / {tamper['of']}", "altered copies refused as specified")]
    assert [c[0] for c in counters] == ["60 / 60", "60 / 60", "10 / 10", "5 / 5"]
    assert "11 / 11" not in page

    def accept_one(doc):
        doc["copies"][3].update(refused=False, as_specified=False, rules=[], violations=[], e_value=0.4)
        doc["refused_as_specified"], doc["refused"] = 4, 4
    spoiled = seal_of(spoiled_page(site_builder, run, small_data, tmp_path / "a", "tamper.json", accept_one))
    assert '<b class="num">4 / 5</b>' in spoiled and "Five ways to cheat: 4 of 5 refused as specified" in text_of(spoiled)
    assert "all refused" not in text_of(spoiled)
    row = spoiled.split('data-copy="edited_score"', 1)[1].split('data-copy="small_order_key"', 1)[0]
    assert "pill not" in row and "Accepted" in text_of(row) and "the verifier named no violation" in text_of(row)

    def break_a_rule(doc):
        doc["rules"][9].update(status="broken", violations=1)
        doc["rules_of_validity"]["hold"] = 9
        doc["checked"]["beacon_rounds"]["verified"] = 59
    spoiled = seal_of(spoiled_page(site_builder, run, small_data, tmp_path / "b", "verify.json", break_a_rule))
    assert '<b class="num">9 / 10</b>' in spoiled and '<b class="num">59 / 60</b>' in spoiled
    rule = spoiled.split('data-rule="R10"', 1)[1].split('data-rule="R11"', 1)[0]
    assert 'class="st out"' in rule and "Broken" in text_of(rule) and "Holds" not in text_of(rule)


def test_one_day_is_shown_in_six_steps_with_the_lock_between_steps_2_and_3(site_builder, quick_page):
    from healthtwin.protocol import drand, receipts as rc
    import datetime
    site, ctx, page = quick_page
    section = seal_of(page)
    card = section.split('id="day-h"', 1)[1].split("</section>", 1)[0]
    packet, record, timings = (proto_file(site, n) for n in ("packet.json", "on_device_record.json", "timings.json"))
    warmup = packet["params"]["warmup_days"]
    nudges = record["nudge"][warmup:warmup + packet["params"]["audit_days"]]
    first = next(k for k, value in enumerate(nudges) if value != 0)
    assert site_builder.example_day(nudges) == first == 1 and nudges[:2] == [0, -1]
    assert site_builder.example_day([0, 0, 0]) == 0 and site_builder.example_day([0, 0, 2, -1]) == 2
    A0, day = warmup + first, packet["days"][first]
    assert day["day"] == A0
    when = datetime.datetime.fromtimestamp(drand.QUICKNET.time_of(day["round"]), datetime.timezone.utc)
    assert (when.year, when.month, when.day) == (2024, 11, 8)
    line = re.search(r'<p class="sub2" id="day-line">(.*?)</p>', card).group(1)
    assert line == ("Audit day 2 of a synthetic person, the first day with a non-zero nudge; the drand round is real and "
                    "was published on 8 November 2024.")
    order = re.findall(r'<li(?: class="(lock|last)")?(?: id="lock-moment")?(?: data-step="(\d)")?>', card)
    assert [step or kind for kind, step in order] == ["1", "2", "lock", "3", "4", "5", "6"]
    text = text_of(card)
    assert "The lock moment. The data can no longer change, and the nudge is not yet known." in text
    steps, sleep, score = packet["declared"]["steps"][A0], packet["declared"]["sleep"][A0], packet["outputs"][A0]
    true, sent, nudge = (record[k][A0] for k in ("true_heart_rate", "sent_heart_rate", "nudge"))
    assert sent == true + nudge
    shown = f"{'+' if nudge > 0 else '−'}{abs(nudge):.0f}" if nudge else "0"
    assert f"{steps:,.0f} steps, {sleep:,.0f} minutes of sleep." in text
    assert f"“I have this data, and round {day['round']:,} is not out yet.”" in text
    assert f"Round {day['round']:,} appears at 00:00:00 UTC." in text
    assert (f"today's nudge is {shown} ." if nudge else "today's nudge is 0 , so the value goes out unchanged.") in text
    assert f"The watch read {true:g} ; the insurer receives {sent:g} ." in text
    assert f"Score {'−' if score < 0 else ''}{abs(score):.2f}, signed as computed from inputs received before the round." in text
    assert re.findall(r'<b class="nudge num">([^<]*)</b>', card) == [shown, f"{sent:g}"]
    digest = rc.declared_digest(A0, steps, sleep)
    assert f"{len(rc.receipt_message_v2(A0, day['round'], digest))}-byte message, Ed25519 signature of 64 bytes" in text
    assert f"{len(rc.cutoff_message_v2(A0, day['round'], score, True))}-byte message, Ed25519 signature of 64 bytes" in text
    t = timings["timings"]
    assert f"verification: {t['2 beacon: verify the BLS signature']['median_ms']:.0f} ms" in text
    assert f"VRF {t['3 trace: VRF proof']['median_ms']:.1f} ms, dice to nudge {t['3 trace: dither']['median_ms']:.1f} ms" in text
    assert "Times are medians over the 60 audit days" in text and "they are not in the packet" in text
    assert site_builder.seal_day(site_builder.load_seal(ctx))["true"] == true


def test_the_altered_copies_are_shown_with_the_rules_that_were_specified_before(site_builder, quick_page):
    import tomllib
    site, _, page = quick_page
    section = seal_of(page)
    card = section.split('id="tamper-h"', 1)[1].split("</section>", 1)[0]
    doc = proto_file(site, "tamper.json")
    spec = tomllib.loads((ROOT / "configs" / "tamper.toml").read_text())
    text = text_of(card)
    assert "Five ways to cheat, all refused" in text and "on audit day 30 of 60" in text
    assert "its day 57 is audit day 30" in text
    assert re.findall(r'data-copy="(\w+)"', card) == [c["id"] for c in spec["copy"]] == [r["id"] for r in doc["copies"]]
    for row, c in zip(doc["copies"], spec["copy"]):
        shown = card.split(f'data-copy="{row["id"]}"', 1)[1].split('<div class="trow"', 1)[0]
        assert c["title"] in text_of(shown) and "pill met" in shown
        assert f"Refused: {', '.join(c['rules'])}" in text_of(shown)
        assert row["rules"] == c["rules"] and row["violations"][0] in text_of(shown)
        assert (f"{c['attack_id']} of claim 5" in text_of(shown)) is bool(c["attack_id"])
    assert [r["attack_id"] for r in doc["copies"]] == ["", "A1", "A4", "", "A1"]
    assert '<span class="kind">Pre-specified</span>' in card and 'href="../configs/tamper.toml"' in card
    assert spec["meta"]["page_note"] == ("Expected by construction: the verifier's unit tests already cover alterations of "
                                         "these kinds. This check repeats them on the packet of this run.")
    assert spec["meta"]["page_note"] in text
    change = doc["copies"][3]["changes"][0]
    assert f"score {'−' if change['before'] < 0 else ''}{abs(change['before']):.2f} changed to" in text
    assert "An unaltered copy went the same way and is valid, with the same public vault (0.769)." in text
    assert "Claim 5 measures A1 and A4" in text and "Here the same two void the packet of this run." in text


def test_the_rules_show_ten_that_hold_and_one_duty(site_builder, quick_page):
    from healthtwin.protocol import rules
    site, ctx, page = quick_page
    section = seal_of(page)
    card = section.split('id="rules-h"', 1)[1].split("</section>", 1)[0]
    shown = re.findall(r'data-rule="(R\d+)"', card)
    assert shown == [r for r, *_ in rules.RULES_V2] and len(shown) == 11
    verdict = proto_file(site, "verify.json")
    for row in verdict["rules"]:
        cell = text_of(card.split(f'data-rule="{row["rule"]}"', 1)[1].split('<div class="rule"', 1)[0].split('</div><p', 1)[0])
        assert row["name"] in cell and f"Closes: {row['closes']}" in cell
        if row["rule"] == "R9":
            assert "Duty: no early release recorded" in cell and "Holds" not in cell
        else:
            assert cell.endswith("Holds")
    text = text_of(card)
    assert text.count(" Holds") == 10 and "Pass" not in text
    assert "Result of healthtwin verify on this run's packet" in text
    assert "The packet is valid: 60 audit days, public vault (e-value) 0.769 on the last day; the alarm is at 20." in text
    assert "R9 is a duty of the twin and the verifier that no packet can prove." in text
    e3 = json.loads((ROOT / "results" / "reproduce" / "e3_framing.json").read_text())["package_profile"]["attacks"]
    a2 = text_of(re.search(r'<p class="sub2" id="seal-a2"[^>]*>(.*?)</p>', card, flags=re.S).group(1))
    for key in ("A2_tier_mimic|public", "A2_sleep_mimic|public", "A2_tier_mimic|private", "A2_sleep_mimic|private"):
        assert cl.number_text(e3[key]["by_1825d"], "share") in a2, key
    assert "2.61% and 4.53% of 728 people" in a2 and "within the bound of 6.62%" in a2 and "29.1%" in a2
    assert "One route stays open and is reported, not hidden: A2" in a2
    assert a2.endswith("That is why private evidence is never used publicly.")
    block = card.split('id="seal-full"', 1)[1]
    assert block.count('<span class="src">committed results</span>') == 1 and 'id="seal-context"' in block


def test_what_the_packet_holds_is_listed_and_what_it_lacks_was_checked(site_builder, run, small_data, quick_page, tmp_path):
    from healthtwin.proto import contents
    site, _, page = quick_page
    section = seal_of(page)
    part = section.split('id="packet-h"', 1)[1].split('id="seal-equality"', 1)[0]
    inside, outside = (text_of(x) for x in part.split("</section>")[:2])
    for line, _ in contents.IN_THE_PACKET:
        assert line in inside
    for line, _ in contents.NOT_IN_THE_PACKET:
        assert line in outside and line not in inside
    assert "Not in the packet: this run checked it" in outside and "this run" in outside
    doc = proto_file(site, "contents.json")
    assert doc["nothing_of_the_record_is_in_the_packet"] is True
    assert (f"The run compared all {doc['series_of_numbers_in_the_packet']} series of numbers in the packet with the twin’s "
            f"own record: none of them is one of these three.") in outside
    source = " ".join((ROOT / "docs" / "protocol.md").read_text(encoding="utf-8").split())
    assert ("**the proof of a day gives away the innovations of that day.** Whoever holds the proofs up to some day "
            "knows the dither up to that day.") in source
    assert ("The proofs give away the innovations (the dice) of their days, so whoever holds the packet can recompute the "
            "nudge; that is why the heart rate that was sent is left out.") in outside
    assert f"the committed filter value, {doc['committed_filter_value']:.3f} for this person" in outside
    assert "says nothing about its level" in outside and "open point of the design" in outside

    def plant(doc):
        doc.update(nothing_of_the_record_is_in_the_packet=False,
                   found=[{"series": "sent_heart_rate", "part": "the audit days", "in_the_packet_at": "public.extra"}])
    spoiled = text_of(seal_of(spoiled_page(site_builder, run, small_data, tmp_path / "c", "contents.json", plant)))
    assert "FOUND in the packet: sent_heart_rate at public.extra" in spoiled and "none of them is one of these three" not in spoiled


def test_the_comparison_with_the_experiment_code_is_shown_with_its_numbers(site_builder, run, small_data, quick_page, tmp_path):
    site, _, page = quick_page
    doc = proto_file(site, "equality.json")
    days = " and ".join(str(r["audit_days"]) for r in doc["runs"])
    strip = text_of(seal_of(page).split('id="seal-equality"', 1)[1].split('id="seal-verify"', 1)[0])
    assert (f"Over {days} audit days {doc['numbers_compared']:,} numbers were compared as floating-point numbers: "
            f"all equal. This is claim 8 .") in strip
    assert site_builder.SAME_MACHINE in strip and not re.search(r"\d", site_builder.SAME_MACHINE)
    assert site_builder.SAME_MACHINE.endswith("the re-run check of each run reports how much.")
    assert site_builder.SAME_MACHINE in " ".join((ROOT / "docs" / "prototype.md").read_text(encoding="utf-8").split())
    rc = json.loads((site / "run_manifest.json").read_text())["rerun_check"]["prototype_files"]
    assert rc["cells_differ"] == 0 and rc["cells_compared"] > 2000
    same = f"Re-run check of this run: {rc['cells_compared']:,} of {rc['cells_compared']:,} numbers in the prototype files are identical to the committed ones."
    assert same + " this run" in strip

    def other_machine(folder, differ, gap):
        other = make_site(run, folder)
        m = json.loads((other / "run_manifest.json").read_text())
        m["rerun_check"]["prototype_files"].update(cells_differ=differ, largest_difference=gap)
        (other / "run_manifest.json").write_text(json.dumps(m))
        page = site_builder.render(site_builder.load_context(other), small_data)
        return text_of(seal_of(page).split('id="seal-rerun"', 1)[1].split("</span>", 1)[0].split(">", 1)[1])

    n = rc["cells_compared"]
    assert other_machine(tmp_path / "linux", 156, 2.42e-14) == (
        f"Re-run check of this run: {n - 156:,} of {n:,} numbers in the prototype files are identical to the committed "
        "ones; 156 differ, by at most 2.42e-14.")
    assert other_machine(tmp_path / "text", 1, None).endswith("ones; 1 differ.")
    bare = seal_of(site_builder.render(site_builder.load_context(None), small_data))
    assert '<span id="seal-rerun"></span>' in bare and "Re-run check of this run" not in bare

    def differ(doc):
        doc.update(all_equal=False, numbers_differing=3)
    spoiled = text_of(seal_of(spoiled_page(site_builder, run, small_data, tmp_path / "d", "equality.json", differ)))
    assert "numbers were compared as floating-point numbers: 3 differ." in spoiled


def test_a_page_without_a_run_shows_the_committed_run_and_says_so(site_builder, small_data, tmp_path):
    ctx = site_builder.load_context(None)
    section = seal_of(site_builder.render(ctx, small_data))
    text = text_of(section)
    assert "The seal, checked on the committed run" in text and "This page was built without a run" in text
    assert "just ran" not in text and ">this run<" not in section
    assert section.count(">committed results<") >= 6
    assert '<b class="num">60 / 60</b>' in section and '<b class="num">5 / 5</b>' in section
    assert "Result of healthtwin verify on the committed packet" in text
    assert "Not in the packet: checked on the committed run" in text
    assert site_builder.verify_command(ctx).endswith("healthtwin verify results/proto/packet.json")
    assert (ROOT / "results" / "proto" / "packet.json").is_file()
    assert "published on 8 November 2024" in text and "The watch read 67 ; the insurer receives 66 ." in text
    assert "Audit day 2 of a synthetic person, the first day with a non-zero nudge" in text
    assert "this run" not in text.lower() and "The run " not in text
    assert "This check repeats them on the committed 60-day packet." in text
    assert "Here the same two void the committed 60-day packet." in text
    assert "The insurer in the committed run cheats" in text and "The committed run compared all 15 series" in text
    assert "Times are medians over the 60 audit days of the committed run" in text
    whole = text_of(site_builder.render(ctx, small_data).split('id="view-claims"', 1)[1].split('id="view-means"', 1)[0])
    assert "how the committed full run did" in whole and "the manifest of this run" not in whole
    results = tmp_path / "results"
    shutil.copytree(ROOT / "results" / "reproduce", results / "reproduce")
    empty = text_of(seal_of(site_builder.render(site_builder.load_context(None, results=results), small_data)))
    assert "No prototype run to show" in empty and "60 / 60" not in empty and "Holds" not in empty


def test_a_page_of_a_run_speaks_of_this_run_and_its_packet(quick_page):
    _, _, page = quick_page
    text = text_of(seal_of(page))
    spec = tomllib.loads((ROOT / "configs" / "tamper.toml").read_text(encoding="utf-8"))
    assert spec["meta"]["page_note"].endswith("This check repeats them on the packet of this run.")
    assert spec["meta"]["page_note"] in text and "Here the same two void the packet of this run." in text
    assert "The run altered copies of its own evidence packet" in text and "committed 60-day packet" not in text
    assert "The insurer in this run cheats" in text


def test_the_time_of_the_full_run_is_the_measured_one_everywhere(site_builder, run, quick_page):
    _, _, page = quick_page
    said = "about 20 minutes on a 10-core laptop; longer with fewer cores"
    assert site_builder.FULL_RUN_TIME == run.FULL_RUN_TIME == said
    assert text_of(page).count(said) == 2
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert f"`python3 run.py --full` ({said})" in readme
    for path in ("README.md", "run.py", "scripts/build_site.py"):
        assert "10 to 30 minutes" not in (ROOT / path).read_text(encoding="utf-8"), path
    assert "about 4 minutes" in [c[2] for c in site_builder.COMMANDS if c[0] == "make test"]


def test_a_run_whose_prototype_files_are_incomplete_falls_back_to_the_committed_run(site_builder, run, small_data, tmp_path):
    site = make_site(run, tmp_path / "site")
    (site / "run" / "proto" / "tamper.json").unlink()
    section = seal_of(site_builder.render(site_builder.load_context(site), small_data))
    assert "The seal, checked on the committed run" in text_of(section) and ">this run<" not in section


def test_reproduce_lists_commands_data_checksums_manifest_and_the_limits_of_the_readme(site_builder, quick_page):
    site, _, page = quick_page
    section = page.split('id="view-reproduce"', 1)[1].split("</main>", 1)[0]
    for command in ("python3 run.py", "python3 run.py --full", "python3 run.py --page-only", "python3 run.py --real",
                    "python3 run.py --strict", "make test"):
        assert f"<code>{command}</code>" in section
    for name, _ in site_builder.DATA_FILES:
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() in section and name in section
    m = json.loads((site / "run_manifest.json").read_text())
    text = text_of(section)
    assert m["versions"]["numpy"] in text and "sim.seed = 20261115" in text and m["started_utc"] in text
    assert 'href="run_manifest.json"' in section and 'href="run_log.txt"' in section
    assert "Packages the versions pinned in constraints.txt" in text
    assert site_builder.packages_row({}) == []
    other = {"packages": {"constraints": "constraints.txt", "as_pinned": False,
                          "differ": {"numpy": {"installed": "2.3.0", "pinned": "2.4.6"}}}}
    assert site_builder.packages_row(other) == [("Packages", "not all as pinned in constraints.txt: numpy 2.3.0 (pinned: 2.4.6)")]
    assert "tamper check 12.2 s" in text and "not part of the run yet" not in text and "experiments 33.9 s" in text
    limits = site_builder.readme_limits()
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert len(limits) >= 2 and all(p in readme for p in limits)
    for p in limits:
        assert text_of(site_builder.plain(p)) in text
    assert "SIL Open Font License 1.1" in text and "Apache-2.0" in text and "CC BY 4.0" in text


def links_of(page: str) -> list[str]:
    markup = re.sub(r"<script\b.*?</script>", "", page, flags=re.S)
    found = re.findall(r"""\b(?:href|src)=["']([^"']*)["']""", markup)
    return sorted({link for link in found if not link.startswith("#")})


def uploaded_paths(workflow: Path) -> list[str]:
    lines = workflow.read_text(encoding="utf-8").splitlines()
    start = next(k for k, line in enumerate(lines) if "actions/upload-artifact@" in line)
    at = next(k for k in range(start, len(lines)) if lines[k].strip() == "path: |")
    indent = len(lines[at]) - len(lines[at].lstrip())
    paths = []
    for line in lines[at + 1:]:
        if not line.strip() or len(line) - len(line.lstrip()) <= indent:
            break
        paths.append(line.strip())
    return paths


def test_every_relative_link_of_the_page_goes_to_a_file_that_exists(quick_page):
    site, _, page = quick_page
    links = links_of(page)
    assert links == ["../configs/claims.toml", "../configs/tamper.toml", "run_log.txt", "run_manifest.json"]
    for link in links:
        assert not re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:|/", link), f"{link} is not a relative link"
        where = Path(os.path.normpath(Path("site") / link))
        if where.parts[0] == "site":
            assert (site / where.relative_to("site")).is_file(), link
        else:
            assert (ROOT / where).is_file(), link
            tracked = subprocess.run(["git", "ls-files", "--error-unmatch", where.as_posix()], cwd=ROOT, capture_output=True)
            if (ROOT / ".git").exists():
                assert tracked.returncode == 0, f"{link} leads to a file that is not committed"


def test_the_artifact_of_ci_holds_every_file_the_page_links_to(quick_page, tmp_path):
    site, _, page = quick_page
    paths = uploaded_paths(ROOT / ".github" / "workflows" / "ci.yml")
    assert paths[0] == "site/" and "configs/claims.toml" in paths and "configs/tamper.toml" in paths
    assert all(not p.startswith(("/", "..", "~")) and "*" not in p for p in paths)
    unpacked = tmp_path / "unpacked"
    shutil.copytree(site, unpacked / "site")
    (unpacked / "site" / "index.html").write_text(page, encoding="utf-8")
    for p in paths[1:]:
        assert (ROOT / p).is_file(), p
        (unpacked / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / p, unpacked / p)
    for link in links_of(page):
        assert (unpacked / "site" / link).resolve().is_file(), f"{link} is not in the artifact"
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = text.split("\n  page:\n", 1)[1]
    assert "run: python run.py --no-open --strict" in job
    keep = job.split("- name: Keep the page", 1)[1]
    assert "if: always()" in keep and "name: healthtwin-page" in keep
    assert "pip install" not in job


def test_the_glossary_explains_the_words_the_page_uses(site_builder, quick_page):
    _, ctx, page = quick_page
    terms = dict(site_builder.glossary_terms(ctx))
    for term in ("Nudge (dither)", "Vault (e-value)", "Public vault", "Private vault", "Surprise", "Sealed protocol",
                 "Receipt", "Cut-off statement", "drand round", "VRF proof", "A0 to A5b", "Design target", "SE"):
        assert term in terms and f"<dt>{term}</dt>" in page
    glossary = " ".join(list(terms) + list(terms.values())).lower()
    visible = text_of(page.split('<main id="main">')[1].split("</main>")[0]).lower()
    for jargon in ("nudge", "dither", "vault", "e-value", "drand", "twin", "evidence packet", "standard error",
                   "sealed protocol", "design target"):
        if jargon in visible:
            assert jargon in glossary, jargon
    f = site_builder.facts(ctx)
    assert f"Typical size {f['nudge_rms']:.2f} bpm" in terms["Nudge (dither)"] and f"±{f['max_abs']}" in terms["Nudge (dither)"]
    assert "nudge (dither)" in visible and "vault (e-value)" in visible
    assert 'role="dialog"' in page and 'aria-modal="true"' in page and 'aria-controls="glossary"' in page


def test_a_page_with_real_data_says_that_it_must_not_be_passed_on(site_builder, quick_page, small_data):
    site, ctx, page = quick_page
    assert site_builder.REAL_NOTICE not in page and "Synthetic data only" in page and 'class="strip"' not in page
    real = site_builder.render(site_builder.load_context(site, real=True), small_data)
    assert real.count(site_builder.REAL_NOTICE) == 1 and 'class="strip" role="note"' in real
    assert "Synthetic data only" not in real and "real participants (PMData)" in real


def tokens(css: str, selector: str) -> dict:
    block = re.search(re.escape(selector) + r"\s*\{(.*?)\n\}", css, flags=re.S).group(1)
    return dict(re.findall(r"(--[\w-]+):\s*(#[0-9A-Fa-f]{6})", block))


def contrast(a: str, b: str) -> float:
    def luminance(colour):
        parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, bl = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in parts]
        return 0.2126 * r + 0.7152 * g + 0.0722 * bl
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("theme", (":root", ':root[data-theme="dark"]'))
def test_text_contrast_is_at_least_4_5_to_1(theme):
    css = (ROOT / "scripts" / "site_template.html").read_text().split("<style>")[1].split("</style>")[0]
    t = tokens(css, theme)
    pairs = [("--ink", "--page"), ("--ink", "--surface"), ("--ink", "--panel"), ("--ink", "--code"), ("--ink", "--met"),
             ("--ink2", "--surface"), ("--ink2", "--page"), ("--ink2", "--panel"), ("--ink2", "--code"),
             ("--muted", "--surface"), ("--muted", "--page"), ("--muted", "--panel"),
             ("--alarm", "--alarm-bg"), ("--alarm", "--surface"), ("--trace", "--surface"), ("--surface", "--ink")]
    for text, ground in pairs:
        assert contrast(t[text], t[ground]) >= 4.5, (theme, text, ground, round(contrast(t[text], t[ground]), 2))


def test_the_light_theme_has_the_colours_of_the_mock_up():
    css = (ROOT / "scripts" / "site_template.html").read_text().split("<style>")[1].split("</style>")[0]
    t = {k: v.upper() for k, v in tokens(css, ":root").items()}
    assert (t["--page"], t["--surface"], t["--ink"], t["--ink2"], t["--muted"]) == (
        "#F7F7F5", "#FFFFFF", "#14161B", "#3D424D", "#5E6470")
    assert (t["--border"], t["--panel"], t["--code"], t["--trace"], t["--alarm"], t["--alarm-bg"], t["--met"]) == (
        "#E3E5E8", "#EEF1F6", "#F1F2F4", "#2449C9", "#A3410E", "#FDF0E6", "#E6E9EE")
    assert 'data-theme="light"' in (ROOT / "scripts" / "site_template.html").read_text()


def test_blue_is_the_nudge_only_and_links_buttons_and_focus_are_ink():
    css = (ROOT / "scripts" / "site_template.html").read_text().split("<style>")[1].split("</style>")[0]
    assert "a { color: var(--ink); text-decoration: underline;" in css
    assert "button, select { background: var(--surface); border: 1px solid var(--ink);" in css
    assert ":focus-visible { outline: 2px solid var(--ink); outline-offset: 2px;" in css
    used = lambda token: sorted(" ".join(sel.split()) for sel in re.findall(r"([^{}]+)\{[^{}]*var\(--" + token + r"\)", css))
    assert used("trace") == sorted([".brand svg", ".big-nudge b", ".cmp .b i.nudge", ".h-lock", ".h-lockarc", ".h-chip",
                                    ".steps .detail b.nudge"])
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        if re.search(r"(^|[\s,])(a|button)([\s,.:\[]|$)|\.tabs|\.next|\.goto", " ".join(selector.split())):
            assert "--trace" not in body and "--alarm" not in body, selector


@pytest.fixture(scope="module")
def page_url(quick_page):
    site, _, page = quick_page
    (site / "index.html").write_text(page, encoding="utf-8")
    return (site / "index.html").as_uri()


@pytest.mark.parametrize("width,height", [(1280, 720), (1440, 900), (1920, 1080)])
def test_every_section_opens_without_a_request_and_without_scrolling_sideways(browser, screens, page_url, width, height):
    for view in ("claims", "means", "story", "explore", "seal", "reproduce"):
        assert browser.open(page_url + "#" + view, width, height).startswith("ok"), view
        assert not browser.errors
        assert screens.foreign_requests(browser.requests, page_url) == []
        assert all(r.startswith(("data:font/woff2;base64,", page_url)) for r in browser.requests), browser.requests
        shown = browser.evaluate("Array.from(document.querySelectorAll('main > section')).filter(s => !s.hidden).map(s => s.id).join()")
        assert shown == "view-" + view
        assert browser.evaluate("document.querySelector('#tabs a[aria-current]').dataset.view") == view
        assert browser.evaluate("document.documentElement.scrollWidth") <= width, (view, width)


@pytest.mark.parametrize("width,height", [(1280, 800), (1920, 1080)])
def test_the_seal_section_is_laid_out_as_the_mock_up_shows_it(browser, page_url, width, height):
    assert browser.open(page_url + "#seal", width, height).startswith("ok") and not browser.errors
    box = lambda selector: browser.evaluate(
        "(() => { const r = document.querySelector(%r).getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; })()" % selector)
    day, tamper = box("section[aria-labelledby=day-h]"), box("section[aria-labelledby=tamper-h]")
    assert day[2] <= tamper[0] and abs(day[1] - tamper[1]) < 2
    second, lock, third = box("li[data-step='2']"), box("#lock-moment"), box("li[data-step='3']")
    assert second[3] <= lock[1] + 1 and lock[3] <= third[1] + 1
    counters = browser.evaluate("Array.from(document.querySelectorAll('#seal-counters .sstat')).map(x => x.getBoundingClientRect().top).join()")
    assert len(set(counters.split(","))) == 1 and counters.count(",") == 3
    trace = browser.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--trace').trim()")
    colours = browser.evaluate(
        "(() => { const probe = document.createElement('span'); probe.style.color = %r; document.body.append(probe);"
        " const blue = getComputedStyle(probe).color; probe.remove();"
        " return Array.from(document.querySelectorAll('#view-seal *')).filter(x => getComputedStyle(x).color === blue)"
        ".map(x => x.className).join(); })()" % trace)
    assert colours == "nudge num,nudge num"
    assert browser.evaluate("document.querySelectorAll('#view-seal .rule').length") == 11
    assert browser.evaluate("document.documentElement.scrollWidth") <= width


def test_the_embedded_fonts_are_the_ones_drawn(browser, page_url):
    browser.open(page_url + "#claims", 1280, 720)
    assert browser.evaluate("document.fonts.check('15px Inter') && document.fonts.check('600 42px \"Space Grotesk\"')")
    assert browser.evaluate("getComputedStyle(document.querySelector('#h-claims')).fontFamily").startswith('"Space Grotesk"')
    assert browser.evaluate("getComputedStyle(document.body).fontFamily").startswith('Inter')
    assert "monospace" in browser.evaluate("getComputedStyle(document.querySelector('code')).fontFamily")
    assert browser.evaluate("getComputedStyle(document.querySelector('.claim .full')).fontVariantNumeric") == "tabular-nums"


def test_sections_can_be_reached_and_checks_opened_with_the_keyboard(browser, page_url):
    browser.open(page_url, 1280, 720)
    assert browser.evaluate("document.querySelector('main > section:not([hidden])').id") == "view-claims"
    focus = lambda: browser.evaluate("(document.activeElement.getAttribute('href') || document.activeElement.id || "
                                     "document.activeElement.textContent).trim()")
    tab = lambda: browser.key("Tab", "Tab", 9)
    tab(); assert focus() == "#claims"
    tab(); tab(); assert focus() == "#means"
    browser.key("Enter", "Enter", 13, "\r"); browser.wait(0.2)
    assert browser.evaluate("document.querySelector('main > section:not([hidden])').id") == "view-means"
    assert browser.evaluate("location.hash") == "#means"
    browser.open(page_url + "#claims", 1280, 720)
    row = "document.getElementById('claim-validity')"
    shown = "document.getElementById('checks-validity').checkVisibility()"
    assert browser.evaluate(row + ".open") is False and browser.evaluate(shown) is False
    for _ in range(10):
        tab()
    assert browser.evaluate("document.activeElement.parentNode.id") == "ran-details"
    browser.key("Enter", "Enter", 13, "\r"); browser.wait(0.1)
    assert browser.evaluate("document.getElementById('ran-details').open") is True
    browser.key("Enter", "Enter", 13, "\r"); browser.wait(0.1)
    assert browser.evaluate("document.getElementById('ran-details').open") is False
    tab()
    assert browser.evaluate("document.activeElement.parentNode.id") == "claim-validity"
    browser.key("Enter", "Enter", 13, "\r"); browser.wait(0.1)
    assert browser.evaluate(row + ".open") is True and browser.evaluate(shown) is True
    assert browser.evaluate("document.querySelectorAll('#checks-validity .check').length") == 3
    browser.key("Enter", "Enter", 13, "\r"); browser.wait(0.1)
    assert browser.evaluate(row + ".open") is False and browser.evaluate(shown) is False
    assert browser.open(page_url + "#claims&open=boundary", 1280, 720) == "ok"
    assert browser.evaluate("Array.from(document.querySelectorAll('details.claim[open]')).map(d => d.id).join()") == "claim-boundary"


@pytest.mark.parametrize("theme", ("light", "dark"))
def test_the_first_screen_shows_the_idea_the_nine_claims_and_their_verdicts(browser, page_url, theme):
    assert browser.open(page_url + "#claims&theme=" + theme, 1280, 800) == "ok" and not browser.errors
    bottoms = browser.evaluate("Array.from(document.querySelectorAll('#view-claims details.claim')).map(d => d.getBoundingClientRect().bottom)")
    assert len(bottoms) == 9 and bottoms == sorted(bottoms) and bottoms[-1] <= 800
    assert browser.evaluate("window.scrollY") == 0
    top = lambda selector: browser.evaluate("document.querySelector(%r).getBoundingClientRect().top" % selector)
    order = [top("#h-claims"), top("#idea"), top(".count"), top("#ran-details"), top("#claim-validity")]
    assert order == sorted(order) and order[0] > 0
    assert browser.evaluate("document.querySelectorAll('#view-claims details[open]').length") == 0
    assert browser.evaluate("document.querySelectorAll('#view-claims details.claim > summary .pill.met').length") == 9
    steps = browser.evaluate("Array.from(document.querySelectorAll('#idea .step')).map(s => s.getBoundingClientRect().top).join()")
    assert len(set(steps.split(","))) == 1 and steps.count(",") == 2
    assert browser.evaluate("document.documentElement.scrollWidth") <= 1280
    assert browser.evaluate("document.querySelector('#ran-details .body').checkVisibility()") is False
    assert browser.evaluate("document.querySelector('#ran-line').checkVisibility()") is True


def test_the_glossary_is_a_dialog_for_the_keyboard(browser, page_url):
    browser.open(page_url + "#means", 1280, 720)
    state = lambda: (browser.evaluate("document.getElementById('veil').hidden"),
                     browser.evaluate("document.getElementById('b-glossary').getAttribute('aria-expanded')"),
                     browser.evaluate("document.activeElement.id"))
    assert state()[:2] == (True, "false")
    browser.evaluate("document.getElementById('b-glossary').focus()")
    browser.key("Enter", "Enter", 13, "\r"); browser.wait(0.1)
    assert state() == (False, "true", "b-glossary-close")
    for _ in range(3):
        browser.key("Tab", "Tab", 9)
        assert browser.evaluate("document.getElementById('glossary').contains(document.activeElement)")
    browser.key("Escape", "Escape", 27); browser.wait(0.1)
    assert state() == (True, "false", "b-glossary")
    assert browser.evaluate("document.querySelectorAll('#glossary dt').length") >= 13
    assert browser.open(page_url + "#means&glossary", 1280, 720) == "ok"
    assert browser.evaluate("document.getElementById('veil').hidden") is False


def test_the_dark_theme_is_a_choice_and_light_is_the_start(browser, page_url):
    browser.open(page_url, 1280, 720)
    assert browser.evaluate("document.documentElement.dataset.theme") == "light"
    ground = lambda: browser.evaluate("getComputedStyle(document.body).backgroundColor")
    assert ground() == "rgb(247, 247, 245)"
    x, y = browser.centre("#b-theme"); browser.click(x, y); browser.wait(0.1)
    assert browser.evaluate("document.documentElement.dataset.theme") == "dark" and ground() != "rgb(247, 247, 245)"
    assert browser.evaluate("document.getElementById('b-theme').textContent") == "Light"
    assert browser.open(page_url + "#claims&theme=dark", 1280, 720) == "ok"
    assert browser.evaluate("document.documentElement.dataset.theme") == "dark"


def test_a_default_page_holds_no_series_of_a_real_participant(site_builder, quick_page, small_data, fake, monkeypatch):
    monkeypatch.setenv("HEALTHTWIN_REAL_DIR", str(fake.parent))
    monkeypatch.setattr(site_builder.pagedata.pmdata, "load_all",
                        lambda *a, **k: pytest.fail("a default build must not read the real data"))
    data = site_builder.page_data(None, real=False, synthea_size=(8, 300))
    assert data["persons"] and all(p["source"] == "synthea" for p in data["persons"])
    assert all(key.startswith("synthea:") for key in data["series"])
    assert data["rerand"] == {} and data["group"] == {} and data["story"]["redraws"] is None
    assert data["story"]["person"]["id"].startswith("synthea:")
    _, _, page = quick_page
    block = re.search(r'<script id="data" type="application/json">(.*?)</script>', page, flags=re.S).group(1)
    assert json.loads(block) == json.loads(json.dumps(small_data)) and '"pmdata:' not in block
    assert site_builder.real_cost(small_data) is None


def test_with_real_data_the_cost_card_compares_the_participants_too(site_builder, fake):
    import base64

    import numpy as np
    from healthtwin import pagedata
    data = pagedata.build(True, 1, pmdata_folder=fake, bootstrap_days=200, redraws=10, synthea_size=(8, 300))
    cost = site_builder.real_cost(data)
    ids = [p["id"] for p in data["persons"] if p["source"] == "pmdata"]
    assert cost["n"] == len(ids) >= 2
    spread, squares, days = [], 0.0, 0
    for pid in ids:
        rate = np.frombuffer(base64.b64decode(data["series"][pid + "|real"]["U"]), dtype="<i2")
        shift = np.frombuffer(base64.b64decode(data["series"][pid + "|real"]["combos"]["twolayer|0.5"]["shift"]), dtype="i1")
        spread.append(rate.std()); squares += float((shift.astype(float) ** 2).sum()); days += shift.size
    assert cost["within_sd"] == pytest.approx(float(np.median(spread))) and cost["nudge_rms"] == pytest.approx((squares / days) ** 0.5)
    page = site_builder.render(site_builder.load_context(None, real=True), data)
    assert f"For the {len(ids)} real PMData participants the nudge is {cost['nudge_rms']:.2f} bpm" in page
    assert page.count(site_builder.REAL_NOTICE) == 1 and '"pmdata:' in page


def test_the_story_data_are_kept_for_page_only(site_builder, run, tmp_path, monkeypatch):
    site = make_site(run, tmp_path / "site")
    calls = []
    real_build = site_builder.pagedata.build
    monkeypatch.setattr(site_builder.pagedata, "build", lambda *a, **k: calls.append(a) or real_build(*a, **k))
    first = site_builder.page_data(site, real=False, synthea_size=(8, 300))
    assert len(calls) == 1 and (site / "run" / "page_data.json").is_file()
    assert site_builder.page_data(site, real=False) == json.loads(json.dumps(first)) and len(calls) == 1
    monkeypatch.setattr(site_builder.pagedata, "build", lambda *a, **k: calls.append(a) or {"persons": []})
    site_builder.page_data(site, real=True)
    assert len(calls) == 2 and calls[-1][0] is True
    site_builder.page_data(tmp_path / "elsewhere", real=False)
    assert len(calls) == 3 and not (tmp_path / "elsewhere").exists()


def test_make_demo_builds_the_same_page_with_the_real_participants(site_builder, monkeypatch, tmp_path):
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    recipe = re.search(r"^demo:\n\t(.+)$", makefile, flags=re.M).group(1)
    assert recipe == "$(PY) scripts/build_site.py --site demo --real"
    for gone in ("scripts/build_demo.py", "scripts/demo_template.html"):
        assert not (ROOT / gone).exists(), gone
    seen = {}
    monkeypatch.setattr(site_builder.pmdata, "pmdata_dir", lambda: tmp_path)
    monkeypatch.setattr(site_builder, "page_data", lambda site, real: seen.update(real=real) or {"persons": []})
    monkeypatch.setattr(site_builder, "render", lambda ctx, data: seen.update(manifest=ctx.manifest, ctx_real=ctx.real) or "page")
    assert site_builder.main(["--site", str(tmp_path / "demo"), "--real"]) == 0
    assert seen == {"real": True, "manifest": None, "ctx_real": True}
    assert (tmp_path / "demo" / "index.html").read_text() == "page"


def test_the_story_keeps_its_scenes_and_timing_and_every_chart_has_a_caption(quick_page):
    _, _, page = quick_page
    assert 'const SCENES = ["setup", "nudge", "honest", "cheat", "why", "crowd", "tiers", "framing"];' in page
    assert "const STORY_SECONDS = 18;" in page
    for chart, caption in (("c-vault", "cap_vault"), ("c-hr", "cap_hr"), ("c-score", "cap_score"), ("c-group", "group_note")):
        assert re.search(rf'<svg id="{chart}"[^>]*></svg>\s*<p class="note" data-i18n="{caption}"></p>', page), chart
    assert re.search(r'cap_vault: "[^"]+\."', page) and '<p class="note" id="sc-note"></p>' in page


def test_the_story_and_explore_views_work_inside_the_page(browser, page_url):
    for width, height in ((1280, 600), (1280, 720), (1920, 1080)):
        boot = browser.open(page_url + "#selftest&open=d-table,d-e2,d-e3", width, height)
        assert re.fullmatch(r"ok selftest \d+", boot) and not browser.errors, (width, height, boot)
    assert browser.open(page_url + "#story", 1280, 720) == "ok"
    assert browser.evaluate("[state.view, state.scene, state.sday]") == ["story", 0, 0]
    assert browser.evaluate("document.getElementById('b-full').hidden") is False
    assert browser.evaluate("document.getElementById('sc-badge').textContent").startswith("Synthetic person")
    assert browser.evaluate("document.getElementById('b-next').getBoundingClientRect().bottom") <= 720
    browser.key("ArrowRight", "ArrowRight", 39); browser.wait(0.1)
    assert browser.evaluate("state.scene") == 1
    assert browser.open(page_url + "#claims", 1280, 720) == "ok"
    assert browser.evaluate("document.getElementById('b-full').hidden") is True
    browser.key("ArrowRight", "ArrowRight", 39)
    assert browser.evaluate("[state.view, state.scene]") == ["claims", 0]


def test_the_small_vault_of_the_seal_section_is_put_into_context(site_builder, quick_page):
    _, ctx, page = quick_page
    row = next(c for c in ctx.committed[1].checks if c.check.cells == ("D=0.5|cheat_same|twolayer|public",))
    median = next(i.value for i in row.items if i.stat == "median_day")
    e2 = json.loads((ROOT / "results" / "reproduce" / "e2_frontier.json").read_text())["package_profile"]["power"]
    assert median == e2["D=0.5|cheat_same|twolayer|public"]["median_day"] == site_builder.facts(ctx)["today_public_median"]
    text = text_of(seal_of(page))
    assert (f"The insurer in this run cheats, but 60 days are far too few for one person's public vault: its alarm takes "
            f"a median of {median:g} days. This section checks that the protocol runs and that anyone recomputes the same "
            f"value; detection is measured in the claims.") in text
    proto = dict(ctx.manifest["prototype"], audit_days=int(median) + 1)
    assert "too few" not in site_builder.seal_context(ctx, proto) and f"{median:g} days" in site_builder.seal_context(ctx, proto)


def test_the_verify_command_on_the_page_names_the_environment_and_runs(site_builder, run, quick_page):
    import os
    import shlex
    import subprocess
    site, ctx, page = quick_page
    command = site_builder.verify_command(ctx)
    recorded = json.loads((site / "run_manifest.json").read_text())["environment"]
    assert recorded == run.environment() and command.startswith(recorded["healthtwin"] + " verify ")
    assert command.endswith("packet.json")
    shown = [html.unescape(c) for c in re.findall(r"<code[^>]*>([^<]*healthtwin[^<]* verify [^<]*)</code>", page)]
    assert shown == [command, command]
    assert f"<code>{html.escape(command)}</code>" in page.split('id="view-reproduce"', 1)[1]
    done = subprocess.run(command.split() if os.name == "nt" else shlex.split(command), cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "all hold" in done.stdout and "0.7691" in done.stdout


def test_the_verify_command_of_a_default_run_and_on_windows(site_builder, run, tmp_path, monkeypatch):
    ctx = site_builder.load_context(ROOT / "site")
    for folder, windows, expected in ((".venv", False, ".venv/bin/healthtwin verify site/run/proto/packet.json"),
                                      (".venv.nosync", False, ".venv.nosync/bin/healthtwin verify site/run/proto/packet.json"),
                                      (".venv", True, ".venv\\Scripts\\healthtwin verify site/run/proto/packet.json")):
        ctx.manifest = {"environment": run.environment(ROOT / folder, windows), "profile": "quick"}
        ctx.site = ROOT / "site"
        assert site_builder.verify_command(ctx) == expected
    ctx.manifest = None
    monkeypatch.setattr(sys, "prefix", str(ROOT / ".venv"))
    assert site_builder.verify_command(ctx).endswith("healthtwin verify results/proto/packet.json")
    assert site_builder.healthtwin_command(ctx) in (".venv/bin/healthtwin", ".venv\\Scripts\\healthtwin")
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    assert site_builder.healthtwin_command(ctx) == "healthtwin"


def test_the_opened_rows_name_every_number_and_say_what_the_bound_is(quick_page):
    _, ctx, page = quick_page
    rows = rows_of(page)
    boundary, control = text_of(rows[2]), text_of(rows[5])
    assert "Public ≤ 5% + 2 SE; private ≥ 70% or ≥ 80% by kind of use" in boundary
    assert "which is 12.3% with 36 groups" in boundary and "here 12.3%" not in boundary
    reported = cl.value_text(ctx.committed[2].checks[7])
    assert reported.startswith("yesterday ") and " · 7-day mean " in reported and reported in boundary
    assert cl.value_text(ctx.own[2].checks[7]) in boundary and "(within 2 years)" in boundary
    for result in (ctx.committed[5], ctx.own[5]):
        cell = cl.headline_text(result)
        assert cell.startswith("today's value ") and " · 28-day mean " in cell
        assert cell[:1].upper() + cell[1:] in control
    for row in rows:
        for cell in re.findall(r'<span class="val num[^"]*">([^<]*)</span>|<span class="mine">[^:<]*: ([^<]*)</span>', row):
            text = html.unescape(cell[0] or cell[1])
            if " · " in text:
                assert all(re.search(r"[A-Za-z]", re.sub(r"\d[\d.,]*%?|\bdays\b", "", part)) for part in text.split(" · ")), text


def test_the_data_card_says_how_many_participants_are_used_and_why(site_builder, quick_page):
    _, _, page = quick_page
    use = site_builder.pmdata_use()
    record = (ROOT / "data" / "real_sources.md").read_text()
    assert use == {"all": 16, "used": 10, "too_short": 4, "listed": 14, "min_days": 80, "max_gap": 2}
    assert use["used"] + use["too_short"] == use["listed"] == record.count("\n| p")
    assert "Participants p12 and p13 have no resting heart rate file" in record
    text = text_of(page.split('id="view-reproduce"', 1)[1])
    assert ("It has 16 real participants, of whom 10 are used: 2 have no resting heart rate file, and 4 have fewer than "
            "80 days in their longest stretch with at most 2 missing days in a row.") in text
