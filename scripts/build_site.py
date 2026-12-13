from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import html
import json
import math
import os
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from healthtwin import claims as cl
from healthtwin import pagedata
from healthtwin.config import ConfigError
from healthtwin.proto import contents
from healthtwin.protocol import drand, receipts as rc
from healthtwin.real import pmdata

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).resolve().parent / "site_template.html"
FONT_DIR = ROOT / "fonts"
FONT_FACES = {"Inter-400.woff2": ("Inter", "400"), "Inter-500.woff2": ("Inter", "500"),
              "Inter-600.woff2": ("Inter", "600"), "SpaceGrotesk-500-700.woff2": ("Space Grotesk", "500 700")}
SECTIONS = (("claims", "Claims"), ("means", "What it means"), ("story", "Story"), ("explore", "Explore"),
            ("seal", "The seal"), ("reproduce", "Reproduce"))
KIND_NAMES = {"design target": "Design target", "pre-specified": "Pre-specified", "equality check": "Equality check"}
PROFILE_NAMES = {"quick": "quick profile", "reproduce": "full profile"}
OPEN_BY_DEFAULT: str | None = None
PROTOTYPE_LABEL = "Prototype. The cryptography here has not been independently audited."
REAL_NOTICE = ("This page contains the daily series of real participants (PMData, CC BY 4.0). "
               "Do not pass it on or publish it.")

CALL = {
    "protects": "what your privacy claim protects",
    "whom": "against whom",
    "lifetime": "what it means for one person over a lifetime",
    "cost": "its cost in usefulness",
    "verify": "allow verification by the person the data are about",
    "encryption": "encryption or secure computation presented as a privacy guarantee",
}

e = html.escape


def icon(name: str) -> str:
    paths = {
        "check": '<polyline points="20 6 9 17 4 12"></polyline>',
        "cross": '<line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line>',
        "info": '<circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></line>',
        "right": '<line x1="5" y1="12" x2="19" y2="12"></line><polyline points="12 5 19 12 12 19"></polyline>',
        "left": '<line x1="19" y1="12" x2="5" y2="12"></line><polyline points="12 19 5 12 12 5"></polyline>',
        "terminal": '<polyline points="4 17 10 11 4 5"></polyline><line x1="12" y1="19" x2="20" y2="19"></line>',
        "lock": '<rect x="5" y="11" width="14" height="10" rx="2"></rect><path d="M8 11V7a4 4 0 0 1 8 0v4"></path>',
        "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>',
        "down": '<polyline points="6 9 12 15 18 9"></polyline>',
    }
    return f'<svg class="ico" aria-hidden="true" viewBox="0 0 24 24">{paths[name]}</svg>'


def badge(text: str) -> str:
    return f'<span class="src">{e(text)}</span>'


def share(value: float) -> str:
    return cl.number_text(value, "share")


@dataclass
class Context:
    cf: cl.ClaimsFile
    manifest: dict | None
    real: bool
    site: Path | None
    own: list[cl.ClaimResult] | None
    committed: list[cl.ClaimResult]
    decisive: list[cl.ClaimResult]
    full: cl.Results
    results_root: Path = ROOT / "results"

    @property
    def profile(self) -> str | None:
        return self.manifest["profile"] if self.manifest else None

    @property
    def own_is_decisive(self) -> bool:
        return self.profile == self.cf.verdict_profile

    @property
    def full_source(self) -> str:
        return "this run" if self.own_is_decisive else "committed results"

    def read(self, name: str) -> dict:
        doc = self.full.read(name, self.cf.verdict_profile)
        if doc is None:
            raise SystemExit(f"the page needs results/{self.cf.verdict_profile}/{name}, which is missing")
        return doc


def load_context(site: Path | None, real: bool = False, claims_file: Path | None = None,
                 results: Path | None = None) -> Context:
    cf = cl.load(claims_file or ROOT / "configs" / "claims.toml")
    committed_root = cl.Results(results or ROOT / "results")
    committed = cl.evaluate(cf, committed_root, cf.verdict_profile)
    manifest = None
    if site is not None and (site / "run_manifest.json").is_file():
        manifest = json.loads((site / "run_manifest.json").read_text(encoding="utf-8"))
    own = full = None
    if manifest is not None:
        own_root = cl.Results(site / "run")
        own = cl.evaluate(cf, own_root, manifest["profile"])
        if manifest["profile"] == cf.verdict_profile:
            full = own_root
    decisive = own if full is not None else committed
    return Context(cf=cf, manifest=manifest, real=real, site=site, own=own, committed=committed,
                   decisive=decisive, full=full or committed_root, results_root=committed_root.root)


def facts(ctx: Context) -> dict:
    e1 = ctx.read("e1_validity.json")["package_profile"]
    e2 = ctx.read("e2_frontier.json")["package_profile"]
    e3 = ctx.read("e3_framing.json")["package_profile"]["attacks"]
    e5 = ctx.read("e5_crowd.json")["package_profile"]
    m = ctx.cf.meta
    design, budget = m["main_design"], m["main_budget_bpm2"]
    last = f"by_{e2['setup']['horizons'][-1]}d"
    cell = lambda kind, tier: e2["power"][f"D={budget}|{kind}|{design}|{tier}"]
    dist = e1["distortion"][design]
    past = [cell(k, "private")[last] for k in ("cheat_lag1", "cheat_mean7", "cheat_mean28")]
    return {
        "n_persons": e1["setup"]["n_persons"], "years": round(e1["setup"]["audit_days"] / 365),
        "alpha": ctx.cf.alpha, "threshold": round(1 / ctx.cf.alpha),
        "nudge_rms": math.sqrt(dist["realised_mse"]), "days_changed": dist["frac_days_changed"],
        "max_abs": dist["max_abs"], "mean28_shift": dist["sd_28day_mean_shift"],
        "within_sd": e1["population"]["within_sd_median"],
        "today_public": cell("cheat_same", "public")[last], "past_private": (min(past), max(past)),
        "today_public_median": cell("cheat_same", "public")["median_day"],
        "a1": e3["A1_naive_timing|public"][last], "a3": (e3["A3_no_cutoff|public"][last], e3["A3_with_cutoff|public"][last]),
        "a2_public": e3["A2_tier_mimic|public"][last], "a2_private": e3["A2_tier_mimic|private"][last],
        "a2_public_sleep": e3["A2_sleep_mimic|public"][last], "a2_private_sleep": e3["A2_sleep_mimic|private"][last],
        "group": 20, "group_days": e5["crowd"]["cheat_same|group20"]["median_day"],
    }


def font_css() -> str:
    rules = []
    for name, (family, weight) in FONT_FACES.items():
        data = base64.b64encode((FONT_DIR / name).read_bytes()).decode("ascii")
        rules.append(f'@font-face {{ font-family: "{family}"; font-style: normal; font-weight: {weight}; '
                     f'font-display: block; src: url(data:font/woff2;base64,{data}) format("woff2"); }}')
    return "\n".join(rules)


def verdict_pill(ctx: Context, result: cl.ClaimResult) -> str:
    word = cl.verdict(ctx.cf, result)
    if word is None:
        return '<span class="pill pending">Result pending</span>'
    good = word in (ctx.cf.meta["verdict_met"], ctx.cf.meta["verdict_identical"])
    return f'<span class="pill {"met" if good else "not"}">{icon("check" if good else "cross")}{e(word)}</span>'


def tally(ctx: Context) -> tuple[int, int, int]:
    words = [cl.verdict(ctx.cf, r) for r in ctx.decisive]
    good = (ctx.cf.meta["verdict_met"], ctx.cf.meta["verdict_identical"])
    return sum(w in good for w in words), sum(w is not None for w in words), sum(w is None for w in words)


def tally_text(ctx: Context) -> tuple[str, str]:
    met, with_result, pending = tally(ctx)
    where = "this run" if ctx.own_is_decisive else "the committed full run"
    if pending:
        return (f"{met} of {with_result}", f"claims with a result meet their target in {where} · {pending} pending")
    return f"{met} of {with_result}", f"claims meet their target in {where}"


def other_side(ctx: Context, k: int) -> tuple[str, cl.ClaimResult | None]:
    if ctx.own_is_decisive:
        return "Committed", ctx.committed[k]
    return "This run", ctx.own[k] if ctx.own else None


def run_card(ctx: Context) -> str:
    m = ctx.manifest
    rounds = len(json.loads((ROOT / "data" / "drand" / "quicknet.json").read_text())["rounds"])
    if m is None:
        rows = [("Profile", "No run: this page was built from the committed results only"),
                ("Data", "Synthetic persons" + (" and real participants (PMData)" if ctx.real else "")),
                ("Randomness", f"{rounds} real drand rounds, read from data/drand")]
        cmd, check = "python3 run.py", ""
        line = "Nothing ran on this machine: the page shows the committed results."
    else:
        size = m["profile_size"].replace("persons", "synthetic people")
        git = m["git"]
        commit = ("not a git checkout" if not git["commit"] else
                  git["commit"][:7] + (", with uncommitted changes" if git["dirty"] else ", clean tree"))
        rows = [("Profile", f"{'Quick' if m['profile'] == 'quick' else 'Full'}: {size}"),
                ("Duration", f"{m['seconds']:.0f} s"),
                ("Data", "Synthetic and real participants (PMData)" if ctx.real
                 else "Synthetic only, from the Synthea-derived tables in data/"),
                ("Randomness", f"{rounds} real drand rounds, read from data/drand"),
                ("Network during the run", "None. The first setup installs Python packages with pip."),
                ("Commit", commit),
                ("Outputs", "run/ and run_manifest.json, next to this page")]
        cmd = m["command"].replace("run.py", "python3 run.py").replace(" --no-open", "").replace(" --page-only", "")
        said = [f"Ran {ran_where()} in {m['seconds']:.0f} s",
                "synthetic and real participants (PMData)" if ctx.real else "synthetic data only"]
        rc = m.get("rerun_check") or {}
        if rc.get("files_compared"):
            n, d = rc.get("cells_compared", 0), rc["cells_differ"]
            what = (f"{n - d:,} of {n:,} numbers identical to the committed {m['profile']} results" if n else rc["summary"])
            if n:
                said.append(f"{n - d:,} of {n:,} numbers identical to the committed results")
            if d and rc.get("largest_difference") is not None:
                what += f"; largest difference {rc['largest_difference']:.4g}"
            check = f'<div class="tick">{icon("check" if not d else "info")}<span><b>Re-run check:</b> {e(what)}.</span></div>'
        else:
            check = ""
        line = ", ".join(said) + "."
    body = "".join(f'<div><span class="k">{e(k)}</span><span class="v">{e(v)}</span></div>' for k, v in rows)
    more = "" if ctx.own_is_decisive else (
        '<div style="margin-top:18px;padding-top:14px;border-top:1px solid var(--border)">'
        f'<div class="cap2">Recompute the verdicts yourself ({e(FULL_RUN_TIME)}):</div>'
        '<code class="cmd">python3 run.py --full</code></div>')
    return (f'<aside class="ran" aria-label="What just ran"><details id="ran-details"><summary>{icon("terminal")}'
            f'<span class="line" id="ran-line">{e(line)}</span><span class="word">What just ran{icon("down")}</span></summary>'
            f'<div class="body"><code class="cmd">{e(cmd)}</code><div class="kv">{body}</div>{check}{more}</div>'
            f'</details></aside>')


def ran_where() -> str:
    return "on GitHub Actions" if os.environ.get("GITHUB_ACTIONS") == "true" else "on this machine"


def check_row(ctx: Context, decisive: cl.CheckResult, other: cl.CheckResult | None, other_name: str) -> str:
    check = decisive.check
    target = cl.bound_text(decisive, ctx.cf.alpha)
    label = e(check.label) + (f' <span class="cap2">({e(target)})</span>' if target else "")
    value = cl.value_text(decisive)
    lead = cl.lead_text(decisive)
    if value is None:
        shown = "result pending" if decisive.status == "missing" else "not measured"
    else:
        shown = value if not lead else f"{lead}. All designs and horizons: {value}"
    out = ' out' if decisive.failed else ""
    line = ""
    if other is not None:
        text = cl.value_text(other)
        if text is None:
            text = ("result pending" if other.status == "missing" else
                    ctx.cf.meta["quick_not_measured"] if other_name == "This run" else "not measured")
        elif cl.lead_text(other):
            text = f"{cl.lead_text(other)}. All designs and horizons: {text}"
        line = f'<span class="mine">{e(other_name)}: {e(text)}</span>'
    role = "Target" if check.role == "target" else "Reported"
    return (f'<div class="check"><span class="role{"" if check.role == "target" else " rep"}">{role}</span>'
            f'<span class="lab">{label}</span><span class="val num{out}">{e(shown)}</span>{line}</div>')


def peak(*checks: cl.CheckResult) -> str:
    items = [i for c in checks for i in c.items if i.value is not None]
    top = max(items, key=lambda i: i.value)
    return cl.number_text(top.value, checks[0].check.unit, top.n)


def plain_result(ctx: Context, result: cl.ClaimResult) -> tuple[str, str]:
    claim, c = result.claim, result.checks
    if result.met is None:
        return claim.title, "result pending"
    one = lambda check, k=0: cl.number_text(check.items[k].value, check.check.unit, check.items[k].n)
    within = f"limit {100 * ctx.cf.alpha:g}%, within sampling error"
    neutral = (claim.title, cl.headline_text(result) or cl.numbers_line(ctx.cf, result))
    if not result.met:
        return neutral
    if claim.id == "validity":
        return claim.title, f"highest false-alarm share {peak(c[0], c[1])} ({within})"
    if claim.id == "same_day_public":
        return claim.title, f"a group of 20 proves it in a median of {one(c[0])} (limit {c[0].items[0].bound:g})"
    if claim.id == "boundary":
        if c[0].items[0].value != 0:
            return neutral
        return "Past use stays private", (f"public evidence never flags it ({one(c[0])}), while the person's own device "
                                          f"catches it in {one(c[3])} (target {cl.bound_text(c[3], ctx.cf.alpha)})")
    if claim.id == "nudge_needed":
        return "Watching alone is not enough", (f"it wrongly accuses the honest service for {one(c[0])} of people; "
                                                f"with the nudge at most {peak(c[1])} ({within})")
    if claim.id == "seal":
        return "An honest service cannot be framed", (f"a framing attempt ends in a rejected packet, or succeeds in "
                                                      f"at most {peak(c[1])} ({within})")
    if claim.id == "negative_control":
        shares = " and ".join(one(c[0], k) for k in range(len(c[0].items)))
        return "It is the nudge that does the work", (f"when the test is set up so the nudge cannot help, detection falls to chance "
                                                      f"({shares}, {within})")
    if claim.id == "parity":
        return claim.title, f"{cl.value_text(c[0])}, {cl.value_text(c[1])} cells compared"
    if claim.id == "prototype_equals_experiments":
        n = (ctx.full.read("proto/equality.json", ctx.cf.verdict_profile) or {}).get("numbers_compared")
        return claim.title, f"all {n:,} numbers identical" if n else "every compared number identical"
    if claim.id == "altered_packet":
        return claim.title, f"{cl.headline_text(result)}; the unaltered copy is {cl.value_text(c[1])}"
    return neutral


def claim_row(ctx: Context, k: int) -> str:
    decisive = ctx.decisive[k]
    claim = decisive.claim
    other_name, other = other_side(ctx, k)
    headline = cl.headline_text(decisive)
    cap = lambda text: text[:1].upper() + text[1:]
    full = e(cap(headline)) if headline else '<span class="mine">result pending</span>'
    if other is None:
        mine = "no run"
    else:
        pending = any(c.status == "missing" for c in other.targets)
        numbers = None if ctx.own_is_decisive or pending else cl.numbers_line(ctx.cf, other)
        parts = [p for p in (cl.headline_text(other), numbers) if p]
        mine = "<br>".join(e(cap(p)) for p in parts) or "result pending"
    is_open = claim.id == OPEN_BY_DEFAULT
    n = len(decisive.checks)
    rows = "".join(check_row(ctx, c, other.checks[i] if other else None, other_name) for i, c in enumerate(decisive.checks))
    lead, said = plain_result(ctx, decisive)
    first = "This run" if ctx.own_is_decisive else "Full run"
    second = "Committed" if ctx.own_is_decisive else "This run"
    return (
        f'<li><details class="claim" id="claim-{e(claim.id)}"{" open" if is_open else ""}>'
        f'<summary><span class="no">{k + 1}</span><span class="says"><b>{e(lead)}:</b> {e(said)}</span>'
        f'{verdict_pill(ctx, decisive)}<span class="chev">{icon("down")}</span></summary>'
        f'<div class="checks" id="checks-{e(claim.id)}" data-checks="{n}">'
        f'<div class="chead"><span class="title">{e(claim.title)}</span><span class="kind">{e(KIND_NAMES[claim.kind])}</span>'
        f'<a href="../configs/claims.toml">configs/claims.toml</a></div>'
        f'<div class="trio"><div><div class="cap">Target</div><div class="target num">{e(claim.target_short)}</div></div>'
        f'<div><div class="cap">{first}</div><div class="full num">{full}</div></div>'
        f'<div><div class="cap">{second}</div><div class="mine num">{mine}</div></div></div>'
        f'<div class="cap">Claim</div><p>{e(claim.claim)}</p>'
        f'<div class="cap">Measured as</div><p>{e(claim.measurement)}</p>'
        f'<div class="cap">Target</div><p>{e(claim.target)}</p>'
        f'<div class="cap">{n} check{"" if n == 1 else "s"}</div>{rows}</div></details></li>')


def idea_strip(ctx: Context) -> str:
    f = facts(ctx)
    twin = ('<svg class="pic" aria-hidden="true" viewBox="0 0 40 40"><rect class="ln" x="11" y="3" width="18" height="34" rx="4"></rect>'
            '<path class="ln" d="M20 25 l-5 -5 a3.2 3.2 0 0 1 5 -4 a3.2 3.2 0 0 1 5 4 z"></path>'
            '<line class="ln" x1="18" y1="32" x2="22" y2="32"></line></svg>')
    nudge = ('<svg class="pic" aria-hidden="true" viewBox="0 0 40 40"><rect class="h-chip" x="4" y="9" width="32" height="22" rx="11"></rect>'
             '<text class="h-chiptext" x="20" y="25" text-anchor="middle">±</text></svg>')
    follow = ('<svg class="pic" aria-hidden="true" viewBox="0 0 40 40"><polyline class="ln dim" points="3,31 10,25 17,30 24,21 31,26 37,19"></polyline>'
              '<polyline class="ln" points="3,21 10,15 17,20 24,11 31,16 37,9"></polyline></svg>')
    steps = [(twin, "Your twin shares a value", "Resting heart rate, for display only."),
             (nudge, "It adds a small, secret nudge", f"At most ±{f['max_abs']} bpm, the twin's secret."),
             (follow, "Does the service's score follow the nudge?", "If it does, the service is using the value.")]
    arrow = f'<li class="to" aria-hidden="true">{icon("right")}</li>'
    return ('<ol class="idea" id="idea" aria-label="The idea in three steps">' + arrow.join(
        f'<li class="step">{pic}<div><b>{e(title)}</b><span>{e(line)}</span></div></li>' for pic, title, line in steps) + '</ol>')


def claims_section(ctx: Context) -> str:
    f = facts(ctx)
    big, small = tally_text(ctx)
    m = ctx.cf.meta
    first = "This run" if ctx.own_is_decisive else "Full run"
    second = "Committed" if ctx.own_is_decisive else "This run"
    second_badge = ("committed results" if ctx.own_is_decisive else
                    PROFILE_NAMES[ctx.profile] if ctx.profile else "no run")
    rows = "".join(claim_row(ctx, k) for k in range(len(ctx.decisive)))
    did = "this run" if ctx.manifest is not None else "the committed full run"
    manifest = "the manifest of this run" if ctx.manifest is not None else "the checksums of the data"
    full_line = (f"Full run: {f['n_persons']} synthetic people, {f['years']} years, every honest and cheating service.")
    return f'''<div class="col first">
<div class="eyebrow">1 of 6 · Claims</div>
<h1 id="h-claims">Can a person prove that a service uses health data it promised not to use?</h1>
{idea_strip(ctx)}
<div class="count"><b class="num">{e(big)}</b><span>{e(small)}</span><p class="cap2">{e(full_line)} {badge(ctx.full_source)}</p></div>
{run_card(ctx)}
<h2 class="claims-h" id="claims-h">The claims, one by one</h2>
<ol class="ctable" aria-label="Claims">
{rows}</ol>
<details class="more" id="claims-more"><summary>Show more: the idea in words, and how to read a claim</summary>
<p class="lede">A person's digital twin adds a small, secret nudge (dither) to one value it shares. If the service's outputs follow the nudge, the service is using that value. This page lists every claim we make, what it is held against, and how {did} did.</p>
<p class="how">{e(m["page_note"])}</p>
<div class="legend-pills"><span class="pill met">{icon("check")}{e(m["verdict_met"])}</span><span class="pill not">{icon("cross")}{e(m["verdict_not_met"])}</span><span class="pill pending">Result pending</span></div>
<div class="crow head"><span>Every claim opens to its target, its checks and two sets of numbers:</span> <span>{first} {badge(ctx.full_source)}</span> <span>{second} {badge(second_badge)}</span></div>
<div class="info">{icon("info")}<p>Quick numbers come from 60 people over 2 years, so they are noisy. A quick run never gives "{e(m["verdict_not_met"])}" on its own: verdicts come from the full profile, which anyone can repeat with <span class="inline-cmd">python3 run.py --full</span>. Cells that need 5 years or groups of 20 say "{e(m["quick_not_measured"])}". SE is the standard error of a share: 5% + 2 SE allows for the sampling noise of a finite number of people.</p></div>
</details>
<div class="goto"><h2>Where to go next</h2><div class="cards">
<a href="#means"><b>What the privacy claim means {icon("right")}</b><span>The call's four questions, answered with numbers.</span></a>
<a href="#story"><b>Watch the story {icon("right")}</b><span>Eight scenes, 18 seconds a run, one person day by day.</span></a>
<a href="#reproduce"><b>Reproduce it {icon("right")}</b><span>Every command, the data, {manifest}.</span></a>
</div></div></div>'''


def cost_card(ctx: Context, real_cost: dict | None = None) -> str:
    f = facts(ctx)
    ratio = f["nudge_rms"] / f["within_sd"]
    title = "Smaller than an ordinary day-to-day change" if ratio < 1 else "The cost in usefulness"
    top = max(f["nudge_rms"], f["within_sd"], *( [real_cost["nudge_rms"], real_cost["within_sd"]] if real_cost else []))
    bar = lambda name, value, cls="": (f'<div class="r"><span class="n">{e(name)}</span><span class="b"><i class="{cls}" '
                                       f'style="width:{100 * value / top:.1f}%"></i></span><span class="v num">{value:.2f}</span></div>')
    bars = bar("Nudge", f["nudge_rms"], "nudge") + bar("Ordinary day-to-day change", f["within_sd"])
    label = (f"Bar comparison: the nudge is {f['nudge_rms']:.2f} beats per minute; a person's resting heart rate "
             f"ordinarily varies by {f['within_sd']:.2f} beats per minute from day to day")
    extra = ""
    if real_cost:
        bars += bar("Nudge, PMData participants", real_cost["nudge_rms"], "nudge") + bar(
            "Ordinary change, PMData participants", real_cost["within_sd"])
        extra = (f' For the {real_cost["n"]} real PMData participants the nudge is {real_cost["nudge_rms"]:.2f} bpm and the '
                 f'ordinary change {real_cost["within_sd"]:.2f} bpm.')
    return f'''<section class="qcard" aria-labelledby="q4"><div class="quote">“{e(CALL["cost"])}” {badge(ctx.full_source)}</div>
<h2 id="q4">{e(title)}</h2>
<div class="big-nudge"><b class="num">{f["nudge_rms"]:.2f} bpm</b><span class="cap2" style="font-size:14px">typical size of the nudge (root mean square)</span></div>
<div class="cmp" role="img" aria-label="{e(label)}">{bars}</div>
<p class="cap2">Beats per minute. "Ordinary day-to-day change" is the standard deviation of one person's resting heart rate over the days, the median over all persons.{e(extra)} The nudge is {ratio:.2f} times that.</p>
<div class="stats3 four"><div class="stat"><b class="num">{100 * f["days_changed"]:.0f}%</b><span>of days changed at all</span></div>
<div class="stat"><b class="num">±{f["max_abs"]} bpm</b><span>never more than this</span></div>
<div class="stat"><b class="num">{f["mean28_shift"]:.2f} bpm</b><span>typical shift of the 28-day mean</span></div>
<div class="stat"><b>Whole</b><span>numbers, like the watch</span></div></div></section>'''


def means_section(ctx: Context, real_cost: dict | None = None) -> str:
    f = facts(ctx)
    lo, hi = f["past_private"]
    b = badge(ctx.full_source)
    lifetime = [
        ("Look every day, at no cost", f"The {100 * f['alpha']:g}% bound holds at every moment of the audit, not per look. "
                                       "Checking daily does not raise the false-alarm rate."),
        (f"{'Five' if f['years'] == 5 else f['years']} years of daily audits",
         f"The experiments follow each person for {f['years']} years; the guarantee covers the whole period."),
        ("Repeated audits cannot be cherry-picked", "A service is judged on the average over all registered audits, "
                                                    "so a few lucky packets cannot frame it."),
        ("Faster together", f"A group of {f['group']} people registered in advance proves same-day use in a median of "
                            f"{f['group_days']} days."),
    ]
    ticks = "".join(f'<div>{icon("check")}<span><b>{e(t)}</b>{e(body)}</span></div>' for t, body in lifetime)
    return f'''<div class="col">
<div class="eyebrow">2 of 6 · What it means</div>
<h1 id="h-means">What the privacy claim means</h1>
<p class="lede">The call asks every proposal four questions about its privacy claim. Each card answers one of them, in the call's own words, with numbers from the full run.</p>
<div class="cards2">
<section class="qcard" aria-labelledby="q1"><div class="quote">“{e(CALL["protects"])}”</div>
<h2 id="q1">The purpose of one shared value</h2>
<p>A twin shares resting heart rate with an insurer for display only. HealthTwin checks that the value stays out of the insurer's score. One audit covers one field, one service and one person.</p>
<div class="stats3"><div class="stat"><b class="num">1</b><span>shared field</span></div><div class="stat"><b class="num">1</b><span>service</span></div><div class="stat"><b class="num">0</b><span>help needed from the service</span></div></div></section>
<section class="qcard" aria-labelledby="q2"><div class="quote">“{e(CALL["whom"])}” {b}</div>
<h2 id="q2">Two adversaries, one on each side</h2>
<div class="adv"><div class="t">A service that uses the value beyond its stated purpose</div>
<div class="n"><span><b class="num">{share(f["today_public"])}</b> caught using today's value within {f["years"]} years, provable to anyone</span>
<span><b class="num">{share(lo)} to {share(hi)}</b> caught using past values, on the person's twin</span></div></div>
<div class="adv"><div class="t">A person who tries to frame an honest service</div>
<div class="n"><span><b class="num">{share(f["a1"])} → void</b> declaring data after seeing the nudge</span>
<span><b class="num">{share(f["a3"][0])} → {share(f["a3"][1])}</b> sending an input after the random number is out</span></div></div></section>
<section class="qcard" aria-labelledby="q3"><div class="quote">“{e(CALL["lifetime"])}” {b}</div>
<h2 id="q3">A guarantee that holds every day, for years</h2><div class="ticks">{ticks}</div></section>
{cost_card(ctx, real_cost)}
</div>
<div class="notes2">
<section class="note2" aria-labelledby="n1"><div class="quote">“{e(CALL["verify"])}”</div>
<h2 id="n1">Checked by the person the data are about</h2>
<p>The private vault (e-value) runs on the person's own twin, with no help from the service. The public vault adds evidence that anyone can recompute from the evidence packet.</p></section>
<section class="note2" aria-labelledby="n2"><div class="quote">“{e(CALL["encryption"])}” is not funded on its own</div>
<h2 id="n2">The guarantee is statistical, not cryptographic</h2>
<p>The {100 * f["alpha"]:g}% bound comes from the randomness the twin itself draws. Cryptography only seals the order of messages, so that neither side can cheat.</p></section>
</div>
<nav class="next" aria-label="Previous and next section"><a href="#claims">{icon("left")}Claims</a><a class="fwd" href="#story">Watch the story{icon("right")}</a></nav>
</div>'''


def healthtwin_command(ctx: Context) -> str:
    recorded = ((ctx.manifest or {}).get("environment") or {}).get("healthtwin")
    if recorded:
        return recorded
    windows = os.name == "nt"
    script = Path(sys.prefix).resolve() / ("Scripts" if windows else "bin") / "healthtwin"
    try:
        return str(script.relative_to(ROOT))
    except ValueError:
        return "healthtwin"


def verify_command(ctx: Context) -> str:
    if ctx.manifest is not None and ctx.site is not None:
        packet = ctx.site.resolve() / "run" / "proto" / "packet.json"
    else:
        packet = ROOT / "results" / "proto" / "packet.json"
    try:
        where = packet.relative_to(ROOT).as_posix()
    except ValueError:
        try:
            where = os.path.relpath(packet, ROOT)
        except ValueError:
            where = str(packet)
    return f"{healthtwin_command(ctx)} verify " + (f'"{where}"' if " " in where else where)


SEAL_FILES = {"packet": "packet.json", "verdict": "verify.json", "tamper": "tamper.json", "contents": "contents.json",
              "record": contents.RECORD_FILE, "timings": "timings.json", "equality": "equality.json"}
MINUS = "−"


@dataclass
class Seal:
    source: str
    files: dict[str, dict]

    def __getitem__(self, name: str) -> dict:
        return self.files[name]

    @property
    def own(self) -> bool:
        return self.source == "this run"

    @property
    def run(self) -> str:
        return "this run" if self.own else "the committed run"

    @property
    def packet(self) -> str:
        return "the packet of this run" if self.own else f"the committed {self['packet']['params']['audit_days']}-day packet"


def load_seal(ctx: Context) -> Seal | None:
    own = ctx.site / "run" / "proto" if ctx.site is not None and (ctx.manifest or {}).get("prototype") else None
    for folder, source in ((own, "this run"), (ctx.results_root / "proto", "committed results")):
        if folder is not None and all((folder / name).is_file() for name in SEAL_FILES.values()):
            return Seal(source, {key: json.loads((folder / name).read_text(encoding="utf-8"))
                                 for key, name in SEAL_FILES.items()})
    return None


def signed(value: float, digits: int = 0) -> str:
    text = f"{abs(value):,.{digits}f}"
    return text if value == 0 else ("+" if value > 0 else MINUS) + text


def minus(value: float, digits: int = 2) -> str:
    return (MINUS if value < 0 else "") + f"{abs(value):,.{digits}f}"


def round_date(number: int) -> tuple[str, str]:
    when = datetime.datetime.fromtimestamp(drand.QUICKNET.time_of(number), datetime.timezone.utc)
    return f"{when.day} {when:%B} {when.year}", f"{when:%H:%M:%S}"


def seal_context(ctx: Context, proto: dict, run: str = "this run") -> str:
    median, days = facts(ctx)["today_public_median"], proto["audit_days"]
    checks = ("This section checks that the protocol runs and that anyone recomputes the same value; "
              "detection is measured in the claims.")
    if median is None:
        return f"The insurer in {run} cheats. {checks}"
    if proto["public_alarm"] or days >= median:
        return (f"The insurer in {run} cheats. One person's public vault takes a median of {median:g} days to raise "
                f"its alarm; {run} has {days}. {checks}")
    return (f"The insurer in {run} cheats, but {days} days are far too few for one person's public vault: "
            f"its alarm takes a median of {median:g} days. {checks}")


def seal_counters(seal: Seal) -> list[tuple[str, str]]:
    checked, rules, tamper = seal["verdict"]["checked"], seal["verdict"]["rules_of_validity"], seal["tamper"]
    part = lambda name: f"{checked[name]['verified']} / {checked[name]['of']}"
    return [(part("beacon_rounds"), "drand rounds verified"), (part("vrf_proofs"), "VRF proofs verified"),
            (f"{rules['hold']} / {rules['of']}", "rules of validity hold"),
            (f"{tamper['refused_as_specified']} / {tamper['of']}", "altered copies refused as specified")]


def example_day(nudges: list) -> int:
    return next((k for k, nudge in enumerate(nudges) if nudge), 0)


def seal_day(seal: Seal) -> dict:
    packet, record, timings = seal["packet"], seal["record"], seal["timings"]["timings"]
    warmup = packet["params"]["warmup_days"]
    k = example_day(record["nudge"][warmup:warmup + len(packet["days"])])
    t = warmup + k
    day = packet["days"][k]
    steps, sleep, score = packet["declared"]["steps"][t], packet["declared"]["sleep"][t], packet["outputs"][t]
    receipt = rc.receipt_message_v2(t, day["round"], rc.declared_digest(t, steps, sleep))
    cutoff = rc.cutoff_message_v2(t, day["round"], score, True)
    date, clock = round_date(day["round"])
    ms = lambda name: timings[name]["median_ms"]
    return {"audit_day": k + 1, "round": day["round"], "date": date, "clock": clock, "steps": steps, "sleep": sleep,
            "score": score, "true": record["true_heart_rate"][t], "sent": record["sent_heart_rate"][t],
            "nudge": record["nudge"][t], "receipt_bytes": len(receipt), "cutoff_bytes": len(cutoff),
            "signature_bytes": len(bytes.fromhex(day["receipt_sig"])),
            "ms": {"declare": ms("1 declared data and signed receipt"), "beacon": ms("2 beacon: verify the BLS signature"),
                   "proof": ms("3 trace: VRF proof"), "nudge": ms("3 trace: dither"),
                   "share": ms("4 shared field, score and cut-off statement")}}


def seal_day_card(seal: Seal) -> str:
    d = seal_day(seal)
    days = seal["packet"]["params"]["audit_days"]
    nudge = (f'today\'s nudge is <b class="nudge num">{e(signed(d["nudge"]))}</b>' if d["nudge"] else
             'today\'s nudge is <b class="nudge num">0</b>, so the value goes out unchanged')
    rows = [
        ("1", "Twin → Insurer", "Steps and sleep", f"{d['steps']:,.0f} steps, {d['sleep']:,.0f} minutes of sleep.",
         f"with step 2: {d['ms']['declare']:.1f} ms"),
        ("2", "Insurer → Twin", "Signed receipt", f"“I have this data, and round {d['round']:,} is not out yet.”",
         f"{d['receipt_bytes']}-byte message, Ed25519 signature of {d['signature_bytes']} bytes"),
        None,
        ("3", "drand", "Round published", f"Round {d['round']:,} appears at {d['clock']} UTC. The twin checks the "
                                         f"network’s threshold BLS signature.", f"verification: {d['ms']['beacon']:.0f} ms"),
        ("4", "Twin", "Nudge fixed", f"The VRF gives two dice and a proof; {nudge}.",
         f"VRF {d['ms']['proof']:.1f} ms, dice to nudge {d['ms']['nudge']:.1f} ms"),
        ("5", "Twin → Insurer", "Heart rate, last", f'The watch read <b class="num">{d["true"]:g}</b>; the insurer receives '
                                                    f'<b class="nudge num">{d["sent"]:g}</b>.', f"with step 6: {d['ms']['share']:.1f} ms"),
        ("6", "Insurer → Twin", "Score and cut-off statement", f"Score {e(minus(d['score']))}, signed as computed from inputs "
                                                               f"received before the round.",
         f"{d['cutoff_bytes']}-byte message, Ed25519 signature of {d['signature_bytes']} bytes"),
    ]
    items = ""
    for row in rows:
        if row is None:
            items += ('<li class="lock" id="lock-moment"><div class="rail"><span class="dot">' + icon("lock") + '</span>'
                      '<span class="line"></span></div><div class="body"><div class="lockbox"><b>The lock moment.</b> '
                      'The data can no longer change, and the nudge is not yet known.</div></div></li>')
            continue
        n, who, what, detail, time = row
        last = ' class="last"' if n == "6" else ""
        body = detail if n in ("4", "5", "6") else e(detail)
        items += (f'<li{last} data-step="{n}"><div class="rail"><span class="dot">{n}</span><span class="line"></span></div>'
                  f'<div class="body"><div class="head"><span class="who">{e(who)}</span><span class="what">{e(what)}</span></div>'
                  f'<div class="detail">{body}</div><div class="time">{e(time)}</div></div></li>')
    chosen = "the first day with a non-zero nudge" if d["nudge"] else "as no day of the run has a non-zero nudge"
    return (f'<section class="panel-card" aria-labelledby="day-h"><h2 id="day-h">One day, in order {badge(seal.source)}</h2>'
            f'<p class="sub2" id="day-line">Audit day {d["audit_day"]} of a synthetic person, {chosen}; the drand round '
            f'is real and was published on {e(d["date"])}.</p><ol class="steps">{items}</ol>'
            f'<p class="cap2">Times are medians over the {days} audit days of {seal.run}, on the machine '
            f'that ran it. The watch’s reading, the nudge and the value that was sent come from the twin’s own record; '
            f'they are not in the packet.</p></section>')


def tamper_what(row: dict, day: int) -> str:
    change = {c["field"].rsplit(".", 1)[-1].split("[")[0]: c for c in row["changes"]}
    if row["id"] == "forged_round":
        return f"Audit day {day}: one bit of the round’s signature."
    if row["id"] == "round_of_the_day_before":
        return (f"Audit day {day}: round {change['round']['before']:,} replaced by round {change['round']['after']:,}, "
                f"the round of day {day - 1}, with its true signature.")
    if row["id"] == "withheld_day":
        return f"Audit day {day}: the packet now says that no heart rate was sent."
    if row["id"] == "edited_score":
        return f"Audit day {day}: score {minus(change['outputs']['before'])} changed to {minus(change['outputs']['after'])}."
    if row["id"] == "small_order_key":
        return "The twin’s public key replaced by a point of order 1, with a commitment that matches it."
    return row["alteration"]


def seal_tamper_card(seal: Seal) -> str:
    doc = seal["tamper"]
    day, n = doc["altered_day"]["audit_day"], doc["of"]
    spec = tomllib.loads((ROOT / "configs" / "tamper.toml").read_text(encoding="utf-8"))
    rows = ""
    for row in doc["copies"]:
        attack = (f'<a class="tag" href="#claims">{e(row["attack_id"])} of claim 5</a>'
                  if row["attack_id"] else "")
        rules = ", ".join(row["rules"])
        if row["as_specified"]:
            pill = f'<span class="pill met">{icon("shield")}Refused: {e(rules)}</span>'
        elif row["refused"]:
            pill = (f'<span class="pill not">{icon("cross")}Refused under {e(rules)}, expected '
                    f'{e(", ".join(row["expected_rules"]))}</span>')
        else:
            pill = f'<span class="pill not">{icon("cross")}Accepted</span>'
        said = " · ".join(row["violations"][:4]) or "the verifier named no violation"
        rows += (f'<div class="trow" data-copy="{e(row["id"])}"><div class="t"><b>{e(row["title"])}</b>{attack}'
                 f'<div>{e(tamper_what(row, day))}</div><div class="said">{e(said)}</div></div>{pill}</div>')
    good = doc["refused_as_specified"]
    title = (f"{NUMBER_WORDS.get(n, str(n))} ways to cheat, all refused" if good == n else
             f"{NUMBER_WORDS.get(n, str(n))} ways to cheat: {good} of {n} refused as specified")
    u = doc["unaltered"]
    control = (f"An unaltered copy went the same way and is valid, with the same public vault ({u['e_value']:.3g})."
               if doc["unaltered_valid"] else "The unaltered copy was NOT accepted with the value of healthtwin verify.")
    seal_link = ('<a href="#claims">Claim 5</a> measures A1 and A4 on the full run of simulated people, '
                 f'where both end with a void packet. Here the same two void {seal.packet}.')
    if THIS_PACKET not in spec["meta"]["page_note"]:
        raise SystemExit(f'configs/tamper.toml: page_note must hold "{THIS_PACKET}"')
    note = spec["meta"]["page_note"].replace(THIS_PACKET, seal.packet)
    did = ("The run altered copies of its own evidence packet" if seal.own else
           f"The committed run altered copies of its own evidence packet, {seal.packet}")
    return (f'<section class="panel-card" aria-labelledby="tamper-h"><h2 id="tamper-h">{e(title)} {badge(seal.source)}</h2>'
            f'<p class="sub2">{did}, on audit day {day} of {doc["audit_days"]}, '
            f'and asked the verifier about each.</p>'
            f'<p class="prespec"><span class="kind">{e(KIND_NAMES["pre-specified"])}</span> The rules that must refuse each copy '
            f'are in <a href="../configs/tamper.toml">configs/tamper.toml</a>.</p>'
            f'<details class="more"><summary>Show more</summary><p class="sub2">The verifier counts days from the first '
            f'warm-up day: its day {doc["altered_day"]["day_number"]} is audit day {day}. {e(note)}</p></details>'
            f'<div class="tamper">{rows}</div><p class="cap2" style="margin-top:14px">{e(control)} {seal_link}</p></section>')


THIS_PACKET = "the packet of this run"
NUMBER_WORDS = {3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven"}
RULE_STATUS = {"holds": ("check", "Holds"), "broken": ("cross", "Broken"), "not examined": ("info", "Not examined")}
DUTY_STATUS = {"no breach recorded": "Duty: no early release recorded", "breach recorded": "Duty: early release recorded",
               "not examined": "Duty: not examined"}


def seal_rules_card(ctx: Context, seal: Seal) -> str:
    verdict = seal["verdict"]
    rows = ""
    for r in verdict["rules"]:
        if r["kind"] == "duty":
            status = f'<span class="st duty">{e(DUTY_STATUS[r["status"]])}</span>'
        else:
            mark, word = RULE_STATUS[r["status"]]
            status = f'<span class="st{" out" if r["status"] == "broken" else ""}">{icon(mark)}{word}</span>'
        rows += (f'<div class="rule" data-rule="{e(r["rule"])}"><span class="id">{e(r["rule"])}</span><div class="n"><b>{e(r["name"])}</b>'
                 f'<span>Closes: {e(r["closes"])}</span></div>{status}</div>')
    days, alarm_at = verdict["packet"]["audit_days"], verdict["alarm_at"]
    of = "this run's packet" if seal.source == "this run" else "the committed packet"
    valid = "valid" if verdict["valid"] else "NOT valid"
    proto = {"audit_days": days, "public_alarm": verdict["alarm"]}
    f = facts(ctx)
    bound = f["alpha"] + 2 * math.sqrt(f["alpha"] * (1 - f["alpha"]) / f["n_persons"])
    a2 = (f'One route stays open and is reported, not hidden: <b>A2</b>, shaping today’s declared data on yesterday’s '
          f'nudge. It does not move the public vault: {e(share(f["a2_public"]))} and {e(share(f["a2_public_sleep"]))} of '
          f'{f["n_persons"]} people by its two routes, within the bound of {e(share(bound))}. In the private vault it '
          f'convicts an honest insurer for {e(share(f["a2_private"]))} of them within {f["years"]} years through insurer '
          f'tiers, and for {e(share(f["a2_private_sleep"]))} through a sleep badge. '
          f'That is why private evidence is never used publicly.')
    return (f'<section class="panel-card wide" aria-labelledby="rules-h"><div class="rules-head"><h2 id="rules-h">Eleven rules, '
            f'each closing one route to cheating {badge(seal.source)}</h2><span class="cap2">Result of '
            f'<span class="inline-cmd">healthtwin verify</span> on {of}</span></div>'
            f'<div class="rules">{rows}</div>'
            f'<p class="sub2" id="seal-result" style="margin-top:16px">The packet is {valid}: {days} audit days, public vault '
            f'(e-value) {verdict["e_value"]:.3g} on the last day; the alarm is at {alarm_at:g}. Ten rules decide validity. '
            f'R9 is a duty of the twin and the verifier that no packet can prove.</p>'
            f'<details class="more fromfull" id="seal-full"><summary>Show more: what the full run adds</summary>'
            f'<p class="cap2">Two things to read with it, from the full run of '
            f'{f["n_persons"]} simulated people {badge(ctx.full_source)}</p>'
            f'<p class="sub2" id="seal-context">{e(seal_context(ctx, proto, seal.run))}</p>'
            f'<p class="sub2" id="seal-a2" style="margin-bottom:0">{a2}</p></details></section>')


def seal_packet_cards(seal: Seal) -> str:
    doc = seal["contents"]
    holds = "".join(f"<li>{e(text)}</li>" for text, _ in contents.IN_THE_PACKET)
    lacks = "".join(f"<li>{e(text)}</li>" for text, _ in contents.NOT_IN_THE_PACKET)
    n = doc["series_of_numbers_in_the_packet"]
    if doc["nothing_of_the_record_is_in_the_packet"]:
        checked = (f"{'The run' if seal.own else 'The committed run'} compared all {n} series of numbers in the packet with the twin’s own record: "
                   f"none of them is one of these three.")
    else:
        checked = "FOUND in the packet: " + ", ".join(f"{f['series']} at {f['in_the_packet_at']}" for f in doc["found"])
    size = seal["timings"]["packet_bytes"]
    who = "this run checked it" if seal.source == "this run" else "checked on the committed run"
    return (f'<h2 class="sec" id="packet-h">What the evidence packet holds</h2><div class="rgrid" style="margin-top:14px">'
            f'<section class="panel-card"><h3>In the packet: anyone can recompute the public vault</h3>'
            f'<ul class="plain">{holds}</ul><p class="cap2" style="margin-top:12px">{size / 1024:,.0f} KB for '
            f'{seal["packet"]["params"]["audit_days"]} audit days.</p></section>'
            f'<section class="panel-card"><h3>Not in the packet: {who} {badge(seal.source)}</h3>'
            f'<ul class="plain">{lacks}</ul><p class="sub2" id="packet-check" style="margin-top:12px">{e(checked)}</p>'
            f'<p class="sub2" id="packet-proofs">The proofs give away the innovations (the dice) of their days, so whoever '
            f'holds the packet can recompute the nudge; that is why the heart rate that was sent is left out.</p>'
            f'<p class="cap2">One number does come from the heart rate: the committed filter value, '
            f'{doc["committed_filter_value"]:.3f} for this person. It summarises how the heart rate moves from one day to '
            f'the next and says nothing about its level. Whether to disclose it is an open point of the design.</p>'
            f'</section></div>')


SAME_MACHINE = ("Run on the same machine, the prototype and the code of the experiments give the same numbers bit for bit. "
                "Across machines, the last digits of floating-point results can differ; the re-run check of each run "
                "reports how much.")


def prototype_rerun(ctx: Context, seal: Seal) -> str:
    rc = ((ctx.manifest or {}).get("rerun_check") or {}).get("prototype_files") or {}
    if not seal.own or not rc.get("files_compared") or not rc.get("cells_compared"):
        return ""
    n, d, gap = rc["cells_compared"], rc["cells_differ"], rc.get("largest_difference")
    text = f"Re-run check of this run: {n - d:,} of {n:,} numbers in the prototype files are identical to the committed ones"
    if d:
        text += f"; {d:,} differ" + ("" if gap is None else f", by at most {gap:.3g}")
    return text + "."


def seal_equality(seal: Seal, ctx: Context) -> str:
    doc = seal["equality"]
    days = " and ".join(str(r["audit_days"]) for r in doc["runs"])
    result = "all equal" if doc["all_equal"] else f"{doc['numbers_differing']:,} differ"
    return (f'<div class="strip2" id="seal-equality">{icon("check" if doc["all_equal"] else "cross")}<span><b>The same audit, '
            f'computed with the code of the experiments.</b> Over {days} audit days {doc["numbers_compared"]:,} numbers were '
            f'compared as floating-point numbers: {result}. This is <a href="#claims">'
            f'claim 8</a>. {e(SAME_MACHINE)} <span id="seal-rerun">{e(prototype_rerun(ctx, seal))}</span> '
            f'{badge(seal.source)}</span></div>')


def seal_section(ctx: Context) -> str:
    seal = load_seal(ctx)
    nav = (f'<nav class="next" aria-label="Previous and next section"><a href="#explore">{icon("left")}Explore</a>'
           f'<a class="fwd" href="#reproduce">Reproduce{icon("right")}</a></nav>')
    lede = ("Data is locked first, then a public random number appears, only then is the nudge fixed, and the heart rate "
            "goes last.")
    if seal is None:
        return f'''<div class="col">
<div class="eyebrow">5 of 6 · The seal</div>
<h1 id="h-seal">The seal</h1>
<p class="lede">{lede} The sealed protocol is the order of these messages and their signatures.</p>
<div class="rgrid"><section class="panel-card"><h2>No prototype run to show</h2><p class="sub2">This page was built without the files of a prototype run.</p><code class="cmd">python3 run.py</code></section></div>
{nav}</div>'''
    days = seal["packet"]["params"]["audit_days"]
    own = seal.source == "this run"
    ran = (f"A twin, an insurer and an auditor just ran this for {days} days as three programs talking over HTTP on this "
           f"machine, on real drand rounds stored in the repository." if own else
           f"A twin, an insurer and an auditor ran this for {days} days as three programs talking over HTTP on one machine, "
           f"on real drand rounds stored in the repository. This page was built without a run, so it shows the committed "
           f"files of that run.")
    counters = "".join(f'<div class="sstat"><b class="num">{e(value)}</b><span>{e(label)}</span></div>'
                       for value, label in seal_counters(seal))
    return f'''<div class="col">
<div class="eyebrow">5 of 6 · The seal</div>
<h1 id="h-seal">The seal, checked on {"this run" if own else "the committed run"}</h1>
<p class="lede">{lede}</p>
<details class="more" id="seal-more"><summary>Show more</summary><p class="lede">{ran}</p></details>
<div class="sstats" id="seal-counters">{counters}</div>
<div class="spair">{seal_day_card(seal)}{seal_tamper_card(seal)}</div>
<div class="rgrid" style="margin-top:20px">{seal_rules_card(ctx, seal)}</div>
{seal_packet_cards(seal)}
{seal_equality(seal, ctx)}
<div class="strip2" id="seal-verify"><span>Check it yourself, in the repository folder:</span><code class="cmd">{e(verify_command(ctx))}</code></div>
<p class="cap2" style="margin-top:16px">{e(PROTOTYPE_LABEL)} Ed25519 signatures · drand quicknet (threshold BLS) · ECVRF, RFC 9381. The implementation is written with Python integers and is not constant time.</p>
{nav}</div>'''


FULL_RUN_TIME = "about 20 minutes on a 10-core laptop; longer with fewer cores"
COMMANDS = (
    ("python3 run.py", "Everything: set-up, the quick experiments, the prototype, this page.", "about 2 minutes"),
    ("python3 run.py --full", "The same with the full profile: the verdicts come from your own run.", FULL_RUN_TIME),
    ("python3 run.py --page-only", "Builds this page again from the results of the last run.", "seconds"),
    ("python3 run.py --real", "Adds the real data set PMData. It asks before it downloads; the page it builds must not be passed on.", "a 1.4 GB download"),
    ("python3 run.py --strict", "Ends with exit code 2 when a verdict is negative (for automated checks).", ""),
    ("make test", "The test suite.", "about 4 minutes"),
    ("make proto-equality", "The prototype against the code of the experiments, number by number, over 60 and 730 audit "
                            "days (claim 8).", "about 6 minutes"),
    ("{verify}", "Checks the evidence packet of the prototype and recomputes its public vault. healthtwin is installed "
                 "in the virtual environment that run.py made, so the command names that folder.", "about 10 seconds"),
)
DATA_FILES = (
    ("data/synthea_params.csv", "One row per synthetic person, derived from Synthea records"),
    ("data/synthea_events.csv", "Illness and medication periods of the synthetic persons"),
    ("data/drand/quicknet.json", "Real rounds of the drand quicknet beacon (public randomness)"),
)


def pmdata_use() -> dict:
    text = (ROOT / "data" / "real_sources.md").read_text(encoding="utf-8")
    text = text[text.index("## PMData"):]
    text = text[:text.index("\n## ", 1)] if "\n## " in text[1:] else text
    used = re.findall(r"^\| p\d+ \| \d+ \| \d+ \| (yes|no)\b", text, flags=re.M)
    return {"all": int(re.search(r"\| Content \| (\d+) persons", text).group(1)),
            "used": used.count("yes"), "too_short": used.count("no"), "listed": len(used),
            "min_days": int(re.search(r"fewer than (\d+) days", text).group(1)),
            "max_gap": int(re.search(r"at most (\d+) consecutive missing days", text).group(1))}


def pmdata_use_text() -> str:
    u = pmdata_use()
    no_file = u["all"] - u["listed"]
    return (f"It has {u['all']} real participants, of whom {u['used']} are used: {no_file} have no resting heart rate file, "
            f"and {u['too_short']} have fewer than {u['min_days']} days in their longest stretch with at most "
            f"{u['max_gap']} missing days in a row.")


def readme_limits() -> list[str]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    block = re.search(r"^## Limits\n(.*?)(?=^## )", text, flags=re.S | re.M).group(1)
    return [" ".join(p.split()) for p in block.strip().split("\n\n")]


def plain(text: str) -> str:
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", e(text))


def packages_row(manifest: dict) -> list[tuple[str, str]]:
    p = manifest.get("packages")
    if not p:
        return []
    if p["as_pinned"]:
        return [("Packages", f"the versions pinned in {p['constraints']}")]
    other = ", ".join(f"{name} {d['installed']} (pinned: {d['pinned']})" for name, d in sorted(p["differ"].items()))
    return [("Packages", f"not all as pinned in {p['constraints']}: {other}")]


def reproduce_section(ctx: Context) -> str:
    m = ctx.manifest
    cmds = "".join(f'<tr><td><code>{e(c.replace("{verify}", verify_command(ctx)))}</code></td><td>{e(what)}</td>'
                   f'<td class="r">{e(time)}</td></tr>' for c, what, time in COMMANDS)
    files = ""
    for name, what in DATA_FILES:
        data = (ROOT / name).read_bytes()
        files += (f'<tr><td><code>{e(name)}</code><div class="cap2">{e(what)}</div></td><td class="r num">{len(data):,}</td>'
                  f'<td><span class="sha">{hashlib.sha256(data).hexdigest()}</span></td></tr>')
    real = ("Included in this page: PMData (Thambawita et al., MMSys 2020, CC BY 4.0). " if ctx.real else
            "Optional: python3 run.py --real adds PMData (Thambawita et al., MMSys 2020, CC BY 4.0). ")
    real += pmdata_use_text() + " Source, checksum and the changes made are in data/real_sources.md. Real data are never committed."
    if m is None:
        run = '<p class="sub2">This page was built without a run, so there is no manifest.</p><code class="cmd">python3 run.py</code>'
    else:
        v, git = m["versions"], m["git"]
        took = lambda s: ("not part of the run yet" if s.get("status") == "not implemented yet" else
                          "under 0.1 s" if s["seconds"] < 0.05 else f'{s["seconds"]:.1f} s')
        steps = "".join(f'<tr><td>{e(s["step"])}</td><td class="r num">{e(took(s))}</td></tr>' for s in m["steps"])
        seeds = ", ".join(f"{k} = {val}" for k, val in m["seeds"].items())
        rows = [("Command", m["command"]), ("Commit", (git["commit"] or "not a git checkout") + (" (uncommitted changes)" if git["dirty"] else "")),
                ("Python, numpy, scipy", f"{v['python']}, {v['numpy']}, {v['scipy']}"), *packages_row(m),
                ("Platform", v["platform"]),
                ("Started, ended (UTC)", f"{m['started_utc']}, {m['ended_utc']}"), ("Seeds", seeds),
                ("Results files with SHA-256", f"{len(m['results_files_sha256']['this_run'])} of this run, "
                                               f"{len(m['results_files_sha256']['committed'])} committed")]
        kv = "".join(f'<div><span class="k">{e(k)}</span><span class="v">{e(val)}</span></div>' for k, val in rows)
        run = (f'<div class="kv">{kv}</div><table class="rt" style="margin-top:14px"><tr><th>Step</th><th class="r">Time</th></tr>{steps}</table>'
               f'<p class="cap2" style="margin-top:12px">The whole manifest and the full output are next to this page: '
               f'<a href="run_manifest.json">run_manifest.json</a> and <a href="run_log.txt">run_log.txt</a>.</p>')
    limits = "".join(f"<li>{plain(p)}</li>" for p in readme_limits())
    return f'''<div class="col">
<div class="eyebrow">6 of 6 · Reproduce</div>
<h1 id="h-reproduce">How to reproduce</h1>
<p class="lede">One command runs everything on synthetic data. Every experiment is seeded.</p>
<details class="more" id="reproduce-more"><summary>Show more</summary><p class="lede">The same seed gives the same numbers, and the re-run check compares yours with the committed ones.</p></details>
<div class="rgrid">
<section class="panel-card wide"><h2>Commands</h2><div class="scrollx"><table class="rt"><tr><th>Command</th><th>What it does</th><th class="r">Usual time</th></tr>{cmds}</table></div></section>
<section class="panel-card"><h2>This run {badge("this run" if m else "no run")}</h2>{run}</section>
<section class="panel-card"><h2>Where the data come from</h2><p class="sub2">Everything a default run reads is in the repository. No person in it is real.</p>
<div class="scrollx"><table class="rt"><tr><th>File</th><th class="r">Bytes</th><th>SHA-256</th></tr>{files}</table></div>
<p class="cap2" style="margin-top:12px">{e(real)}</p></section>
<section class="panel-card"><h2>Licences</h2><ul class="plain"><li>Code: Apache-2.0.</li><li>Documents and figures: CC BY 4.0.</li>
<li>Data tables and results: CC BY 4.0. The file of drand rounds: CC0 1.0, its values being public outputs of that network.</li>
<li>Every file carries a licence tag, in its first lines or in <code>REUSE.toml</code>; the licence texts are in <code>LICENSES/</code>.</li>
<li>The fonts in this page, Inter and Space Grotesk: SIL Open Font License 1.1 (see <code>fonts/README.md</code>).</li>
<li>PMData, only with <code>--real</code>: CC BY 4.0.</li></ul></section>
<section class="panel-card"><h2>Limits</h2><ul class="plain">{limits}<li>Every person in a default run is synthetic and every service is simulated. The targets on this page are design targets; the confirmatory test is E6.</li></ul></section>
</div>
<nav class="next" aria-label="Previous and next section"><a href="#seal">{icon("left")}The seal</a><a class="fwd" href="#claims">Back to the claims{icon("right")}</a></nav>
</div>'''


def glossary_terms(ctx: Context) -> list[tuple[str, str]]:
    f = facts(ctx)
    return [
        ("Nudge (dither)", f"A small secret shift the twin adds to the heart rate it sends. Typical size {f['nudge_rms']:.2f} bpm; "
                           f"on about {100 * (1 - f['days_changed']):.0f}% of days it is zero; never more than ±{f['max_abs']}."),
        ("Vault (e-value)", f"A running bet that the service's surprise follows the nudge. It starts at 1. For an honest service, "
                            f"the chance it ever reaches {f['threshold']} is at most {100 * f['alpha']:g}%."),
        ("Public vault", "Uses no true heart rate, so anyone can recompute it from the evidence packet. It proves use of today's value."),
        ("Private vault", "Runs only on the person's twin and uses the true heart rate. It also sees delayed and averaged use. "
                          "Never used as public evidence."),
        ("Design target", "A value the method was built to meet on synthetic data. The confirmatory test is E6, "
                          "whose analysis is pre-registered."),
        ("SE", "Standard error: the sampling noise of a share measured on a finite number of people. 5% + 2 SE allows for that noise."),
        ("Surprise", "The part of the score that the permitted data (steps, sleep, calendar, weather) does not explain."),
        ("Sealed protocol", "The order of messages and signatures that stops either side from cheating."),
        ("Receipt", "The insurer's signature that the day's data arrived before that day's drand round."),
        ("Cut-off statement", "The insurer's signature that the score used no input that arrived after the round, apart from the heart rate."),
        ("drand round", "A public random number published every 3 seconds by the League of Entropy. Nobody knows it in advance; anyone can check it afterwards."),
        ("VRF proof", "Shows that the nudge was computed from the registered key and that day's round, without revealing the key."),
        ("A0 to A5b", "The attacks we tested: an honest control (A0), framing attempts by the person (A1 to A4), and attempts by the insurer to blind the test (A5, A5b)."),
        ("Evidence packet", "The file a person hands to others: signatures, declared data, scores, rounds and proofs. It holds no heart rate and no nudge."),
        ("Tamper check", "Altered copies of the evidence packet, given to the verifier. Which rules must refuse each copy "
                         "was written down before the check existed."),
        ("Twin", "The person's own software, on their own device. It holds the true heart rate and the secret key, and runs the audit."),
    ]


def glossary(ctx: Context) -> str:
    return '<dl tabindex="0">' + "".join(f"<div><dt>{e(t)}</dt><dd>{e(d)}</dd></div>" for t, d in glossary_terms(ctx)) + "</dl>"


def strip(ctx: Context) -> str:
    return f'<div class="strip" role="note"><div class="in">{e(REAL_NOTICE)}</div></div>' if ctx.real else ""


def foot(ctx: Context) -> str:
    data = "Synthetic persons and real participants (PMData)" if ctx.real else "Synthetic data only"
    return (f"<span>{e(PROTOTYPE_LABEL)}</span>"
            f"<span>Code Apache-2.0 · Documents CC BY 4.0 · {e(data)}</span>")


SYNTHEA_PERSONS = 4


def page_data(site: Path | None, real: bool, cache: bool = True, **build_options) -> dict:
    store = site / "run" / "page_data.json" if cache and site is not None and (site / "run").is_dir() else None
    if store is not None and store.is_file():
        kept = json.loads(store.read_text(encoding="utf-8"))
        if kept.get("real") == real:
            return kept["data"]
    data = pagedata.build(real, SYNTHEA_PERSONS, **build_options)
    if store is not None:
        store.write_text(json.dumps({"real": real, "data": data}, separators=(",", ":")), encoding="utf-8")
    return data


def real_cost(data: dict) -> dict | None:
    ids = [p["id"] for p in data.get("persons", []) if p["source"] == "pmdata"]
    if not ids:
        return None
    spread, squares, days = [], 0.0, 0
    for pid in ids:
        series = data["series"][f"{pid}|real"]
        rate = np.frombuffer(base64.b64decode(series["U"]), dtype="<i2").astype(float)
        shift = np.frombuffer(base64.b64decode(series["combos"]["twolayer|0.5"]["shift"]), dtype="i1").astype(float)
        spread.append(float(rate.std()))
        squares += float((shift ** 2).sum()); days += shift.size
    return {"n": len(ids), "within_sd": float(np.median(spread)), "nudge_rms": math.sqrt(squares / days)}


def render(ctx: Context, data: dict) -> str:
    page = TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    parts = {"/*__FONTS__*/": font_css(), "<!--__STRIP__-->": strip(ctx), "<!--__CLAIMS__-->": claims_section(ctx),
             "<!--__MEANS__-->": means_section(ctx, real_cost(data) if ctx.real else None), "<!--__SEAL__-->": seal_section(ctx),
             "<!--__REPRODUCE__-->": reproduce_section(ctx), "<!--__GLOSSARY__-->": glossary(ctx),
             "<!--__FOOT__-->": foot(ctx), "/*__DATA__*/": payload}
    for marker in parts:
        if page.count(marker) != 1:
            raise SystemExit(f"the template must contain {marker} exactly once")
    return re.sub("|".join(re.escape(k) for k in parts), lambda m: parts[m.group(0)], page)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the page that ``run.py`` opens: one self-contained HTML file.")
    ap.add_argument("--site", default=str(ROOT / "site"), help="the folder of the run; the page is written into it")
    ap.add_argument("--real", action="store_true", help="add the real PMData participants; the page must not be passed on")
    args = ap.parse_args(argv)
    site = Path(args.site)
    if args.real:
        try:
            pmdata.pmdata_dir()
        except ConfigError as err:
            raise SystemExit(f"{err}\nRun scripts/get_real_data.sh first, or build without --real.")
    ctx = load_context(site, real=args.real)
    site.mkdir(parents=True, exist_ok=True)
    out = site / "index.html"
    out.write_text(render(ctx, page_data(site, args.real)), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
