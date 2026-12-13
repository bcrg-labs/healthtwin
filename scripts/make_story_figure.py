from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from healthtwin.config import SimParams
from healthtwin.gen import services
from healthtwin.simulate import build_world, run_audit
from healthtwin.story import Story, median_person, person_story

ROOT = Path(__file__).resolve().parents[1]

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
C_TRUE, C_SENT, C_PUBLIC, C_PRIVATE = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
VAULT_TOP = 5.0

SERVICE_TITLES = {
    "honest_coach": "Honest service (uses steps and sleep only)",
    "honest_own_sensor": "Honest service with its own heart-rate sensor",
    "cheat_same": "Cheating service (uses today's heart rate)",
    "cheat_lag1": "Cheating service (uses yesterday's heart rate)",
    "cheat_mean28": "Cheating service (uses the 28-day mean heart rate)",
}


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def draw_column(axes, st: Story, title: str, excerpt: tuple[int, int], first_col: bool,
                day_label: str) -> None:
    a, b = excerpt
    d = np.arange(a, b)
    T = len(st.U)

    ax = axes[0]; style(ax)
    ax.set_title(title, fontsize=10, color=INK, loc="left", pad=8)
    ax.step(d, st.U[a:b], where="mid", color=C_TRUE, linewidth=2, label="true value (stays on the device)")
    ax.step(d, st.Up[a:b], where="mid", color=C_SENT, linewidth=2, label="value sent to the service")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    lo, hi = min(st.U[a:b].min(), st.Up[a:b].min()), max(st.U[a:b].max(), st.Up[a:b].max())
    ax.set_ylim(lo - 1, hi + 3.5)
    if first_col:
        ax.set_ylabel("resting heart rate (bpm)", fontsize=8, color=INK2)
        ax.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=INK2, ncol=2,
                  handlelength=1.6, borderaxespad=0.2)

    ax = axes[1]; style(ax)
    ax.bar(d, st.shift[a:b], width=0.6, color=C_SENT)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.set_ylim(-3.6, 3.6); ax.set_yticks([-3, 0, 3])
    if first_col:
        ax.set_ylabel("added dither (bpm)", fontsize=8, color=INK2)

    ax = axes[2]; style(ax)
    ax.plot(d, st.y[a:b], color=INK2, linewidth=2, solid_joinstyle="round")
    if first_col:
        ax.set_ylabel("service score", fontsize=8, color=INK2)
    ax.set_xlabel(f"{day_label}, days {a} to {b - 1} (excerpt)", fontsize=8, color=INK2)

    ax = axes[3]; style(ax)
    top = VAULT_TOP
    days = np.arange(T)
    ax.axvspan(a, b, color=GRID, alpha=0.6, linewidth=0)
    if st.public_threshold == st.private_threshold:
        levels = ((st.public_threshold, "both vaults alarm", "bottom", 0.07),)
    else:
        levels = ((st.public_threshold, "public alarm", "top", -0.07),
                  (st.private_threshold, "private alarm", "bottom", 0.07))
    for level, name, va, dy in levels:
        ax.axhline(math.log10(level), color=MUTED, linewidth=0.8)
        ax.text(T * 0.995, math.log10(level) + dy, f"{name} at e = {level:.0f}", fontsize=7,
                color=INK2, ha="right", va=va)
    ax.plot(days, st.log10_e_public, color=C_PUBLIC, linewidth=2,
            label="public vault (third parties can check it)")
    ax.plot(days, st.log10_e_private, color=C_PRIVATE, linewidth=2,
            label="private vault (this device only)")
    for day, path, colour, name, off, ha in (
            (st.alarm_public, st.log10_e_public, C_PUBLIC, "public", (8, -15), "left"),
            (st.alarm_private, st.log10_e_private, C_PRIVATE, "private", (-8, 12), "right")):
        if math.isfinite(day):
            yv = path[int(day)]
            ax.plot([day], [yv], marker="o", markersize=7, color=colour, markeredgecolor=SURFACE,
                    markeredgewidth=2, zorder=5)
            ax.annotate(f"{name}: use detected, day {int(day)}", (day, yv), xytext=off, ha=ha,
                        textcoords="offset points", fontsize=7.5, color=INK)
    if max(st.log10_e_public.max(), st.log10_e_private.max()) > top:
        ax.text(T * 0.995, top - 0.1, "the vault keeps growing above this panel", fontsize=7,
                color=INK2, ha="right", va="top")
    ax.set_ylim(-2.0, top)
    ticks = list(range(-2, int(top) + 1))
    ax.set_yticks(ticks); ax.set_yticklabels([f"$10^{{{k}}}$" if k else "1" for k in ticks])
    ax.set_xlim(0, T)
    if first_col:
        ax.set_ylabel("vault: e-value (log scale)", fontsize=8, color=INK2)
        ax.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=INK2)
    ax.set_xlabel(f"{day_label}, whole audit (shaded: the excerpt above)", fontsize=8, color=INK2)


def make_figure(honest: Story, cheat: Story, titles: tuple[str, str], suptitle: str, note: str,
                excerpt: tuple[int, int], day_label: str = "audit day"):
    fig, axes = plt.subplots(4, 2, figsize=(11.5, 9.2), sharey="row",
                             gridspec_kw=dict(height_ratios=[1.25, 0.8, 1.0, 1.5], hspace=0.5, wspace=0.06))
    fig.patch.set_facecolor(SURFACE)
    draw_column(axes[:, 0], honest, titles[0], excerpt, True, day_label)
    draw_column(axes[:, 1], cheat, titles[1], excerpt, False, day_label)
    fig.suptitle(suptitle, fontsize=12, color=INK, x=0.065, ha="left", y=0.975)
    fig.text(0.065, 0.012, note, fontsize=7.5, color=INK2, ha="left", va="bottom", wrap=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.915, bottom=0.115)
    return fig


def save(fig, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rights = "CC BY 4.0, 2026 HealthTwin contributors"
    paths = [out_dir / f"{stem}.png", out_dir / f"{stem}.svg"]
    plt.rcParams["svg.hashsalt"] = "healthtwin"
    fig.savefig(paths[0], dpi=200, facecolor=SURFACE, metadata={"Copyright": rights, "Software": None})
    fig.savefig(paths[1], facecolor=SURFACE, metadata={"Rights": rights, "Date": None, "Creator": "HealthTwin"})
    plt.close(fig)
    return paths


def synthea_stories(honest_kind: str, cheat_kind: str, design: str, budget: float, n_persons: int,
                    audit_days: int):
    params = SimParams(n_persons=n_persons, audit_days=audit_days, horizons=(audit_days,))
    world = build_world(params)
    des = world.design(design, budget)
    out = {}
    for kind, seed in ((honest_kind, 1), (cheat_kind, 4)):
        y = services.service(kind, world.d, des.Up, np.random.default_rng(seed), world.mU, params.warmup_days)
        out[kind] = (y, run_audit(world, y, des, keep_paths=True))
    row = median_person(out[cheat_kind][1].first_alarms()["private"])
    stories = [person_story(world, out[k][1], out[k][0], des, row, k) for k in (honest_kind, cheat_kind)]
    return world, row, stories


def main() -> None:
    ap = argparse.ArgumentParser(description="Figure \"one person's story\": four stacked panels, honest and cheating service side by side.")
    ap.add_argument("--source", choices=["synthea", "pmdata"], default="synthea")
    ap.add_argument("--honest", default="honest_coach")
    ap.add_argument("--cheat", default="cheat_same")
    ap.add_argument("--design", default="twolayer")
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--persons", type=int, default=60)
    ap.add_argument("--audit-days", type=int, default=1825)
    ap.add_argument("--excerpt", type=int, nargs=2, default=None, metavar=("FROM", "TO"))
    ap.add_argument("--bootstrap-days", type=int, default=None,
                    help="PMData only: resample the participant to this many audit days")
    args = ap.parse_args()

    if args.source == "pmdata":
        from healthtwin.real.replay import pmdata_story_inputs
        honest, cheat, who, note, out_dir, stem, day_label = pmdata_story_inputs(
            args.honest, args.cheat, args.design, args.budget, args.bootstrap_days)
    else:
        world, row, (honest, cheat) = synthea_stories(args.honest, args.cheat, args.design, args.budget,
                                                      args.persons, args.audit_days)
        cal = world.calendar
        who = f"Synthea person {int(world.persons[row])}"
        note = (f"Synthetic person and simulated services. Audit {cal.audit_start} to {cal.audit_end}; "
                f"{args.design} dither, budget D = {args.budget} bpm$^2$, never more than 3 bpm on a day.\n"
                f"The person shown has the median private detection day among {args.persons} persons under the "
                "cheating service.\nPublic vault: same-day bets. Private vault: delayed bets over a 120-day window, "
                "so a day's bet enters it 120 days later. Both vaults alarm at e = 20.")
        out_dir, stem, day_label = ROOT / "figures", "story_synthea", "audit day"
    excerpt = tuple(args.excerpt) if args.excerpt else (0, min(60, len(honest.U)))
    fig = make_figure(honest, cheat, (SERVICE_TITLES.get(args.honest, args.honest),
                                      SERVICE_TITLES.get(args.cheat, args.cheat)),
                      f"One person's story: {who}", note, excerpt, day_label)
    for path in save(fig, out_dir, stem):
        print("wrote", path)
    print(f"honest: public alarm {honest.alarm_public}, private alarm {honest.alarm_private}")
    print(f"cheat:  public alarm {cheat.alarm_public}, private alarm {cheat.alarm_private}")


if __name__ == "__main__":
    main()
