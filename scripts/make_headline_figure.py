from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
C_HONEST, C_ALARM = "#2a78d6", "#eb6834"
DESIGNS = {"twolayer": ("two-layer (main)", "#6250d6", "o"),
           "white": ("white", "#eda100", "s"),
           "matched": ("matched", "#008300", "^")}
PANELS = (("cheat_same", "Uses today's value"),
          ("cheat_lag1", "Uses yesterday's value"),
          ("cheat_mean28", "Uses the 28-day mean"))
ATTACKS = (("A1", "declares data\nafter seeing\nthe nudge", "A1_naive_timing|public", None),
           ("A3", "sends an input\nafter the\nbeacon", "A3_no_cutoff|public", "A3_with_cutoff|public"),
           ("A4", "withholds the\nvalue on\nchosen days", "A4_pair_all_days|public", None))
GROUP_SIZE = 20


def load(results: Path) -> dict:
    read = lambda name: json.loads((results / name).read_text())["package_profile"]
    e2, e3, e5 = read("e2_frontier.json"), read("e3_framing.json"), read("e5_crowd.json")
    s = e2["setup"]
    if "distortion" not in e2:
        raise SystemExit("e2_frontier.json has no realised dither sizes; run the experiment again")
    last = f"by_{s['horizons'][-1]}d"
    rms = {key: math.sqrt(v["realised_mse"]) for key, v in e2["distortion"].items()}
    curves = {}
    for kind, _ in PANELS:
        for design in DESIGNS:
            for tier in ("public", "private"):
                pts = []
                for budget in s["budgets_bpm2"]:
                    cell = e2["power"][f"D={budget}|{kind}|{design}|{tier}"]
                    if cell["median_day"] is not None:
                        pts.append((rms[f"D={budget}|{design}"], cell["median_day"]))
                curves[(kind, design, tier)] = pts
    c5 = e5["setup"]
    group = e5["crowd"].get(f"cheat_same|group{GROUP_SIZE}")
    framing = []
    for name, label, naive, sealed in ATTACKS:
        a = e3["attacks"]
        framing.append((name, label, a[naive][f"by_{e3['setup']['horizons'][-1]}d"],
                        0.0 if sealed is None else a[sealed][f"by_{e3['setup']['horizons'][-1]}d"]))
    return {"setup": s, "last": last, "rms": rms, "curves": curves,
            "group": None if group is None or group["median_day"] is None else
            (rms[f"D={c5['budget_bpm2']}|{c5['design']}"], group["median_day"]),
            "framing": framing, "n_framing": e3["setup"]["n_persons"]}


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def make(data: dict):
    s = data["setup"]
    T = s["audit_days"]
    fig = plt.figure(figsize=(12.6, 5.0), facecolor=SURFACE)
    grid = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.44, 0.72], wspace=0.1)
    xs = sorted(data["rms"].values())
    xlim = (xs[0] - 0.09, xs[-1] + 0.09)
    years = f"{round(T / 365)} year{'s' if round(T / 365) != 1 else ''}"
    lowest = min([y for pts in data["curves"].values() for _, y in pts] + ([data["group"][1]] if data["group"] else []) + [50])
    ticks = [v for v in (3, 10, 30, 100, 300, 1000, 3000) if lowest * 0.6 <= v <= T * 1.25]
    axes = []
    for col, (kind, title) in enumerate(PANELS):
        ax = fig.add_subplot(grid[0, col], sharey=axes[0] if axes else None)
        axes.append(ax); style(ax)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left", pad=8)
        ax.set_yscale("log"); ax.set_ylim(lowest * 0.6, T * 1.25); ax.set_xlim(*xlim)
        ax.set_yticks(ticks); ax.set_yticklabels([f"{v:,}" for v in ticks])
        ax.minorticks_off()
        ax.axhline(T, color=INK2, linewidth=1, linestyle=(0, (2, 3)))
        ax.set_xlabel("realised RMS dither (bpm)", fontsize=8.5, color=INK2)
        if col == 0:
            ax.set_ylabel("median detection day (log scale)", fontsize=8.5, color=INK2)
            ax.text(xlim[1], T * 1.04, f"end of the audit ({years})", fontsize=7.5, color=INK2, ha="right", va="bottom")
        else:
            ax.tick_params(labelleft=False)
        drawn = {"public": 0, "private": 0}
        for design, (_, colour, marker) in DESIGNS.items():
            for tier, dash in (("private", "-"), ("public", (0, (4, 2.5)))):
                pts = data["curves"][(kind, design, tier)]
                if not pts:
                    continue
                drawn[tier] += 1
                x, y = zip(*pts)
                ax.plot(x, y, color=colour, linewidth=2, linestyle=dash, marker=marker, markersize=6,
                        markeredgecolor=SURFACE, markeredgewidth=1.2, solid_capstyle="round", clip_on=False)
        if drawn["public"] == 0:
            ax.text(0.5, 0.06, f"public tier: fewer than half of the\npersons detected within {years}",
                    transform=ax.transAxes, fontsize=8, color=INK2, ha="center", va="bottom")
        if col == 0 and data["group"] is not None:
            gx, gy = data["group"]
            ax.plot([gx], [gy], marker="D", markersize=8, color=INK, markeredgecolor=SURFACE, markeredgewidth=1.2,
                    linestyle="none", clip_on=False)
            ax.annotate(f"registered group of {GROUP_SIZE},\npublic: day {gy}", (gx, gy), xytext=(9, -2),
                        textcoords="offset points", fontsize=8, color=INK, va="center")

    ax = fig.add_subplot(grid[0, 4]); style(ax)
    ax.grid(False)
    ax.set_title("Framing an honest service", fontsize=10.5, color=INK, loc="left", pad=8)
    h = 0.34
    for i, (name, label, naive, sealed) in enumerate(data["framing"]):
        y = len(data["framing"]) - 1 - i
        ax.barh(y + h / 2 + 0.02, naive, height=h, color=C_ALARM)
        ax.barh(y - h / 2 - 0.02, max(sealed, 0.004), height=h, color=C_HONEST)
        ax.text(naive + 0.02, y + h / 2 + 0.02, f"{100 * naive:.0f}%", fontsize=9, color=INK, va="center", fontweight="bold")
        ax.text(max(sealed, 0.004) + 0.02, y - h / 2 - 0.02,
                f"{100 * sealed:.0f}%" + ("" if sealed else " (packet void)"), fontsize=9, color=INK, va="center",
                fontweight="bold")
        ax.text(-0.03, y, label, fontsize=8, color=INK2, ha="right", va="center", linespacing=1.15)
    ax.set_xlim(0, 1.22); ax.set_ylim(-0.6, len(data["framing"]) - 0.4)
    ax.set_yticks([]); ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0%", "50%", "100%"])
    ax.set_xlabel("persons whose audit convicts it\n(public tier)", fontsize=8.5, color=INK2)
    ax.legend(handles=[Line2D([], [], color=C_ALARM, linewidth=7, label="without the rule"),
                       Line2D([], [], color=C_HONEST, linewidth=7, label="sealed protocol")],
              loc="upper right", bbox_to_anchor=(1.0, -0.27), ncol=2, fontsize=8.5, frameon=False, labelcolor=INK2,
              handlelength=1.2, columnspacing=1.4)

    designs = [Line2D([], [], color=c, marker=m, linewidth=2, markersize=6, markeredgecolor=SURFACE, label=name)
               for name, c, m in DESIGNS.values()]
    tiers = [Line2D([], [], color=INK2, linewidth=2, label="private (the person's own device)"),
             Line2D([], [], color=INK2, linewidth=2, linestyle=(0, (4, 2.5)), label="public (provable to others)")]
    look = dict(loc="lower left", fontsize=8.5, frameon=False, labelcolor=INK2, columnspacing=1.6, handlelength=2.6,
                title_fontsize=8.5, alignment="left")
    fig.legend(handles=designs, bbox_to_anchor=(0.05, 0.0), ncol=3, title="dither design", **look)
    fig.legend(handles=tiers, bbox_to_anchor=(0.36, 0.0), ncol=2, title="tier", **look)
    fig.suptitle("A larger dither is detected sooner; only same-day use can be proven to others",
                 fontsize=12.5, color=INK, x=0.055, ha="left", y=0.975)
    fig.text(0.055, 0.905, f"{s['n_persons']} synthetic persons ({s['population']}), simulated services, "
             f"{T:,} audit days, budgets D = {', '.join(str(b) for b in s['budgets_bpm2'])} bpm$^2$. "
             "A cell with no median within the audit has no point.", fontsize=8.5, color=INK2, ha="left")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.26)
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Headline figure: how much dither buys how fast a detection.")
    ap.add_argument("--results", default=str(ROOT / "results" / "reproduce"))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    args = ap.parse_args()
    for path in save(make(load(Path(args.results))), Path(args.out), "headline"):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
