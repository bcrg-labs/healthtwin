from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(text) -> str:
    return str("" if text is None else text).replace("|", "\\|").replace("\n", " ")


def summary(manifest: dict) -> list[str]:
    git, v = manifest["git"], manifest["versions"]
    commit = (git.get("commit") or "not a git checkout")[:12] + (" (uncommitted changes)" if git.get("dirty") else "")
    out = [f"## HealthTwin: `{manifest['command']}`", "",
           f"Run {manifest['status']}; {manifest['profile']} profile ({manifest.get('profile_size', '')}); "
           f"{manifest['seconds']:.0f} s; commit {commit}; Python {v['python']}, numpy {v['numpy']}, "
           f"scipy {v['scipy']}; {v['platform']}.", ""]
    claims = manifest.get("claims") or []
    if claims:
        out += ["| # | Claim | Kind | Verdict | Verdict from | This run |", "| --- | --- | --- | --- | --- | --- |"]
        for k, c in enumerate(claims, start=1):
            mine = c.get("this_run") or {}
            out.append(f"| {k} | {cell(c['title'])} | {cell(c['kind'])} | {cell(c['verdict'] or 'no verdict')} | "
                       f"{cell(c['verdict_from'])} | {cell(mine.get('headline') or mine.get('numbers'))} |")
        out.append("")
    proto, tamper, rerun = manifest.get("prototype"), manifest.get("tamper_check"), manifest.get("rerun_check")
    if proto:
        eq = proto.get("equality") or {}
        out.append(f"- Prototype: evidence packet {'valid' if proto['packet_valid'] else 'NOT valid'}, "
                   f"{proto['audit_days']} audit days"
                   + (f"; against the code of the experiments, on this machine: {eq['numbers_compared']:,} numbers compared, "
                      f"{'all equal' if eq['all_equal'] else str(eq['numbers_differing']) + ' DIFFER'}" if eq else "") + ".")
    if tamper:
        out.append(f"- Tamper check: {tamper['refused_as_specified']} of {tamper['of']} altered copies refused as specified; "
                   f"the unaltered copy is {'valid' if tamper['unaltered_valid'] else 'NOT valid'}.")
    if rerun:
        out.append(f"- Re-run check, experiments against the committed {rerun['profile']} results: {rerun['summary']}.")
        if rerun.get("prototype_files"):
            out.append(f"- Re-run check, prototype files against the committed ones: {rerun['prototype_files']['summary']}.")
        out.append("- A difference in the re-run check tells about the platform (the last digits of floating-point "
                   "results can differ between systems) and is not a failure.")
    out += ["", "The page of this run is in the artifact of this job: unpack it and open `site/index.html`."]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="A run of ``run.py`` in a few lines of Markdown, read from its manifest.")
    ap.add_argument("--site", default=str(ROOT / "site"), help="the folder of the run")
    args = ap.parse_args(argv)
    path = Path(args.site) / "run_manifest.json"
    if path.is_file():
        lines = summary(json.loads(path.read_text(encoding="utf-8")))
    else:
        lines = ["## HealthTwin", "", "The run wrote no manifest, so there is nothing to summarise. See the log of the step before."]
    sys.stdout.buffer.write(("\n".join(lines) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
