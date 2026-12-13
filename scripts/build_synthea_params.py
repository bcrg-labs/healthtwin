from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

import pandas as pd

from healthtwin.config import SYNTHEA_DIR_VAR, data_dir

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = {
    "patients": ["Id", "BIRTHDATE", "DEATHDATE", "GENDER"],
    "conditions": ["START", "STOP", "PATIENT", "CODE", "DESCRIPTION"],
    "medications": ["START", "STOP", "PATIENT", "CODE", "DESCRIPTION"],
    "encounters": ["Id", "START", "PATIENT", "ENCOUNTERCLASS", "REASONDESCRIPTION"],
    "observations": ["DATE", "PATIENT", "CODE", "DESCRIPTION", "VALUE", "UNITS"],
}


def log(*a: object) -> None:
    print(*a, flush=True)


def find_tables(batch: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for name in REQUIRED:
        hits = sorted(batch.rglob(f"{name}.csv"))
        if len(hits) != 1:
            raise SystemExit(f"expected exactly one {name}.csv under the batch, found {len(hits)}")
        found[name] = hits[0]
    return found


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(batch: Path, tables: dict[str, Path]) -> dict[str, str]:
    sums_file = batch / "SHA256SUMS"
    if not sums_file.is_file():
        raise SystemExit("the batch has no SHA256SUMS file; refusing to continue")
    listed = {}
    for line in sums_file.read_text().splitlines():
        digest, _, rel = line.strip().partition("  ")
        if rel:
            listed[rel.lstrip("*")] = digest
    out = {}
    for name, path in tables.items():
        rel = path.relative_to(batch).as_posix()
        got = sha256_of(path)
        if listed.get(rel) != got:
            raise SystemExit(f"checksum mismatch for {rel}")
        out[rel] = got
    return out


def read_table(path: Path, name: str) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    missing = [c for c in REQUIRED[name] if c not in header]
    if missing:
        raise SystemExit(f"{name}.csv has no column(s) {missing}; its header is {header}")
    return pd.read_csv(path, usecols=REQUIRED[name], dtype=str)


def to_day(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, format="ISO8601").dt.tz_localize(None).dt.normalize()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the small derived Synthea tables that are committed to the repository.")
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--map", default=str(ROOT / "configs" / "synthea_map.toml"))
    args = ap.parse_args()

    batch = data_dir(SYNTHEA_DIR_VAR)
    with open(args.map, "rb") as f:
        cfg = tomllib.load(f)
    tables = find_tables(batch)
    digests = verify_checksums(batch, tables)
    log(f"found and verified {len(tables)} tables:", ", ".join(sorted(digests)))
    manifest = json.loads((batch / "manifest.json").read_text()) if (batch / "manifest.json").is_file() else {}

    adult_on = pd.Timestamp(cfg["cohort"]["adult_on"])
    alive_through = pd.Timestamp(cfg["cohort"]["alive_through"])
    audit_end = pd.Timestamp(cfg["calendar"]["audit_end"])
    events_from = pd.Timestamp(cfg["calendar"]["events_from"])

    pat = read_table(tables["patients"], "patients")
    pat["birth"] = to_day(pat["BIRTHDATE"]); pat["death"] = to_day(pat["DEATHDATE"])
    age = (adult_on - pat["birth"]).dt.days / 365.25
    keep = (age >= cfg["cohort"]["min_age_years"]) & (pat["death"].isna() | (pat["death"] > alive_through))
    cohort = pat[keep].sort_values("Id").reset_index(drop=True)
    cohort["person"] = range(len(cohort))
    log(f"patients: {len(pat)}; cohort (age >= {cfg['cohort']['min_age_years']} on {adult_on.date()}, "
        f"alive through {alive_through.date()}): {len(cohort)}")
    person_of = dict(zip(cohort["Id"], cohort["person"]))
    death_of = dict(zip(pat["Id"], pat["death"]))

    def cohort_rows(df: pd.DataFrame, date_col: str, label: str) -> pd.DataFrame:
        df = df.copy()
        df["day"] = to_day(df[date_col])
        death = df["PATIENT"].map(death_of)
        after = death.notna() & (df["day"] > death)
        log(f"{label}: {len(df)} rows; dated after death and dropped: {int(after.sum())}")
        df = df[~after & df["PATIENT"].isin(person_of)].copy()
        df["person"] = df["PATIENT"].map(person_of)
        return df

    events = []

    med = read_table(tables["medications"], "medications")
    med["stop_day"] = to_day(med["STOP"])
    bad = med["stop_day"].notna() & (med["stop_day"] < to_day(med["START"]))
    log(f"medications: STOP before START and dropped: {int(bad.sum())}")
    med = cohort_rows(med[~bad], "START", "medications")
    pattern = "|".join(re.escape(x) for x in cfg["beta_blocker"]["ingredients"])
    bb = med[med["DESCRIPTION"].str.contains(pattern, case=False, na=False)]
    log("beta-blocker products matched in the file:")
    for desc, n in bb.groupby("DESCRIPTION")["person"].nunique().sort_values(ascending=False).items():
        log(f"    {n:4d} persons  {desc}")
    first = bb.groupby("person")["day"].min()
    still = bb.groupby("person")["stop_day"].apply(lambda s: s.isna().any())
    stop = bb.groupby("person")["stop_day"].max()
    for person, day in first.items():
        if day <= audit_end:
            events.append((person, "beta_blocker", day, pd.NaT if still[person] else stop[person], ""))
    log(f"beta blocker: {len(first)} persons; with an open prescription: {int(still.sum())}")

    con = cohort_rows(read_table(tables["conditions"], "conditions"), "START", "conditions")
    con["stop_day"] = to_day(con["STOP"])
    for name, spec in cfg["conditions"].items():
        rows = con[con["CODE"].isin(spec["codes"]) & (con["day"] <= audit_end)]
        log(f"condition {name}: codes {spec['codes']} -> "
            f"{sorted(rows['DESCRIPTION'].unique())}; {rows['person'].nunique()} persons")
        for r in rows.itertuples():
            events.append((r.person, name, r.day, r.stop_day, ""))

    enc = cohort_rows(read_table(tables["encounters"], "encounters"), "START", "encounters")
    wanted = {x.lower() for x in cfg["illness"]["infection_reasons"]}
    inf = enc[enc["REASONDESCRIPTION"].str.lower().isin(wanted) & (enc["day"] >= events_from)
              & (enc["day"] <= audit_end)]
    missing = wanted - set(inf["REASONDESCRIPTION"].str.lower())
    if missing:
        log(f"note: infection reasons not found in the file: {sorted(missing)}")
    inf = inf.drop_duplicates(["person", "day"])
    for r in inf.itertuples():
        events.append((r.person, "infection_visit", r.day, pd.NaT, ""))
    log(f"infection visits from {events_from.date()}: {len(inf)} person-days, {inf['person'].nunique()} persons")

    obs = read_table(tables["observations"], "observations")
    code = cfg["obesity"]["bmi_loinc"]
    bmi = obs[obs["CODE"] == code]
    log(f"BMI: code {code} is described in the file as {sorted(bmi['DESCRIPTION'].unique())} "
        f"with units {sorted(bmi['UNITS'].dropna().unique())}")
    bmi = cohort_rows(bmi, "DATE", "BMI observations")
    bmi["value"] = pd.to_numeric(bmi["VALUE"], errors="coerce")
    bmi = bmi.dropna(subset=["value"])
    birth_of = dict(zip(cohort["person"], cohort["birth"]))
    adult = (bmi["day"] - bmi["person"].map(birth_of)).dt.days / 365.25 >= cfg["cohort"]["min_age_years"]
    bmi = bmi[adult & (bmi["day"] <= audit_end)].sort_values(["person", "day"])
    bmi = bmi.drop_duplicates(["person", "day"], keep="last")
    recent = bmi[bmi["day"] >= events_from]
    older = bmi[bmi["day"] < events_from].groupby("person").tail(1)
    bmi = pd.concat([older, recent]).sort_values(["person", "day"])
    for r in bmi.itertuples():
        events.append((r.person, "bmi", r.day, pd.NaT, f"{r.value:.1f}"))
    log(f"adult BMI rows kept: {len(bmi)}; persons with at least one: {bmi['person'].nunique()} of {len(cohort)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    header = [
        "# SPDX-FileCopyrightText: 2026 HealthTwin contributors",
        "# SPDX-License-Identifier: CC-BY-4.0",
        "# Derived from a Synthea batch by scripts/build_synthea_params.py. Synthetic persons only.",
        f"# Synthea {manifest.get('syntheaVersion', '?')}, seed {manifest.get('seed', '?')}, "
        f"clinician seed {manifest.get('clinicianSeed', '?')}, population {manifest.get('population', '?')}, "
        f"state {manifest.get('state', '?')}, reference date {manifest.get('referenceDate', '?')}",
        "# Command: python scripts/build_synthea_params.py",
        f"# Cohort: age >= {cfg['cohort']['min_age_years']} on {adult_on.date()}, alive through {alive_through.date()}",
        "# SHA-256 of the source CSV files:",
    ] + [f"#   {digest}  {rel}" for rel, digest in sorted(digests.items())]

    params = cohort[["person", "Id", "birth", "GENDER"]].rename(
        columns={"Id": "synthea_id", "birth": "birthdate", "GENDER": "gender"})
    params["birthdate"] = params["birthdate"].dt.strftime("%Y-%m-%d")
    ev = pd.DataFrame(events, columns=["person", "kind", "start", "stop", "value"])
    ev["start"] = pd.to_datetime(ev["start"]).dt.strftime("%Y-%m-%d")
    ev["stop"] = pd.to_datetime(ev["stop"]).dt.strftime("%Y-%m-%d").fillna("")
    ev = ev.sort_values(["person", "kind", "start", "stop"]).reset_index(drop=True)
    for name, df in (("synthea_params.csv", params), ("synthea_events.csv", ev)):
        with open(out / name, "w", newline="") as f:
            f.write("\n".join(header) + "\n")
            df.to_csv(f, index=False, lineterminator="\n")
        log(f"wrote {name}: {len(df)} rows, {(out / name).stat().st_size} bytes")
    log("events by kind:", ev["kind"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    sys.exit(main())
