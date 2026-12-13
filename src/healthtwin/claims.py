from __future__ import annotations

import json
import math
import operator
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_REPO = Path(__file__).resolve().parents[2]
DEFAULT_FILE = _REPO / "configs" / "claims.toml"

KINDS = ("design target", "pre-specified", "equality check")
ROLES = ("target", "reported")
OPS: dict[str, Callable[[Any, Any], bool]] = {
    "<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt, "==": operator.eq}
PROFILES = ("quick", "reproduce")
UNITS = ("share", "groups", "days", "ratio", "multiplier", "count", "flag", "void", "valid")
SUMMARIES = ("each", "highest", "all", "sum")
_SE_BOUND = re.compile(r"^alpha \+ (\d+(?:\.\d+)?)\*se$")
_CLAIM_FIELDS = ("id", "title", "kind", "claim", "measurement", "target", "target_short", "refuted_if", "source",
                 "criteria_written")
_META_FIELDS = ("version", "alpha", "verdict_profile", "verdict_met", "verdict_not_met", "verdict_identical",
                "verdict_differs", "quick_not_measured", "page_note")


class ClaimsError(ValueError):
    pass


@dataclass(frozen=True)
class Check:
    role: str
    label: str
    files: tuple[str, ...]
    path: str
    stats: tuple[str, ...]
    quick: tuple[str, ...]
    cells: tuple[str, ...] = ()
    ratio: tuple[str, ...] = ()
    rows: tuple[str, ...] = ()
    field: str | None = None
    op: str | None = None
    bound: str | None = None
    unit: str = "share"
    summary: str = "each"
    show: tuple[str, ...] = ()
    headline: str | None = None
    lead: tuple[str, ...] = ()
    lead_text: str = ""
    names: tuple[str, ...] = ()

    def stats_in(self, profile: str) -> tuple[str, ...]:
        if profile == "quick":
            return self.quick
        return self.stats if self.stats else ((self.field,) if self.field else ())


@dataclass(frozen=True)
class Claim:
    id: str
    title: str
    kind: str
    claim: str
    measurement: str
    target: str
    target_short: str
    refuted_if: str
    source: str
    criteria_written: str
    criteria_note: str
    checks: tuple[Check, ...]


@dataclass(frozen=True)
class ClaimsFile:
    meta: dict[str, Any]
    claims: tuple[Claim, ...]

    @property
    def alpha(self) -> float:
        return float(self.meta["alpha"])

    @property
    def verdict_profile(self) -> str:
        return self.meta["verdict_profile"]

    def result_files(self) -> tuple[str, ...]:
        seen: list[str] = []
        for claim in self.claims:
            for check in claim.checks:
                seen += [f for f in check.files if f not in seen]
        return tuple(seen)


def parse_bound(text: str, alpha: float, n: int | None) -> float | bool:
    text = text.strip()
    if text in ("true", "false"):
        return text == "true"
    m = _SE_BOUND.match(text)
    if m:
        if not n:
            raise ClaimsError(f"the bound '{text}' needs the number of persons of the entry")
        return alpha + float(m.group(1)) * math.sqrt(alpha * (1 - alpha) / n)
    try:
        return float(text)
    except ValueError:
        raise ClaimsError(f"bound '{text}' is not a number, 'true', 'false' or 'alpha + k*se'") from None


def _check(raw: dict, where: str) -> Check:
    def need(key: str) -> Any:
        if key not in raw:
            raise ClaimsError(f"{where}: '{key}' is missing")
        return raw[key]

    if ("file" in raw) == ("files" in raw):
        raise ClaimsError(f"{where}: give either 'file' or 'files'")
    files = tuple(raw["files"]) if "files" in raw else (raw["file"],)
    kinds = [k for k in ("cells", "ratio", "rows") if k in raw]
    if len(kinds) != 1:
        raise ClaimsError(f"{where}: give exactly one of 'cells', 'ratio' and 'rows'")
    check = Check(role=need("role"), label=need("label"), files=files, path=need("path"),
                  stats=tuple(raw.get("stats", ())), quick=tuple(need("quick")),
                  cells=tuple(raw.get("cells", ())), ratio=tuple(raw.get("ratio", ())),
                  rows=tuple(raw.get("rows", ())), field=raw.get("field"),
                  op=raw.get("op"), bound=None if raw.get("bound") is None else str(raw["bound"]),
                  unit=need("unit"), summary=need("summary"), show=tuple(raw.get("show", ())),
                  headline=raw.get("headline"), lead=tuple(raw.get("lead", ())), lead_text=raw.get("lead_text", ""),
                  names=tuple(raw.get("names", ())))
    if check.unit not in UNITS or check.summary not in SUMMARIES:
        raise ClaimsError(f"{where}: unit must be one of {UNITS} and summary one of {SUMMARIES}")
    if check.headline is not None and check.headline.count("{}") != 1:
        raise ClaimsError(f"{where}: 'headline' holds one '{{}}', the place of the number")
    if check.lead and (not set(check.lead) <= set(check.cells) or check.lead_text.count("{}") != len(check.lead)):
        raise ClaimsError(f"{where}: 'lead' names entries of 'cells', and 'lead_text' holds one '{{}}' for each")
    if check.names and (len(check.names) != len(check.cells) or any(n.count("{}") > 1 for n in check.names)):
        raise ClaimsError(f"{where}: 'names' holds one name for each entry of 'cells', each with at most one '{{}}'")
    if check.summary == "each" and len(check.cells) > 1:
        if not check.names:
            raise ClaimsError(f"{where}: several entries are listed, so each needs a name ('names')")
        if len(check.stats) > 1 and len(check.show) != 1:
            raise ClaimsError(f"{where}: several entries are listed, so 'show' names the one statistic to list")
    if check.role not in ROLES:
        raise ClaimsError(f"{where}: role must be one of {ROLES}")
    if check.ratio and len(check.ratio) != 2:
        raise ClaimsError(f"{where}: 'ratio' names two entries")
    if check.rows and not check.field:
        raise ClaimsError(f"{where}: 'rows' needs 'field'")
    if not check.rows and not check.stats:
        raise ClaimsError(f"{where}: 'stats' is missing")
    if check.role == "target":
        if check.op not in OPS or check.bound is None:
            raise ClaimsError(f"{where}: a target needs 'op' (one of {sorted(OPS)}) and 'bound'")
        parse_bound(check.bound, 0.05, 100)
    unknown = set(raw) - {"role", "label", "file", "files", "path", "stats", "quick", "cells", "ratio", "rows",
                          "field", "op", "bound", "unit", "summary", "show", "headline", "lead", "lead_text", "names"}
    if unknown:
        raise ClaimsError(f"{where}: unknown key(s) {sorted(unknown)}")
    return check


def load(path: str | Path = DEFAULT_FILE) -> ClaimsFile:
    with open(path, "rb") as f:
        doc = tomllib.load(f)
    meta = doc.get("meta", {})
    missing = [k for k in _META_FIELDS if k not in meta]
    if missing:
        raise ClaimsError(f"[meta]: missing {missing}")
    if meta["verdict_profile"] not in PROFILES:
        raise ClaimsError(f"[meta]: verdict_profile must be one of {PROFILES}")
    claims = []
    for raw in doc.get("claim", []):
        where = f"claim '{raw.get('id', '?')}'"
        missing = [k for k in _CLAIM_FIELDS if k not in raw]
        if missing:
            raise ClaimsError(f"{where}: missing {missing}")
        if raw["kind"] not in KINDS:
            raise ClaimsError(f"{where}: kind must be one of {KINDS}")
        checks = tuple(_check(c, f"{where}, check {i + 1}") for i, c in enumerate(raw.get("check", [])))
        if not any(c.role == "target" for c in checks):
            raise ClaimsError(f"{where}: no check with role 'target'")
        claims.append(Claim(**{k: str(raw[k]) for k in _CLAIM_FIELDS},
                            criteria_note=raw.get("criteria_note", ""), checks=checks))
    if not claims:
        raise ClaimsError("the file lists no claim")
    ids = [c.id for c in claims]
    if len(set(ids)) != len(ids):
        raise ClaimsError("claim ids are not unique")
    return ClaimsFile(meta=dict(meta), claims=tuple(claims))


class Results:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._docs: dict[Path, Any] = {}

    def path(self, name: str, profile: str) -> Path:
        return self.root / name if "/" in name else self.root / profile / name

    def read(self, name: str, profile: str) -> Any | None:
        path = self.path(name, profile)
        if path not in self._docs:
            self._docs[path] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        return self._docs[path]


@dataclass
class Item:
    file: str
    entry: str
    stat: str
    value: Any
    n: int | None = None
    bound: float | bool | None = None
    passed: bool | None = None


@dataclass
class CheckResult:
    check: Check
    status: str
    items: list[Item] = field(default_factory=list)
    reason: str = ""

    @property
    def passed(self) -> bool | None:
        if self.check.role != "target" or self.status != "measured":
            return None
        return all(i.passed for i in self.items)

    @property
    def failed(self) -> list[Item]:
        return [i for i in self.items if i.passed is False]


def _dig(doc: Any, path: str) -> Any:
    for part in (p for p in path.split(".") if p):
        doc = doc[part]
    return doc


def _stat(entry: Any, stat: str) -> Any:
    return entry if stat == "value" else entry[stat]


def _n(entry: Any) -> int | None:
    return entry.get("n") if isinstance(entry, dict) else None


def evaluate_check(check: Check, results: Results, profile: str, alpha: float) -> CheckResult:
    stats = check.stats_in(profile)
    if not stats:
        return CheckResult(check, "not measured")
    items: list[Item] = []
    for name in check.files:
        doc = results.read(name, profile)
        if doc is None:
            return CheckResult(check, "missing", reason=f"no results file {name}")
        try:
            table = _dig(doc, check.path)
            if check.rows:
                for prefix in check.rows:
                    rows = [r for r in table if r["attack"].startswith(prefix)]
                    if len(rows) != 1:
                        raise KeyError(f"{len(rows)} rows start with '{prefix}'")
                    items.append(Item(name, rows[0]["attack"], check.field, rows[0][check.field]))
            elif check.ratio:
                top, bottom = (table[c] for c in check.ratio)
                for stat in stats:
                    a, b = _stat(top, stat), _stat(bottom, stat)
                    value = None if a is None or b is None or b == 0 else a / b
                    items.append(Item(name, " / ".join(check.ratio), stat, value))
            else:
                for cell in check.cells:
                    for stat in stats:
                        items.append(Item(name, cell, stat, _stat(table[cell], stat), _n(table[cell])))
        except (KeyError, TypeError, IndexError) as err:
            return CheckResult(check, "missing", reason=f"{name}: field not found ({err})")
    if check.role == "target":
        for item in items:
            item.bound = parse_bound(check.bound, alpha, item.n)
            item.passed = item.value is not None and bool(OPS[check.op](item.value, item.bound))
    return CheckResult(check, "measured", items)


@dataclass
class ClaimResult:
    claim: Claim
    profile: str
    checks: list[CheckResult]

    @property
    def targets(self) -> list[CheckResult]:
        return [c for c in self.checks if c.check.role == "target"]

    @property
    def measured(self) -> list[Item]:
        return [i for c in self.targets if c.status == "measured" for i in c.items]

    @property
    def failed(self) -> list[Item]:
        return [i for c in self.targets for i in c.failed]

    @property
    def complete(self) -> bool:
        return all(c.status == "measured" for c in self.targets)

    @property
    def met(self) -> bool | None:
        return (not self.failed) if self.complete else None

    @property
    def why_not(self) -> str:
        missing = [c.reason for c in self.targets if c.status == "missing"]
        if missing:
            return missing[0]
        return "" if self.complete else "not every target is measured in this profile"


def evaluate(claims: ClaimsFile, results: Results, profile: str) -> list[ClaimResult]:
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}")
    return [ClaimResult(c, profile, [evaluate_check(k, results, profile, claims.alpha) for k in c.checks])
            for c in claims.claims]


def verdict(claims: ClaimsFile, result: ClaimResult) -> str | None:
    if result.profile != claims.verdict_profile or result.met is None:
        return None
    m = claims.meta
    if result.claim.kind == "equality check":
        return m["verdict_identical"] if result.met else m["verdict_differs"]
    return m["verdict_met"] if result.met else m["verdict_not_met"]


def numbers_line(claims: ClaimsFile, result: ClaimResult) -> str:
    measured, failed = result.measured, result.failed
    missing = [c for c in result.targets if c.status == "missing"]
    if missing:
        return f"not available ({missing[0].reason})"
    if not measured:
        return claims.meta["quick_not_measured"] if result.profile == "quick" else "not measured"
    part = "" if result.complete else " (the other targets are " + (
        claims.meta["quick_not_measured"] if result.profile == "quick" else "not measured") + ")"
    equal = result.claim.kind == "equality check"
    n = len(measured)
    numbers, targets = ("number", "its target") if n == 1 else ("numbers", "their targets")
    if not failed:
        return ("identical" if equal else f"{n} of {n} {numbers} within {targets}") + part
    if equal:
        return f"differs in {len(failed)} of {n} comparison{'' if n == 1 else 's'}" + part
    return f"{len(failed)} of {n} {numbers} outside {targets}" + part


def number_text(value: Any, unit: str, n: int | None = None) -> str:
    if value is None:
        return "no median day (under half reach an alarm)" if unit == "days" else "none"
    if unit == "flag":
        return "equal" if value else "differs"
    if unit == "void":
        return "void packet" if value == 0 else f"not void ({number_text(value, 'share')})"
    if unit == "valid":
        return "valid" if value else "not valid"
    if unit == "groups" and n:
        return f"{round(value * n)} of {n} groups"
    if unit in ("share", "groups"):
        pct = 100 * value
        return "100%" if pct == 100 else f"{pct:.1f}%" if pct >= 10 else f"{pct:.2f}%"
    if unit == "days":
        return f"{value:g} days"
    if unit == "ratio":
        return f"{value:.2f}"
    if unit == "multiplier":
        return f"{value:.4f}"
    return f"{value:g}"


def shown_items(result: CheckResult) -> list[Item]:
    check = result.check
    if not check.show or check.summary == "highest" or check.rows:
        return result.items
    have = [s for s in check.show if any(i.stat == s for i in result.items)]
    keep = have or [result.items[-1].stat]
    return [i for i in result.items if i.stat in keep]


def value_text(result: CheckResult) -> str | None:
    if result.status != "measured" or not result.items:
        return None
    check, items = result.check, shown_items(result)
    one = lambda i: number_text(i.value, check.unit, i.n)
    files = len({i.file for i in items})
    if check.summary == "highest":
        top = max((i for i in items if i.value is not None), key=lambda i: i.value)
        return one(top) if len(items) == 1 else f"{one(top)} (highest of {len(items)})"
    if check.summary == "all":
        good = [i for i in items if (i.value == 0 if check.unit == "void" else bool(i.value))]
        if check.unit == "void":
            return "void packet" if len(good) == len(items) else f"void in {len(good)} of {len(items)}"
        if len(items) == 1:
            return "identical" if good else "differs"
        return f"equal in {len(good)} of {len(items)}" + (" files" if files == len(items) else "")
    if check.summary == "sum":
        return f"{sum(i.value for i in items):g}"
    if len(items) == 1 or not check.names:
        return " · ".join(one(i) for i in items) + stand_in_text(result)
    name = dict(zip(check.cells, check.names))
    named = lambda i: name[i.entry].replace("{}", one(i)) if "{}" in name[i.entry] else f"{name[i.entry]} {one(i)}"
    return " · ".join(named(i) for i in items) + stand_in_text(result)


def stand_in_text(result: CheckResult) -> str:
    check = result.check
    stats = {i.stat for i in shown_items(result)}
    if not check.show or check.summary != "each" or stats & set(check.show) or len(stats) != 1:
        return ""
    m = re.match(r"^by_(\d+)d$", stats.pop())
    if not m:
        return ""
    years = int(m.group(1)) / 365
    return f" (within {years:g} year{'' if years == 1 else 's'})"


def lead_text(result: CheckResult) -> str | None:
    check = result.check
    if result.status != "measured" or not check.lead:
        return None
    last = result.items[-1].stat
    by_entry = {i.entry: i for i in result.items if i.stat == last}
    return check.lead_text.format(*(number_text(by_entry[c].value, check.unit, by_entry[c].n) for c in check.lead))


def bound_text(result: CheckResult, alpha: float) -> str | None:
    check = result.check
    if check.role != "target":
        return None
    if check.unit == "void":
        return "must be a void packet"
    if check.unit == "flag":
        return "must be equal"
    if check.unit == "valid":
        return "must be valid"
    sign = {"<=": "at most", ">=": "at least", ">": "above", "<": "below", "==": "equal to"}[check.op]
    m = _SE_BOUND.match(check.bound.strip())
    if m:
        here = next((i for i in result.items if i.bound is not None), None)
        at = "" if here is None else (f", which is {number_text(here.bound, 'share')} with {here.n} "
                                      f"{'groups' if check.unit == 'groups' else 'persons'}")
        return f"{sign} {100 * alpha:g}% + {float(m.group(1)):g} SE{at}"
    value = float(check.bound)
    if check.unit in ("share", "groups"):
        return f"{sign} {100 * value:g}%"
    return f"{sign} {value:g}" + (" days" if check.unit == "days" else "")


def headline_text(result: ClaimResult) -> str | None:
    parts = []
    for c in result.checks:
        text = value_text(c)
        if c.check.headline is not None and text is not None:
            if c.check.summary == "highest":
                text = text.split(" (highest of")[0]
            parts.append(c.check.headline.replace("{}", text))
    return "; ".join(parts) if parts else None


def to_json(claims: ClaimsFile, result: ClaimResult) -> dict:
    return {
        "id": result.claim.id, "kind": result.claim.kind, "profile": result.profile,
        "verdict": verdict(claims, result), "numbers": numbers_line(claims, result),
        "headline": headline_text(result),
        "checks": [{
            "role": c.check.role, "label": c.check.label, "status": c.status, "reason": c.reason,
            "op": c.check.op, "passed": c.passed, "text": value_text(c), "lead": lead_text(c),
            "target": bound_text(c, claims.alpha),
            "items": [{"file": i.file, "entry": i.entry, "stat": i.stat, "value": i.value, "n": i.n,
                       "bound": None if i.bound is None else (i.bound if isinstance(i.bound, bool) else round(i.bound, 6)),
                       "passed": i.passed} for i in c.items],
        } for c in result.checks],
    }
