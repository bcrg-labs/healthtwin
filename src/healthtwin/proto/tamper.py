from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable

from healthtwin.dither import vrf
from healthtwin.protocol import packet_v2
from healthtwin.protocol.commit import commitment_to_public_key

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."

_REPO = Path(__file__).resolve().parents[3]
SPEC = _REPO / "configs" / "tamper.toml"
_COPY_FIELDS = ("id", "title", "alteration", "attack", "attack_id", "protocol", "rules", "names_day")


class TamperError(ValueError):
    pass


def load_spec(path: str | Path = SPEC) -> dict:
    with open(path, "rb") as f:
        spec = tomllib.load(f)
    meta, copies = spec.get("meta", {}), spec.get("copy", [])
    if meta.get("altered_day") != "middle":
        raise TamperError("[meta]: altered_day must be 'middle' (audit day floor(T / 2))")
    if meta.get("copies") != len(copies) or not copies:
        raise TamperError("[meta]: 'copies' must be the number of [[copy]] entries")
    for c in copies:
        missing = [k for k in _COPY_FIELDS if k not in c]
        if missing:
            raise TamperError(f"copy '{c.get('id', '?')}': missing {missing}")
        if c["id"] not in ALTERATIONS:
            raise TamperError(f"copy '{c['id']}': no alteration of that name; known: {sorted(ALTERATIONS)}")
        if not c["rules"] or not all(re.fullmatch(r"R\d+", r) for r in c["rules"]):
            raise TamperError(f"copy '{c['id']}': 'rules' lists the rules that must refuse it, as R1 to R11")
    if len({c["id"] for c in copies}) != len(copies):
        raise TamperError("copy ids are not unique")
    return spec


def altered_day(doc: dict) -> dict[str, int]:
    days = len(doc["days"])
    audit_day = days // 2
    if audit_day < 2:
        raise TamperError(f"a packet of {days} audit days has no middle day with a day before it")
    index = audit_day - 1
    return {"audit_day": audit_day, "index": index, "day_number": int(doc["days"][index]["day"])}


def _set(node: dict | list, key: str | int, value: Any, name: str) -> dict:
    before = node[key]
    node[key] = value
    return {"field": name, "before": before, "after": value}


def forged_round(doc: dict, i: int) -> list[dict]:
    signature = bytearray(bytes.fromhex(doc["days"][i]["round_signature"]))
    signature[20] ^= 1
    return [_set(doc["days"][i], "round_signature", signature.hex(), f"days[{i}].round_signature")]


def round_of_the_day_before(doc: dict, i: int) -> list[dict]:
    before = doc["days"][i - 1]
    return [_set(doc["days"][i], key, before[key], f"days[{i}].{key}") for key in ("round", "round_signature")]


def withheld_day(doc: dict, i: int) -> list[dict]:
    return [_set(doc["days"][i], "shared_received", False, f"days[{i}].shared_received"),
            _set(doc["days"][i], "shared_seq", None, f"days[{i}].shared_seq")]


def edited_score(doc: dict, i: int) -> list[dict]:
    t = doc["days"][i]["day"]
    return [_set(doc["outputs"], t, doc["outputs"][t] + 1.0, f"outputs[{t}]")]


def small_order_key(doc: dict, i: int) -> list[dict]:
    identity = vrf._encode(vrf.IDENTITY)
    commitment = commitment_to_public_key(identity, doc["design"], doc["budget"], doc["matched_unit_var"])
    return [_set(doc, "vrf_public_key", identity.hex(), "vrf_public_key"),
            _set(doc, "commitment", commitment.hex(), "commitment")]


ALTERATIONS: dict[str, Callable[[dict, int], list[dict]]] = {
    "forged_round": forged_round, "round_of_the_day_before": round_of_the_day_before,
    "withheld_day": withheld_day, "edited_score": edited_score, "small_order_key": small_order_key}


def make_copies(packet_text: str, spec: dict, folder: str | Path) -> list[dict]:
    folder = Path(folder)
    day = altered_day(json.loads(packet_text))
    made = []
    for copy_id in ["unaltered"] + [c["id"] for c in spec["copy"]]:
        doc = json.loads(packet_text)
        changes = [] if copy_id == "unaltered" else ALTERATIONS[copy_id](doc, day["index"])
        path = folder / f"{copy_id}.json"
        packet_v2.EvidencePacketV2.from_json(json.dumps(doc)).write(path)
        made.append({"id": copy_id, "path": path, "changes": changes})
    return made


def ask_the_verifier(path: str) -> dict:
    res = packet_v2.verify(packet_v2.EvidencePacketV2.read(path))
    return {"valid": bool(res.valid), "e_value": float(res.e_value), "violations": list(res.violations)}


def _rule_number(rule: str) -> int:
    return int(rule[1:])


def judge(copy: dict, said: dict, day_number: int) -> dict:
    violations = said["violations"]
    rules = sorted({v.split()[0] for v in violations}, key=_rule_number)
    names_only_the_day = bool(violations) and all(re.match(rf"R\d+ day {day_number}:", v) for v in violations)
    refused = not said["valid"] and said["e_value"] == 0.0
    as_specified = (refused and rules == sorted(copy["rules"], key=_rule_number)
                    and (names_only_the_day or not copy["names_day"])
                    and ("message" not in copy or any(copy["message"] in v for v in violations)))
    return {"refused": refused, "e_value": said["e_value"], "rules": rules, "violations": violations,
            "names_only_the_altered_day": names_only_the_day if copy["names_day"] else None,
            "as_specified": bool(as_specified)}


def check(packet_path: str | Path, spec_path: str | Path = SPEC, expected_e: float | None = None,
          workers: int | None = None) -> dict:
    spec = load_spec(spec_path)
    text = Path(packet_path).read_text(encoding="utf-8")
    doc = json.loads(text)
    day = altered_day(doc)
    with tempfile.TemporaryDirectory(prefix="healthtwin-tamper-") as folder:
        copies = make_copies(text, spec, folder)
        paths = [str(c["path"]) for c in copies]
        n = min(len(paths), os.cpu_count() or 1) if workers is None else workers
        if n > 1:
            with ProcessPoolExecutor(max_workers=n) as pool:
                said = list(pool.map(ask_the_verifier, paths))
        else:
            said = [ask_the_verifier(p) for p in paths]
    unaltered = dict(said[0], equals_healthtwin_verify=None if expected_e is None else said[0]["e_value"] == expected_e)
    rows = []
    for c, made, verdict in zip(spec["copy"], copies[1:], said[1:]):
        rows.append({"id": c["id"], "title": c["title"], "attack_id": c["attack_id"], "attack": c["attack"],
                     "alteration": c["alteration"], "protocol": c["protocol"], "changes": made["changes"],
                     "expected_rules": c["rules"], **judge(c, verdict, day["day_number"])})
    return {
        "label": packet_v2.LABEL,
        "definitions": "configs/tamper.toml",
        "definitions_sha256": hashlib.sha256(Path(spec_path).read_bytes()).hexdigest(),
        "packet_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "verifier": spec["meta"]["verifier"],
        "audit_days": len(doc["days"]),
        "altered_day": {"audit_day": day["audit_day"], "day_number": day["day_number"], "rule": "floor(T / 2)"},
        "unaltered": unaltered,
        "unaltered_valid": bool(unaltered["valid"] and unaltered["equals_healthtwin_verify"] is not False),
        "copies": rows,
        "refused": sum(r["refused"] for r in rows),
        "refused_as_specified": sum(r["as_specified"] for r in rows),
        "of": len(rows),
    }


def lines(doc: dict) -> list[str]:
    out = [f"altered day: audit day {doc['altered_day']['audit_day']} of {doc['audit_days']} "
           f"(day {doc['altered_day']['day_number']} in the packet)"]
    for k, r in enumerate(doc["copies"], start=1):
        said = ("refused, " + ", ".join(r["rules"])) if r["refused"] else "ACCEPTED"
        out.append(f"  {k}. {r['title']}: {said}; expected {', '.join(r['expected_rules'])}: "
                   + ("as specified" if r["as_specified"] else "NOT as specified"))
    u = doc["unaltered"]
    same = "" if u["equals_healthtwin_verify"] is None else (
        ", the e-value of healthtwin verify" if u["equals_healthtwin_verify"] else ", NOT the e-value of healthtwin verify")
    out.append(f"  unaltered copy: {'valid' if u['valid'] else 'REFUSED'}, public e-value {u['e_value']:.4g}{same}")
    out.append(f"{doc['refused_as_specified']} of {doc['of']} altered copies refused as specified")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The tamper check: altered copies of an evidence packet, given to the verifier.")
    ap.add_argument("--packet", required=True, help="the evidence packet (version 2)")
    ap.add_argument("--out", required=True, help="the file for the verdicts")
    ap.add_argument("--verdict", help="the file written by `healthtwin verify --json` for the same packet; the "
                                      "unaltered copy must give its e-value")
    ap.add_argument("--workers", type=int, default=None, help="processes; 0 keeps everything in one")
    args = ap.parse_args(argv)
    expected = None
    if args.verdict:
        expected = json.loads(Path(args.verdict).read_text(encoding="utf-8"))["e_value"]
    print(packet_v2.LABEL, flush=True)
    doc = check(args.packet, expected_e=expected, workers=args.workers)
    Path(args.out).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print("\n".join(lines(doc)))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
