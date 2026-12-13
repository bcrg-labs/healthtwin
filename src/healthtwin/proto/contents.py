from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator

from healthtwin.protocol import packet_v2

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."

RECORD_FILE = "on_device_record.json"

IN_THE_PACKET = (
    ("The commitment, and the registry's signed statement of when it arrived", ("commitment", "registration")),
    ("The design of the nudge, its budget and the parameters of the protocol", ("design", "budget", "params")),
    ("The public keys of the twin and of the service, and the name of the beacon chain",
     ("vrf_public_key", "service_public_key", "chain_hash")),
    ("Declared steps and sleep; calendar and weather", ("declared", "public")),
    ("The service's scores", ("outputs",)),
    ("For every audit day: the drand round with its signature, the VRF proof, the receipt, the cut-off statement "
     "and the order of the messages", ("days", "close_seq", "proofs_released_on_day")),
    ("One number that comes from the heart rate: the committed filter value", ("matched_unit_var",)),
    ("The version of the packet and its prototype label", ("version", "label")),
)

NOT_IN_THE_PACKET = (
    ("The true heart rate", "true_heart_rate"),
    ("The heart rate that was sent", "sent_heart_rate"),
    ("The nudge", "nudge"),
)


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def numeric_series(node: Any, where: str = "") -> Iterator[tuple[str, list[float]]]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield from numeric_series(value, f"{where}.{key}" if where else key)
    elif isinstance(node, list) and len(node) > 1:
        if all(_number(v) for v in node):
            yield where, [float(v) for v in node]
        elif all(isinstance(v, dict) for v in node):
            for key in sorted({k for v in node for k in v}):
                column = [v.get(key) for v in node]
                if all(_number(x) for x in column):
                    yield f"{where}[].{key}", [float(x) for x in column]
                else:
                    for k, v in enumerate(node):
                        yield from numeric_series(v.get(key), f"{where}[{k}].{key}")
        else:
            for k, v in enumerate(node):
                yield from numeric_series(v, f"{where}[{k}]")


def check(packet: dict, record: dict) -> dict:
    A0, T = record["warmup_days"], record["audit_days"]
    series = list(numeric_series(packet))
    found, absent = [], {}
    for _, name in NOT_IN_THE_PACKET:
        secret = [float(v) for v in record[name]]
        parts = {"every day": secret, "the audit days": secret[A0:A0 + T], "the warm-up days": secret[:A0]}
        hits = [{"series": name, "part": part, "in_the_packet_at": where}
                for part, values in parts.items() for where, mine in series if mine == values]
        found += hits
        absent[name] = not hits
    listed = [f for _, fields in IN_THE_PACKET for f in fields]
    return {
        "label": packet_v2.LABEL,
        "packet_fields": sorted(packet),
        "every_field_is_listed_once": sorted(listed) == sorted(packet) and len(set(listed)) == len(listed),
        "series_of_numbers_in_the_packet": len(series),
        "numbers_in_those_series": sum(len(values) for _, values in series),
        "absent": absent,
        "found": found,
        "nothing_of_the_record_is_in_the_packet": not found,
        "derived_from_the_heart_rate": list(packet_v2.FIELDS_DERIVED_FROM_U),
        "committed_filter_value": packet.get("matched_unit_var"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="What an evidence packet holds, and a check that it does not hold the heart rate.")
    ap.add_argument("--run", required=True, help="the folder of a prototype run: packet.json and the twin's record")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    folder = Path(args.run)
    packet = json.loads((folder / "packet.json").read_text(encoding="utf-8"))
    record = json.loads((folder / RECORD_FILE).read_text(encoding="utf-8"))
    doc = check(packet, record)
    Path(args.out).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(packet_v2.LABEL)
    print(f"{doc['series_of_numbers_in_the_packet']} series of numbers in the packet "
          f"({doc['numbers_in_those_series']} numbers); none of them is the true heart rate, the heart rate that was "
          f"sent or the nudge" if not doc["found"] else f"FOUND in the packet: {doc['found']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
