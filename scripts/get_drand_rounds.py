from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from healthtwin.protocol import drand

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."

RELAY = "https://api.drand.sh"
USER_AGENT = "python-urllib drand-rounds"
TIMEOUT_SECONDS = 20
TRIES = 4


def fetch_json(url: str) -> dict:
    last = None
    for attempt in range(TRIES):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as reply:
                return json.loads(reply.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            last = err
            time.sleep(1.5 * (attempt + 1))
    raise SystemExit(f"could not fetch {url}: {last}")


def check_chain(chain: drand.Chain, relay: str) -> None:
    info = fetch_json(f"{relay}/{chain.chain_hash}/info")
    served = (info.get("public_key"), info.get("genesis_time"), info.get("period"), info.get("hash"), info.get("schemeID"))
    pinned = (chain.public_key, chain.genesis_time, chain.period, chain.chain_hash, chain.scheme)
    if served != pinned:
        raise SystemExit(f"the relay describes another chain than the pinned one:\n  served {served}\n  pinned {pinned}")


def midnight_rounds(chain: drand.Chain, end: dt.date, days: int) -> list[tuple[str, int]]:
    out = []
    for back in range(days - 1, -1, -1):
        day = end - dt.timedelta(days=back)
        midnight = dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp()
        out.append((day.isoformat(), chain.first_round_from(midnight)))
    return out


def write_cache(path: Path, chain: drand.Chain, selection: dict, rounds: list[tuple[int, str]]) -> None:
    head = json.dumps({"chain": {"name": chain.name, "chain_hash": chain.chain_hash, "public_key": chain.public_key,
                                 "genesis_time": chain.genesis_time, "period": chain.period, "scheme": chain.scheme},
                       "selection": selection}, indent=1)
    lines = ",\n".join(f'  [{number}, "{sig}"]' for number, sig in rounds)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(head[:-2] + ',\n "rounds": [\n' + lines + "\n ]\n}\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Download a small set of real drand quicknet rounds into the repository.")
    ap.add_argument("--end", required=True, help="last day, YYYY-MM-DD (UTC); must be in the past")
    ap.add_argument("--days", type=int, required=True)
    ap.add_argument("--relay", default=RELAY)
    ap.add_argument("--out", default=str(drand.DEFAULT_CACHE))
    args = ap.parse_args()
    chain = drand.QUICKNET
    end = dt.date.fromisoformat(args.end)
    wanted = midnight_rounds(chain, end, args.days)
    if wanted[0][1] < 1 or chain.time_of(wanted[-1][1]) > time.time():
        raise SystemExit("the days must lie between the start of the chain and now")
    check_chain(chain, args.relay)
    rounds = []
    t0 = time.time()
    for k, (day, number) in enumerate(wanted, start=1):
        doc = fetch_json(f"{args.relay}/{chain.chain_hash}/public/{number}")
        sig_hex = str(doc.get("signature", "")).lower()
        if doc.get("round") != number:
            raise SystemExit(f"asked for round {number}, got {doc.get('round')}")
        try:
            sig = bytes.fromhex(sig_hex)
        except ValueError:
            raise SystemExit(f"round {number}: the signature is not hexadecimal") from None
        if not drand.verify_round(number, sig, chain):
            raise SystemExit(f"round {number} ({day}) does not verify under the pinned public key; nothing was written")
        rounds.append((number, sig_hex))
        if k % 50 == 0 or k == len(wanted):
            print(f"  {k} of {len(wanted)} rounds fetched and verified ({time.time() - t0:.0f} s)", flush=True)
    selection = {"rule": "for each day, the first round published at or after 00:00:00 UTC",
                 "first_day": wanted[0][0], "last_day": wanted[-1][0], "days": len(wanted), "relay": args.relay,
                 "every_round_verified_before_writing": True}
    write_cache(Path(args.out), chain, selection, rounds)
    print(f"wrote {args.out}: {len(rounds)} rounds, {wanted[0][0]} to {wanted[-1][0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
