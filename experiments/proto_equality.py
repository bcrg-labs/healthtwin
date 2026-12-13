from __future__ import annotations

import argparse
import json
from pathlib import Path

from healthtwin.proto import equality


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Does the prototype compute what the experiments compute? Every number, compared.")
    ap.add_argument("--run", action="append", required=True, help="the folder of a finished prototype run; may be repeated")
    ap.add_argument("--out", required=True, help="the file for the comparison")
    args = ap.parse_args(argv)
    print(equality.LABEL, flush=True)
    doc = equality.compare_runs(args.run)
    Path(args.out).write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print("\n".join(equality.lines(doc)))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
