from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator, Sequence


def cells(doc: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(doc, dict):
        for key, value in doc.items():
            yield from cells(value, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(doc, list):
        for i, value in enumerate(doc):
            yield from cells(value, f"{prefix}[{i}]")
    else:
        yield prefix, doc


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def compare(run: Any, committed: Any) -> dict:
    a, b = dict(cells(run)), dict(cells(committed))
    differ, largest = [], None
    for path in a.keys() | b.keys():
        if path in a and path in b and a[path] == b[path]:
            continue
        differ.append(path)
        if path in a and path in b and _number(a[path]) and _number(b[path]):
            gap = abs(a[path] - b[path])
            largest = gap if largest is None else max(largest, gap)
    return {"cells": len(a.keys() | b.keys()), "differ": len(differ), "largest_difference": largest,
            "examples": sorted(differ)[:5]}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare_folders(run_dir: Path, committed_dir: Path, names: Sequence[str]) -> dict:
    files: dict[str, dict] = {}
    for name in names:
        mine, theirs = Path(run_dir) / name, Path(committed_dir) / name
        if not mine.is_file():
            files[name] = {"status": "not written by this run"}
        elif not theirs.is_file():
            files[name] = {"status": "no committed file"}
        elif sha256(mine) == sha256(theirs):
            n = sum(1 for _ in cells(json.loads(mine.read_text(encoding="utf-8"))))
            files[name] = {"status": "identical", "cells": n, "differ": 0}
        else:
            row = compare(json.loads(mine.read_text(encoding="utf-8")), json.loads(theirs.read_text(encoding="utf-8")))
            files[name] = {"status": "differs" if row["differ"] else "same numbers", **row}
    compared = [f for f in files.values() if f["status"] in ("identical", "same numbers", "differs")]
    gaps = [f["largest_difference"] for f in compared if f.get("largest_difference") is not None]
    return {"files": files, "files_compared": len(compared),
            "cells_compared": sum(f.get("cells", 0) for f in compared),
            "cells_differ": sum(f.get("differ", 0) for f in compared),
            "largest_difference": max(gaps) if gaps else None,
            "not_compared": sorted(n for n, f in files.items() if f not in compared)}


def summary(check: dict) -> str:
    if not check["files_compared"]:
        return "nothing to compare"
    rest = f"; not compared: {', '.join(check['not_compared'])}" if check["not_compared"] else ""
    n = check["files_compared"]
    if not check["cells_differ"]:
        return f"identical ({n} file{'s' if n != 1 else ''})" + rest
    gap = check["largest_difference"]
    size = "no number among them" if gap is None else f"largest difference {gap:.4g}"
    d = check["cells_differ"]
    return f"{d} cell{'s differ' if d != 1 else ' differs'}, {size}" + rest
