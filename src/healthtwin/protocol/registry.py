from __future__ import annotations

from typing import Sequence


def registry_mean_e(e_values: Sequence[float | None]) -> float:
    if not e_values:
        raise ValueError("no registered audit")
    return sum(0.0 if e is None else float(e) for e in e_values) / len(e_values)


def registry_alarm(e_values: Sequence[float | None], alpha: float) -> bool:
    return registry_mean_e(e_values) >= 1.0 / alpha
