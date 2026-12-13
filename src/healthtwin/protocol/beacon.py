from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

ROUND_BYTES = 32


@dataclass(frozen=True)
class SimulatedBeacon:
    rounds: tuple[bytes, ...]

    @classmethod
    def from_values(cls, values: Sequence[bytes]) -> "SimulatedBeacon":
        if any(len(v) != ROUND_BYTES for v in values):
            raise ValueError(f"every beacon round must be {ROUND_BYTES} bytes")
        return cls(tuple(values))

    @classmethod
    def from_rng(cls, rng: np.random.Generator, n_days: int) -> "SimulatedBeacon":
        return cls(tuple(rng.bytes(ROUND_BYTES) for _ in range(n_days)))

    def value(self, day: int) -> bytes:
        return self.rounds[day]

    def __len__(self) -> int:
        return len(self.rounds)
