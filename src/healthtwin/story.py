from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from healthtwin.simulate import Audit, DesignDraw, World


@dataclass
class Story:
    kind: str
    design: str
    budget: float
    U: np.ndarray
    Up: np.ndarray
    shift: np.ndarray
    y: np.ndarray
    log10_e_public: np.ndarray
    log10_e_private: np.ndarray
    alarm_public: float
    alarm_private: float
    public_threshold: float
    private_threshold: float
    private_window: int = 0

    @property
    def days(self) -> np.ndarray:
        return np.arange(len(self.U))


def person_story(world: World, audit: Audit, y: np.ndarray, des: DesignDraw, row: int,
                 kind: str) -> Story:
    p = world.params
    A0, T = p.warmup_days, p.audit_days
    sl = slice(A0, A0 + T)
    private = audit.log_e_private()
    K = audit.primary_window
    best = private[K][row] if private else np.zeros(T)
    first = audit.first_alarms()
    return Story(
        kind=kind, design=des.name, budget=des.budget,
        U=world.U[row, sl], Up=des.Up[row, sl], shift=(des.Up - world.U)[row, sl], y=y[row, sl],
        log10_e_public=audit.log_e_public()[row] / math.log(10),
        log10_e_private=best / math.log(10),
        alarm_public=float(first["public"][row]),
        alarm_private=float(first["private"][row]) if "private" in first else math.inf,
        public_threshold=1 / p.alpha, private_threshold=1 / p.alpha, private_window=K or 0)


def median_person(first_alarm: np.ndarray) -> int:
    order = np.argsort(np.where(np.isfinite(first_alarm), first_alarm, np.inf), kind="stable")
    return int(order[len(order) // 2])
