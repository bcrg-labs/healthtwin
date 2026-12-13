from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from healthtwin.config import SimParams
from healthtwin.dither import laws
from healthtwin.eproc.alarm import summarize
from healthtwin.eproc.private import (IU0, IUB, PrivateCache, PrivateResult, feats_private,
                                      private_test, union_first_alarm)
from healthtwin.eproc.public import PublicCache, PublicResult, public_test
from healthtwin.gen import streams, synthea_link


@dataclass
class DesignDraw:
    name: str
    budget: float
    xi: np.ndarray
    zeta: np.ndarray
    Up: np.ndarray
    streams: dict[int, list]


@dataclass
class World:
    params: SimParams
    d: dict[str, np.ndarray]
    mU: np.ndarray
    medU: np.ndarray
    dz: laws.Dither
    persons: np.ndarray | None = None
    calendar: synthea_link.SimCalendar | None = None
    _public: PublicCache | None = field(default=None, repr=False)
    _private: dict[int, PrivateCache] | None = field(default=None, repr=False)

    @property
    def U(self) -> np.ndarray:
        return self.d["U"]

    @property
    def windows(self) -> tuple[int, ...]:
        return tuple(K for K in self.params.private_windows if K < self.params.audit_days)

    def public_cache(self, d: dict[str, np.ndarray] | None = None) -> PublicCache:
        if d is not None:
            return PublicCache(d, self.params)
        if self._public is None:
            self._public = PublicCache(self.d, self.params)
        return self._public

    def private_caches(self, d: dict[str, np.ndarray] | None = None) -> dict[int, PrivateCache]:
        if d is None and self._private is not None:
            return self._private
        XP, ub = feats_private(self.d if d is None else d, self.mU, self.medU, self.params.lag_groups)
        caches = {K: PrivateCache.from_features(XP, ub, IU0, IUB, self.params, K) for K in self.windows}
        if d is None:
            self._private = caches
        return caches

    def design(self, name: str, budget: float) -> DesignDraw:
        des = self.dz.design(name, budget)
        return DesignDraw(name=name, budget=budget, xi=des.xi, zeta=des.zeta,
                          Up=laws.transmit(self.U, des.xi, self.params.clip_bpm),
                          streams={K: self.dz.design(name, budget, window=K).streams
                                   for K in self.windows})


def build_world(params: SimParams, tables: synthea_link.SyntheaTables | None = None,
                mapping: dict | None = None) -> World:
    rng = np.random.default_rng(params.seed)
    persons = calendar = None
    if params.population == "real":
        raise ValueError("real data are replayed with healthtwin.real.replay, not generated")
    if params.population == "synthea":
        d, persons, calendar = synthea_link.synthea_population(rng, params, tables, mapping)
    else:
        d = streams.generate(rng, params.n_persons, params.n_days, params.warmup_days)
    mU, medU = streams.warmup_stats(d["U"], params.warmup_days)
    dz = laws.Dither.from_rng(rng, d["U"], params)
    return World(params=params, d=d, mU=mU, medU=medU, dz=dz, persons=persons, calendar=calendar)


@dataclass
class Audit:
    params: SimParams
    public: PublicResult | None
    private: dict[int, PrivateResult]

    @property
    def primary_window(self) -> int | None:
        if not self.private:
            return None
        K = self.params.private_primary_window
        return K if K in self.private else max(self.private)

    def first_alarms(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        if self.public is not None:
            out["public"] = self.public.first_alarm
        for K, res in self.private.items():
            out[f"private_k{K}"] = res.first_alarm
        if self.private:
            out["private"] = self.private[self.primary_window].first_alarm
        if len(self.private) > 1:
            out["private_two_window"] = union_first_alarm(list(self.private.values()), self.params.alpha)
        return out

    def log_e_public(self) -> np.ndarray:
        if self.public is None or self.public.log_e_path is None:
            raise ValueError("run the audit with keep_paths=True to get the public path")
        return self.public.log_e_path

    def log_e_private(self) -> dict[int, np.ndarray]:
        T = self.params.audit_days
        out = {}
        for K, res in self.private.items():
            path = np.zeros((res.log_e_path.shape[0], T))
            path[:, K:] = res.log_e_path
            out[K] = path
        return out

    def summaries(self) -> dict[str, dict]:
        return {label: summarize(first, self.params.horizons)
                for label, first in self.first_alarms().items()}


def run_audit(world: World, y: np.ndarray, des: DesignDraw, d: dict[str, np.ndarray] | None = None,
              public: bool = True, private: bool = True, keep_paths: bool = False) -> Audit:
    pub = public_test(y, world.public_cache(d), des.zeta, keep_paths=keep_paths) if public else None
    priv = {}
    if private:
        caches = world.private_caches(d)
        priv = {K: private_test(y, caches[K], des.streams[K], keep_increments=keep_paths,
                                keep_residuals=keep_paths)
                for K in world.windows}
    return Audit(params=world.params, public=pub, private=priv)
