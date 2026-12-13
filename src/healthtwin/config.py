from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Mapping

ENV_FILE_VAR = "HEALTHTWIN_ENV_FILE"
SYNTHEA_DIR_VAR = "HEALTHTWIN_SYNTHEA_DIR"
REAL_DIR_VAR = "HEALTHTWIN_REAL_DIR"
_PREFIX = "HEALTHTWIN_"


class ConfigError(RuntimeError):
    pass


def parse_env_text(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key or any(ch.isspace() for ch in key):
            raise ConfigError(f".env line {lineno} is not of the form KEY=VALUE")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key] = value
    return out


def find_env_file(start: str | os.PathLike[str] | None = None) -> Path | None:
    here = Path(start) if start is not None else Path.cwd()
    here = here.resolve()
    for folder in (here, *here.parents):
        candidate = folder / ".env"
        if candidate.is_file():
            return candidate
    return None


def load_env(path: str | os.PathLike[str] | None = None,
             environ: Mapping[str, str] | None = None) -> dict[str, str]:
    environ = os.environ if environ is None else environ
    if path is None:
        path = environ.get(ENV_FILE_VAR) or find_env_file()
    values: dict[str, str] = {}
    if path is not None:
        env_path = Path(path)
        if not env_path.is_file():
            raise ConfigError(f"env file not found: {env_path}")
        values.update(parse_env_text(env_path.read_text(encoding="utf-8")))
    for key, value in environ.items():
        if key.startswith(_PREFIX):
            values[key] = value
    return values


def data_dir(name: str, env: Mapping[str, str] | None = None) -> Path:
    env = load_env() if env is None else env
    value = env.get(name, "").strip()
    if not value:
        raise ConfigError(
            f"{name} is not set. Copy .env.example to .env and set {name}, "
            f"or export it in the environment.")
    folder = Path(value).expanduser()
    if not folder.is_dir():
        raise ConfigError(f"{name} does not point to an existing folder")
    return folder


@dataclass(frozen=True)
class SimParams:
    seed: int = 20261115
    n_persons: int = 400
    warmup_days: int = 180
    audit_days: int = 1825
    pad_days: int = 8
    horizons: tuple[int, ...] = (365, 730, 1825)
    alpha: float = 0.05
    fit_start: int = 40
    ridge: float = 2.0
    public_refit_days: int = 28
    public_lambdas: tuple[float, ...] = (0.05, 0.1, 0.2, 0.4, -0.05, -0.1, -0.2, -0.4)
    public_clip: float = 3.0
    sd_window_days: int = 365
    private_window: int = 35
    private_windows: tuple[int, ...] = (35, 120)
    private_primary_window: int = 120
    private_refit_days: int = 56
    lag_groups: tuple[tuple[int, int], ...] = (
        (0, 1), (1, 2), (2, 3), (3, 7), (7, 14), (14, 28), (28, 36))
    response_len: int = 36
    private_lambdas: tuple[float, ...] = (0.5, 1.0, 2.0)
    private_clip: float = 2.0
    whiten_order: int = 8
    irf_len: int = 1500
    matched_ar_order: int = 3
    scale_from_day: int = 30
    rho2_moderate: float = 0.5

    prf_mapping: str = "u52"
    clip_bpm: int | None = 3
    matched_init: str = "stationary"
    population: str = "synthea"
    innovation_source: str = "hmac"

    def __post_init__(self) -> None:
        if self.n_persons < 1 or self.audit_days < 1:
            raise ConfigError("n_persons and audit_days must be positive")
        if not self.fit_start < self.warmup_days:
            raise ConfigError("fit_start must be smaller than warmup_days")
        if any(h > self.audit_days for h in self.horizons):
            raise ConfigError("every horizon must be at most audit_days")
        if not 0.0 < self.alpha < 1.0:
            raise ConfigError("alpha must be in (0, 1)")
        if self.prf_mapping not in ("u52", "ref56"):
            raise ConfigError("prf_mapping must be 'u52' or 'ref56'")
        if self.matched_init not in ("stationary", "zero"):
            raise ConfigError("matched_init must be 'stationary' or 'zero'")
        if self.population not in ("synthea", "reference", "real"):
            raise ConfigError("population must be 'synthea', 'reference' or 'real'")
        if self.innovation_source not in ("hmac", "vrf"):
            raise ConfigError("innovation_source must be 'hmac' or 'vrf'")

    def as_reference(self) -> "SimParams":
        return replace(self, prf_mapping="ref56", clip_bpm=None, matched_init="zero",
                       population="reference", innovation_source="hmac")

    @property
    def n_days(self) -> int:
        return self.warmup_days + self.audit_days + self.pad_days


def params_from_mapping(table: Mapping[str, Any]) -> SimParams:
    known = {f.name for f in fields(SimParams)}
    unknown = sorted(set(table) - known)
    if unknown:
        raise ConfigError(f"unknown simulation parameter(s): {', '.join(unknown)}")
    def freeze(v: Any) -> Any:
        return tuple(freeze(x) for x in v) if isinstance(v, list) else v

    kwargs = {k: freeze(v) for k, v in table.items()}
    return SimParams(**kwargs)


def load_params(path: str | os.PathLike[str]) -> tuple[SimParams, dict[str, Any]]:
    with open(path, "rb") as f:
        doc = tomllib.load(f)
    return params_from_mapping(doc.get("sim", {})), doc
