"""Typed configuration loaded from ``configs/default.yaml``.

Every value that influences results lives in the YAML file. Loading is strict:
unknown keys, missing keys and wrong types raise :class:`ConfigError`.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file is invalid."""


@dataclass(frozen=True)
class PathsConfig:
    splits_dir: str
    cache_dir: str
    results_dir: str
    figures_dir: str
    tables_dir: str


@dataclass(frozen=True)
class SplitsConfig:
    seed: int
    train_size: int
    val_size: int
    test_size: int
    transfer_size: int
    math_train_dataset: str
    math_train_revision: str
    math500_dataset: str
    math500_revision: str
    gsm8k_dataset: str
    gsm8k_revision: str


@dataclass(frozen=True)
class GenerationConfig:
    model: str
    system_prompt: str
    pool_size: int
    temperature: float
    top_p: float
    max_tokens: int
    seed: int
    max_model_len: int
    gpu_memory_utilization: float
    dtype: str
    batch_problems: int


@dataclass(frozen=True)
class EnvConfig:
    n_max: int
    num_conf_bins: int
    use_confidence: bool
    conf_fit_seed: int
    conf_fit_perms: int


@dataclass(frozen=True)
class QLearningConfig:
    episodes: int
    alpha_schedule: str
    alpha_power: float
    alpha_min: float
    alpha_const: float
    eps_start: float
    eps_end: float
    eps_decay_frac: float
    log_every: int
    eval_every: int
    val_eval_permutations: int


@dataclass(frozen=True)
class ExperimentConfig:
    lambdas: list[float]
    seeds: list[int]
    eval_seed: int
    eval_permutations: int
    bootstrap_resamples: int
    bootstrap_seed: int
    dp_rollouts_per_problem: int
    run_sarsa: bool
    run_double_q: bool
    double_q_episodes: int
    run_transfer: bool


@dataclass(frozen=True)
class SensitivityConfig:
    lam: float
    eps_decay_fracs: list[float]
    episodes: list[int]
    alpha_min_values: list[float]
    n_max_values: list[int]
    constant_alpha: bool


@dataclass(frozen=True)
class BaselinesConfig:
    fixed_k: list[int]
    ratio_tau: list[float]
    ratio_n_min: list[int]
    asc_conf: list[float]
    esc_window: list[int]
    random_p: list[float]
    tuning_permutations: int


@dataclass(frozen=True)
class Config:
    paths: PathsConfig
    splits: SplitsConfig
    generation: GenerationConfig
    env: EnvConfig
    qlearning: QLearningConfig
    experiment: ExperimentConfig
    baselines: BaselinesConfig
    sensitivity: SensitivityConfig
    source: str = field(default="<dict>", compare=False)

    def validate(self) -> None:
        """Semantic checks beyond types (fail fast)."""
        checks: list[tuple[bool, str]] = [
            (self.env.n_max >= 1, "env.n_max must be >= 1"),
            (self.env.n_max <= self.generation.pool_size, "env.n_max must be <= pool_size"),
            (self.env.num_conf_bins >= 1, "env.num_conf_bins must be >= 1"),
            (self.qlearning.alpha_schedule in {"visit", "constant"}, "unknown alpha_schedule"),
            (0.0 < self.qlearning.eps_decay_frac <= 1.0, "eps_decay_frac must be in (0, 1]"),
            (0.0 <= self.qlearning.eps_end <= self.qlearning.eps_start <= 1.0, "bad eps range"),
            (self.qlearning.episodes > 0, "qlearning.episodes must be > 0"),
            (all(lam >= 0 for lam in self.experiment.lambdas), "lambdas must be >= 0"),
            (len(set(self.experiment.seeds)) == len(self.experiment.seeds), "duplicate seeds"),
            (all(1 <= k <= self.env.n_max for k in self.baselines.fixed_k), "fixed_k > n_max"),
        ]
        for ok, msg in checks:
            if not ok:
                raise ConfigError(msg)


T = TypeVar("T")


def _coerce(value: Any, tp: Any, where: str) -> Any:
    """Check ``value`` against type ``tp`` (no silent conversions except int -> float)."""
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {type(value).__name__}")
        return _build(tp, value, where)
    if origin is list:
        (item_tp,) = typing.get_args(tp)
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {type(value).__name__}")
        return [_coerce(v, item_tp, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin in (typing.Union, types.UnionType):
        for arg in typing.get_args(tp):
            try:
                return _coerce(value, arg, where)
            except ConfigError:
                continue
        raise ConfigError(f"{where}: {value!r} does not match {tp}")
    if tp is type(None):
        if value is not None:
            raise ConfigError(f"{where}: expected null")
        return None
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected bool, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected int, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected float, got {value!r}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected str, got {value!r}")
        return value
    raise ConfigError(f"{where}: unsupported type {tp}")  # pragma: no cover


def _build(cls: type[T], data: dict[str, Any], where: str) -> T:
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}")
    kwargs: dict[str, Any] = {}
    for name, f in fields.items():
        sub = f"{where}.{name}" if where else name
        if name not in data:
            has_default = f.default is not dataclasses.MISSING
            if has_default or f.default_factory is not dataclasses.MISSING:
                continue
            raise ConfigError(f"{sub}: missing key")
        kwargs[name] = _coerce(data[name], hints[name], sub)
    return cls(**kwargs)


def config_from_dict(data: dict[str, Any], source: str = "<dict>") -> Config:
    """Build and validate a :class:`Config` from a plain mapping."""
    data = {k: v for k, v in data.items() if k != "source"}
    cfg = _build(Config, data, "")
    cfg = dataclasses.replace(cfg, source=source)
    cfg.validate()
    return cfg


def load_config(path: str | Path) -> Config:
    """Load ``path`` (YAML) into a validated :class:`Config`."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return config_from_dict(data, source=str(path))


def config_to_dict(cfg: Config) -> dict[str, Any]:
    """Plain-dict view of the config (for provenance in result files)."""
    out = dataclasses.asdict(cfg)
    out.pop("source", None)
    return out
