from __future__ import annotations

import copy
from typing import Any

import pytest

from sc_rl.config import Config, ConfigError, config_from_dict, config_to_dict


def _raw(cfg: Config) -> dict[str, Any]:
    return copy.deepcopy(config_to_dict(cfg))


def test_default_config_loads(default_config: Config) -> None:
    assert default_config.env.n_max == 16
    assert default_config.experiment.seeds == [0, 1, 2, 3, 4]
    assert default_config.generation.pool_size == 32


def test_roundtrip(default_config: Config) -> None:
    assert config_from_dict(_raw(default_config)) == default_config


def test_unknown_key_rejected(default_config: Config) -> None:
    raw = _raw(default_config)
    raw["env"]["typo_key"] = 1
    with pytest.raises(ConfigError, match="unknown keys"):
        config_from_dict(raw)


def test_missing_key_rejected(default_config: Config) -> None:
    raw = _raw(default_config)
    del raw["qlearning"]["episodes"]
    with pytest.raises(ConfigError, match="missing key"):
        config_from_dict(raw)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("env", "n_max", "16"),
        ("env", "use_confidence", 1),
        ("qlearning", "episodes", 1.5),
        ("experiment", "lambdas", 0.01),
        ("experiment", "seeds", [0, "1"]),
    ],
)
def test_wrong_type_rejected(default_config: Config, section: str, key: str, value: Any) -> None:
    raw = _raw(default_config)
    raw[section][key] = value
    with pytest.raises(ConfigError):
        config_from_dict(raw)


def test_int_promoted_to_float(default_config: Config) -> None:
    raw = _raw(default_config)
    raw["qlearning"]["alpha_const"] = 1
    cfg = config_from_dict(raw)
    assert isinstance(cfg.qlearning.alpha_const, float)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("env", "n_max", 64),
        ("qlearning", "alpha_schedule", "cosine"),
        ("qlearning", "eps_decay_frac", 0.0),
        ("experiment", "seeds", [0, 0]),
        ("baselines", "fixed_k", [1, 32]),
    ],
)
def test_semantic_validation(default_config: Config, section: str, key: str, value: Any) -> None:
    raw = _raw(default_config)
    raw[section][key] = value
    with pytest.raises(ConfigError):
        config_from_dict(raw)
