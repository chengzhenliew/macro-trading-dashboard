"""Load YAML config files from ``config/``.

All tunable values (availability lags, holdout dates, model settings) live in
config, never in code.
"""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_DIR: Path = Path(os.environ.get("REGIME_CONFIG_DIR", PROJECT_ROOT / "config"))
DATA_DIR: Path = Path(os.environ.get("REGIME_DATA_DIR", PROJECT_ROOT / "data"))

CONFIG_NAMES: tuple[str, ...] = ("sources", "availability", "model", "holdout", "events")


@cache
def load_config(name: str) -> dict[str, Any]:
    """Return the parsed contents of ``config/<name>.yaml``.

    Args:
        name: One of ``sources``, ``availability``, ``model``, ``holdout``.

    Raises:
        ValueError: If ``name`` is not a known config.
        FileNotFoundError: If the file is missing.
    """
    if name not in CONFIG_NAMES:
        raise ValueError(f"Unknown config {name!r}; expected one of {CONFIG_NAMES}")
    path = CONFIG_DIR / f"{name}.yaml"
    with path.open() as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def get_secret(name: str) -> str:
    """Return a secret from the environment or the project ``.env`` (never logged).

    Raises:
        RuntimeError: If the secret is not set.
    """
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is not set; add it to .env (see .env.example)")
    return value
