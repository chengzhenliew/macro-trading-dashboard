"""Trial log: every backtest run is recorded, so the trial count for the Deflated Sharpe
Ratio is known. A trial is a unique configuration (hash); reruns are logged but not
counted twice."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from regime.config import PROJECT_ROOT

TRIAL_LOG = PROJECT_ROOT / "research" / "trials" / "trials.jsonl"


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()) \
        .hexdigest()[:12]


def log_trial(name: str, config: dict[str, Any], metrics: dict[str, Any], kind: str,
              path: Path = TRIAL_LOG) -> str:
    """Append one run. ``kind``: ``selection`` (counts toward N), ``baseline`` or
    ``diagnostic`` (permutation, k-fold view; not counted)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h = config_hash(config)
    rec = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "name": name, "kind": kind,
           "hash": h, "config": config, "metrics": metrics}
    with path.open("a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
    return h


def read_trials(path: Path = TRIAL_LOG) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def n_selection_trials(path: Path = TRIAL_LOG) -> int:
    """Unique selection configurations tried so far."""
    return len({t["hash"] for t in read_trials(path) if t["kind"] == "selection"})
