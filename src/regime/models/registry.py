"""Fitted-model registry for the live job: each walk-forward model (one per quarter) is
fit once, saved, and reused for every day of its quarter, as in the research design.
Refitting daily would let tiny data-vendor noise (e.g. re-rounded adjusted prices) move
the HMM to a different local optimum and rewrite published history."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any


class ModelRegistry:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / f"{key}.pkl"

    def has(self, key: str) -> bool:
        return self.path(key).exists()

    def load(self, key: str) -> Any:
        with self.path(key).open("rb") as fh:
            return pickle.load(fh)  # noqa: S301 - our own files only

    def save(self, key: str, obj: Any) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f".{key}.tmp"
        with tmp.open("wb") as fh:
            pickle.dump(obj, fh)
        os.replace(tmp, self.path(key))
