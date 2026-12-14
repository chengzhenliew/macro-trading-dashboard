"""Shared fixtures. Tests never touch the network or the real data store by default."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _locked_phase(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Every test starts with the holdout locked, whatever the shell environment or the
    consumed-holdout marker in the repo says."""
    monkeypatch.delenv("REGIME_PHASE", raising=False)
    monkeypatch.setattr("regime.holdout.consumed_marker", lambda: tmp_path / "no_marker")
