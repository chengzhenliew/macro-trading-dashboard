"""Signal store: the daily pipeline's outputs, the only thing the dashboard reads.

Each table is one Parquet file under ``data/signals/``, replaced atomically (write to a
temporary file, then rename), so the dashboard never sees a half-written table. The run
log is append-only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from regime.config import DATA_DIR

SIGNALS_DIR = DATA_DIR / "signals"
TABLES = ("daily", "macro", "events", "regime_profile", "regime_inputs", "yield_curve",
          "performance", "health")


class SignalStore:
    def __init__(self, root: Path = SIGNALS_DIR) -> None:
        self.root = Path(root)

    def path(self, table: str) -> Path:
        return self.root / f"{table}.parquet"

    def write(self, table: str, df: pd.DataFrame) -> None:
        if table not in TABLES:
            raise ValueError(f"Unknown table {table!r}")
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f".{table}.tmp.parquet"
        df.to_parquet(tmp)
        os.replace(tmp, self.path(table))

    def read(self, table: str) -> pd.DataFrame:
        p = self.path(table)
        return pd.read_parquet(p) if p.exists() else pd.DataFrame()

    # run log (JSON lines)
    @property
    def run_log(self) -> Path:
        return self.root / "runs.jsonl"

    def log_run(self, record: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.run_log.open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def runs(self) -> pd.DataFrame:
        if not self.run_log.exists():
            return pd.DataFrame()
        return pd.DataFrame([json.loads(x) for x in self.run_log.read_text().splitlines()
                             if x.strip()])

    def latest_date(self) -> pd.Timestamp | None:
        d = self.read("daily")
        return None if d.empty else pd.Timestamp(d.index.max())
