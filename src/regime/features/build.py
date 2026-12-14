"""Build the research feature panel: ``uv run python -m regime.features.build``.

Writes ``data/features/research.parquet`` (gitignored) and ``research/feature_specs.csv``.
"""

from __future__ import annotations

import logging
import sys
import time

import pandas as pd

from regime.calendar import trading_days
from regime.config import DATA_DIR, PROJECT_ROOT, load_config
from regime.features.inputs import FeatureInputs, load_inputs
from regime.features.library import REQUIRED_SERIES, all_specs, build_features
from regime.store import Store

log = logging.getLogger(__name__)
FEATURE_DIR = DATA_DIR / "features"


def research_dates() -> pd.DatetimeIndex:
    """NYSE decision dates from the feature build start to the end of the research window."""
    cfg = load_config("model")["features"]
    return trading_days(cfg["build_start"], load_config("holdout")["research"]["end"])


def research_inputs(store: Store) -> FeatureInputs:
    return load_inputs(store, research_dates()[-1], list(REQUIRED_SERIES))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    t0 = time.time()
    with Store(read_only=True) as store:
        inputs = research_inputs(store)
    panel = build_features(inputs, research_dates())
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(FEATURE_DIR / "research.parquet")
    specs = pd.DataFrame([s.__dict__ for s in all_specs(bool(len(inputs.events["fomc"])))])
    specs.to_csv(PROJECT_ROOT / "research" / "feature_specs.csv", index=False)
    log.info("Built %d features x %d dates in %.1fs", panel.shape[1], panel.shape[0],
             time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
