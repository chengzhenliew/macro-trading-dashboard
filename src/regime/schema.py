"""Point-in-time storage schema shared by every ingestion module.

One long table per source::

    series_id | obs_date | value | available_at (UTC) | vintage_date | source
"""

from __future__ import annotations

import pandas as pd

OBSERVATION_COLUMNS: dict[str, str] = {
    "series_id": "string",
    "obs_date": "datetime64[ns]",
    "value": "float64",
    "available_at": "datetime64[ns, UTC]",
    "vintage_date": "datetime64[ns]",
    "source": "string",
}


def empty_observations() -> pd.DataFrame:
    """Return an empty frame with the canonical observation schema."""
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in OBSERVATION_COLUMNS.items()})


def validate_observations(df: pd.DataFrame) -> pd.DataFrame:
    """Check that ``df`` follows the observation schema and return it with canonical dtypes.

    Raises:
        ValueError: On missing columns, naive ``available_at`` or availability before
            the observation date.
    """
    missing = set(OBSERVATION_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if getattr(df["available_at"].dtype, "tz", None) is None:
        raise ValueError("available_at must be timezone-aware UTC")
    out = df[list(OBSERVATION_COLUMNS)].astype(OBSERVATION_COLUMNS)
    obs_utc = out["obs_date"].dt.tz_localize("UTC")
    if (out["available_at"] < obs_utc).any():
        raise ValueError("available_at earlier than obs_date: impossible availability")
    return out
