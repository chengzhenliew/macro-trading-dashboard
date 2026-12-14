"""Config files load and are internally consistent; the storage schema enforces UTC."""

from __future__ import annotations

import pandas as pd
import pytest

from regime.config import CONFIG_NAMES, load_config
from regime.schema import empty_observations, validate_observations


@pytest.mark.parametrize("name", CONFIG_NAMES)
def test_every_config_loads(name: str) -> None:
    assert isinstance(load_config(name), dict)


def test_every_source_rule_exists_in_availability() -> None:
    rules = set(load_config("availability")["rules"])
    src = load_config("sources")
    used = {s["rule"] for group in src["fred"].values() for s in group.values()}
    used |= {src["prices"]["rule"], src["volatility"]["rule"], src["cftc"]["rule"],
             src["naaim"]["rule"]}
    assert used <= rules, f"Undefined availability rules: {used - rules}"


def test_holdout_after_research_window() -> None:
    h = load_config("holdout")
    assert pd.Timestamp(h["research"]["end"]) < pd.Timestamp(h["start"])


def test_execution_convention_is_one_of_two() -> None:
    assert load_config("model")["execution"]["convention"] in {"snapshot_close", "close_next_open"}


def test_schema_rejects_naive_available_at() -> None:
    df = empty_observations()
    df["available_at"] = df["available_at"].dt.tz_localize(None)
    with pytest.raises(ValueError):
        validate_observations(df)


def test_schema_rejects_availability_before_observation() -> None:
    df = pd.DataFrame({
        "series_id": ["DGS10"],
        "obs_date": [pd.Timestamp("2020-01-02")],
        "value": [1.9],
        "available_at": [pd.Timestamp("2020-01-01 23:00", tz="UTC")],
        "vintage_date": [pd.Timestamp("2020-01-02")],
        "source": ["fred"],
    })
    with pytest.raises(ValueError):
        validate_observations(df)
