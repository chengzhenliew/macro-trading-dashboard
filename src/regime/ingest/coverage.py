"""Data-coverage report for the research window (Phase 1 exit criterion).

``uv run python -m regime.ingest.coverage`` writes ``research/data_coverage.md`` and
``research/data_coverage.csv``. Reads go through the point-in-time store as of the
end of the research window, so no holdout data is touched.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from regime.availability import compute_available_at
from regime.calendar import trading_days
from regime.config import PROJECT_ROOT, load_config
from regime.ingest.base import RAW_DIR
from regime.ingest.fred import alfred_first_release_dates, fred_series_config
from regime.store import Store

OUT_DIR = PROJECT_ROOT / "research"
NY = "America/New_York"


def research_as_of() -> pd.Timestamp:
    """Last instant of the research window, in UTC."""
    end = pd.Timestamp(load_config("holdout")["research"]["end"])
    return (end + pd.Timedelta(hours=23, minutes=59)).tz_localize("UTC")


def _freq(series_id: str, fred_cfg: dict[str, dict]) -> str:
    base = series_id.split(":")[0]
    if base in fred_cfg:
        return fred_cfg[base]["freq"]
    if base.startswith(("CFTC_ES", "NAAIM")):
        return "weekly"
    return "daily"


def series_stats(first: pd.DataFrame, latest: pd.DataFrame, freq: str,
                 history_start: pd.Timestamp) -> dict[str, object]:
    """Coverage statistics for one series (first-release and latest-vintage rows)."""
    first = first.sort_values("obs_date")
    d = first["obs_date"]
    recent = first[d >= history_start]
    lag_days = (recent["available_at"] - recent["obs_date"].dt.tz_localize("UTC")) \
        .dt.total_seconds() / 86400
    row: dict[str, object] = {
        "freq": freq,
        "n_obs": len(first),
        "first_obs": d.min().date(),
        "last_obs": d.max().date(),
        "starts_after_history_start": bool(d.min() > history_start),
        "lag_median_d": round(float(lag_days.median()), 2) if len(lag_days) else np.nan,
        "lag_max_d": round(float(lag_days.max()), 2) if len(lag_days) else np.nan,
        "max_gap_d": int(recent["obs_date"].diff().dt.days.max()) if len(recent) > 1 else np.nan,
    }
    if freq == "daily" and len(recent):
        expected = trading_days(max(recent["obs_date"].min(), history_start),
                                recent["obs_date"].max())
        missing = expected.difference(pd.DatetimeIndex(recent["obs_date"]))
        row["missing_trading_days"] = len(missing)
        row["missing_pct"] = round(100 * len(missing) / max(len(expected), 1), 2)
        row["missing_examples"] = ", ".join(str(x.date()) for x in missing[:3])
    if len(latest) and len(first):
        m = first.merge(latest, on="obs_date", suffixes=("_first", "_latest"))
        changed = ~np.isclose(m["value_first"], m["value_latest"], rtol=1e-9, atol=1e-12)
        row["revised_pct"] = round(100 * float(changed.mean()), 1)
    vals = recent["value"]
    row["min"] = float(vals.min()) if len(vals) else np.nan
    row["max"] = float(vals.max()) if len(vals) else np.nan
    return row


def price_jumps(first: pd.DataFrame, threshold: float = 0.25) -> int:
    """Count daily close-to-close moves larger than ``threshold`` (possible bad ticks)."""
    s = first.sort_values("obs_date")["value"]
    return int((np.log(s).diff().abs() > np.log1p(threshold)).sum())


def alfred_check(store: Store, series_id: str, rule: str, as_of: pd.Timestamp
                 ) -> dict[str, object]:
    """Compare a rule-based series' availability with actual ALFRED release dates.

    Reports both the bare rule and the stored ``available_at`` (rule floored at ALFRED).
    The stored column must show zero earlier dates. Only genuine first vintages are
    compared (bulk-load vintages are excluded).
    """
    path = RAW_DIR / "alfred_check" / f"{series_id}.parquet"
    if not path.exists():
        return {"series_id": series_id, "status": "no ALFRED check data"}
    src = load_config("sources")
    end = as_of.tz_localize(None).normalize()
    first_all = pd.read_parquet(path).assign(
        date=lambda d: pd.to_datetime(d["date"]),
        realtime_start=lambda d: pd.to_datetime(d["realtime_start"])) \
        .groupby("date")["realtime_start"].min()
    first_all = first_all[(first_all.index >= pd.Timestamp(src["history_start"]))
                          & (first_all <= end)]
    genuine = alfred_first_release_dates(first_all.rename("realtime_start").reset_index(),
                                         int(src["alfred_floor_max_lag_days"]))
    alfred = pd.DatetimeIndex(genuine.to_numpy())
    rule_date = compute_available_at(rule, genuine.index).tz_convert(NY).tz_localize(None) \
        .normalize()
    stored = store.read_asof(as_of, [series_id]).set_index("obs_date")["available_at"]
    stored_date = pd.DatetimeIndex(stored.reindex(genuine.index)).tz_convert(NY) \
        .tz_localize(None).normalize()
    rule_diff = (rule_date - alfred).days
    stored_diff = (stored_date - alfred).days
    return {
        "series_id": series_id, "rule": rule, "compared": len(genuine),
        "excluded_bulk_vintages": len(first_all) - len(genuine),
        "bare_rule_earlier": int((rule_diff < 0).sum()),
        "bare_rule_earlier_examples": ", ".join(
            str(x.date()) for x in genuine.index[rule_diff < 0][:4]),
        "stored_same_day": int((stored_diff == 0).sum()),
        "stored_later": int((stored_diff > 0).sum()),
        "stored_EARLIER_leak": int((stored_diff < 0).sum()),
    }


def build_report(store: Store) -> tuple[pd.DataFrame, pd.DataFrame]:
    as_of = research_as_of()
    history_start = pd.Timestamp(load_config("sources")["history_start"])
    fred_cfg = fred_series_config()
    first = store.read_asof(as_of, first_release=True)
    latest = store.read_asof(as_of, first_release=False)
    rows = []
    for sid, g in first.groupby("series_id"):
        freq = _freq(sid, fred_cfg)
        stats = series_stats(g, latest[latest["series_id"] == sid], freq, history_start)
        if sid.endswith(":close"):
            stats["jumps_gt25pct"] = price_jumps(g)
        rows.append({"series_id": sid, "source": g["source"].iloc[0], **stats})
    report = pd.DataFrame(rows)
    expected_ids = set(fred_cfg) | {f"{t}:close" for t in load_config("sources")["prices"]["etfs"]}
    expected_ids |= {f"{t}:close" for t in load_config("sources")["volatility"]["tickers"]}
    missing = sorted(expected_ids - set(report["series_id"]))
    for sid in missing:
        report = pd.concat([report, pd.DataFrame([{
            "series_id": sid, "n_obs": 0, "freq": _freq(sid, fred_cfg),
            "source": "fred" if sid in fred_cfg else "prices"}])], ignore_index=True)
    checks = pd.DataFrame([
        alfred_check(store, sid, fred_cfg[sid]["rule"], as_of)
        for sid in load_config("sources").get("alfred_floor_series", [])])
    return report, checks


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


def write_report(report: pd.DataFrame, checks: pd.DataFrame) -> str:
    OUT_DIR.mkdir(exist_ok=True)
    report.to_csv(OUT_DIR / "data_coverage.csv", index=False)
    as_of = research_as_of()
    no_research = report[report["n_obs"] == 0]["series_id"].tolist()
    late = report[report["starts_after_history_start"] == True]["series_id"].tolist()  # noqa: E712
    close_cols = ["series_id", "first_obs", "last_obs", "n_obs", "missing_trading_days",
                  "missing_pct", "missing_examples", "jumps_gt25pct", "lag_median_d", "min", "max"]
    is_close = report["series_id"].str.endswith(":close")
    other_cols = ["series_id", "source", "freq", "first_obs", "last_obs", "n_obs",
                  "missing_pct", "max_gap_d", "lag_median_d", "lag_max_d", "revised_pct",
                  "min", "max"]
    other = report[~report["series_id"].str.contains(":") | report["series_id"].str.startswith(
        ("CFTC", "NAAIM"))]
    md = f"""# Data coverage report

Research window only, read point-in-time as of {as_of} (first-release values).
Generated by `uv run python -m regime.ingest.coverage`. Full table: `data_coverage.csv`.

- `lag_*_d`: days from observation date to `available_at` (obs since 2007).
- `revised_pct`: share of observations whose value changed between first release and the
  latest vintage known at the end of the research window.
- `missing_*`: NYSE trading days with no observation (daily series, since 2007 or first obs).
- `max_gap_d`: largest gap between consecutive observations since 2007.

## Summary

- Series stored: {int((report['n_obs'] > 0).sum())} with research-window data.
- No research-window data: {', '.join(no_research) or 'none'}.
- Start after {load_config('sources')['history_start']} (kept missing before, never
  backfilled): {', '.join(late) or 'none'}.

## Rule-based availability vs actual ALFRED release dates

The bare H.4.1 rule is sometimes earlier than FRED actually posted the data (FRED lags at
Christmas and in a June 2011 backlog). Stored `available_at` is the later of the two, so
`stored_EARLIER_leak` must be 0.

{_md_table(checks) if len(checks) else 'No checks configured.'}

## Macro, rates, positioning (FRED, ALFRED, CFTC, NAAIM)

{_md_table(other[other_cols])}

## Prices and volatility indices (close series)

{_md_table(report[is_close][close_cols])}
"""
    (OUT_DIR / "data_coverage.md").write_text(md)
    return md


def main() -> int:
    with Store(read_only=True) as store:
        report, checks = build_report(store)
    write_report(report, checks)
    print(f"Wrote {OUT_DIR / 'data_coverage.md'}")
    print(checks.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
