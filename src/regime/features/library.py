"""The feature library: six families, one daily row per NYSE decision date.

Every feature at date ``t`` is a pure function of :class:`FeatureInputs` restricted to
rows available at ``t``'s read time (enforced by :class:`Panels` and checked by the
truncation test). ``build_features`` is the single code path used by research,
backtests and the live job.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from regime.availability import business_days
from regime.config import load_config
from regime.features import transforms as tf
from regime.features.inputs import (
    FeatureInputs,
    Panels,
    PriceRead,
    release_change,
    release_change_of_change,
)

UsedBy = Literal["both", "signal", "regime", "research"]  # research: no model in use reads it


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata for one feature column."""

    name: str
    family: str
    used_by: UsedBy
    description: str
    kind: Literal["market", "macro", "calendar", "regime_input"] = "market"


def _s(name: str, family: str, used_by: UsedBy, desc: str, kind: str = "market"
       ) -> FeatureSpec:
    return FeatureSpec(name, family, used_by, desc, kind)  # type: ignore[arg-type]


T, V, R, C, B, P = ("trend", "volatility", "rates", "credit_liquidity", "breadth_cross_asset",
                    "positioning_calendar")

SPECS: tuple[FeatureSpec, ...] = (
    # Trend and momentum (SPY, total-return prices)
    _s("spy_dist_ma50", T, "both", "SPY / 50-day MA - 1"),
    _s("spy_dist_ma200", T, "both", "SPY / 200-day MA - 1"),
    _s("spy_ret_20", T, "both", "SPY 20-day log return"),
    _s("spy_ret_60", T, "both", "SPY 60-day log return"),
    _s("spy_ret_120", T, "both", "SPY 120-day log return"),
    _s("spy_ret_252", T, "both", "SPY 252-day log return"),
    _s("spy_dd_252", T, "both", "SPY drawdown from 252-day high"),
    # Volatility
    _s("rv20", V, "both", "SPY 20-day realised vol, annualised"),
    _s("vix", V, "both", "VIX close"),
    _s("vix_vix3m", V, "both", "VIX / VIX3M (term structure; >1 = inverted)"),
    _s("vvix", V, "both", "VVIX close"),
    _s("vrp", V, "both", "VIX minus 20-day realised vol (vol points)"),
    _s("skew", V, "both", "Cboe SKEW index"),
    # Rates and Fed (FRED H.15 daily: two business days stale at decision time)
    _s("dgs2", R, "both", "2Y Treasury yield"),
    _s("dgs10", R, "both", "10Y Treasury yield"),
    _s("dgs30", R, "both", "30Y Treasury yield"),
    _s("dgs2_chg5", R, "both", "2Y yield 5-day change"),
    _s("dgs2_chg20", R, "both", "2Y yield 20-day change"),
    _s("dgs10_chg5", R, "both", "10Y yield 5-day change"),
    _s("dgs10_chg20", R, "both", "10Y yield 20-day change"),
    _s("dgs30_chg5", R, "both", "30Y yield 5-day change"),
    _s("dgs30_chg20", R, "both", "30Y yield 20-day change"),
    _s("slope_2s10s", R, "both", "10Y - 2Y"),
    _s("slope_3m10y", R, "both", "10Y - 3M"),
    _s("slope_2s10s_chg20", R, "both", "2s10s 20-day change"),
    _s("slope_3m2y_chg20", R, "research", "2Y - 3M 20-day change (policy path, cycle 3)"),
    _s("curve_fly_chg20", R, "research", "2x1Y - 3M - 2Y 20-day change (hump, cycle 3)"),
    _s("real10", R, "both", "10Y TIPS real yield"),
    _s("breakeven10", R, "both", "10Y breakeven inflation"),
    _s("shy_ret_20", R, "both", "SHY 20-day return (Fed-path proxy, same-day)"),
    # Credit and liquidity (ETF proxies replace FRED OAS: approved)
    _s("hyg_ief_chg5", C, "both", "HYG vs IEF 5-day relative return (HY credit proxy)"),
    _s("hyg_ief_chg20", C, "both", "HYG vs IEF 20-day relative return"),
    _s("hyg_ief_z", C, "both", "log(HYG/IEF) 252-day z-score"),
    _s("lqd_ief_chg20", C, "both", "LQD vs IEF 20-day relative return (IG credit proxy)"),
    _s("lqd_ief_z", C, "both", "log(LQD/IEF) 252-day z-score"),
    _s("net_liq_chg4w", C, "both", "Net liquidity (WALCL - TGA - RRP) 20-day log change"),
    _s("net_liq_chg13w", C, "both", "Net liquidity 65-day log change"),
    # Breadth and cross-asset
    _s("rsp_spy_20", B, "signal", "Equal- vs cap-weight S&P, 20-day relative return"),
    _s("rsp_spy_60", B, "signal", "Equal- vs cap-weight S&P, 60-day relative return"),
    _s("iwm_spy_20", B, "signal", "Small vs large caps, 20-day relative return"),
    _s("iwm_spy_60", B, "signal", "Small vs large caps, 60-day relative return"),
    _s("xly_xlp_20", B, "signal", "Discretionary vs staples, 20-day relative return"),
    _s("xly_xlp_60", B, "signal", "Discretionary vs staples, 60-day relative return"),
    _s("smh_spy_20", B, "signal", "Semis vs S&P, 20-day relative return"),
    _s("smh_spy_60", B, "signal", "Semis vs S&P, 60-day relative return"),
    _s("uup_ret_20", B, "signal", "US dollar (UUP) 20-day return"),
    _s("gld_ret_20", B, "signal", "Gold (GLD) 20-day return"),
    _s("uso_ret_20", B, "signal", "Oil (USO) 20-day return"),
    _s("cper_gld_20", B, "signal", "Copper vs gold, 20-day relative return"),
    _s("cper_gld_60", B, "signal", "Copper vs gold, 60-day relative return"),
    # Positioning, macro releases and calendar
    _s("cftc_lev_net_z", P, "signal", "CFTC leveraged-fund net / OI, 3-year z-score"),
    _s("cftc_am_net_z", P, "signal", "CFTC asset-manager net / OI, 3-year z-score"),
    _s("naaim", P, "signal", "NAAIM exposure index"),
    _s("naaim_chg4w", P, "signal", "NAAIM 20-day change"),
    _s("cpi_mom", P, "signal", "CPI m/m (first release, log)", "macro"),
    _s("cpi_mom_chg", P, "signal", "Change in CPI m/m vs prior release", "macro"),
    _s("core_pce_mom", P, "signal", "Core PCE m/m (first release, log)", "macro"),
    _s("payrolls_chg", P, "signal", "Payrolls change, thousands (first release)", "macro"),
    _s("payrolls_chg_diff", P, "signal", "Change in payrolls change vs prior release", "macro"),
    _s("unrate_chg", P, "signal", "Unemployment rate change (first release)", "macro"),
    _s("claims_chg4w", P, "signal", "Initial claims log change vs 4 weeks earlier", "macro"),
    _s("m2_yoy", P, "signal", "M2 12-month log change (first release)", "macro"),
    _s("days_to_cpi", P, "signal", "Trading days to the next CPI release", "calendar"),
    _s("days_to_payrolls", P, "signal", "Trading days to the next payrolls release",
       "calendar"),
    _s("days_to_fomc", P, "signal", "Trading days to the next scheduled FOMC decision",
       "calendar"),
    _s("opex_week", P, "signal", "1 in the week of monthly options expiry", "calendar"),
    _s("days_to_month_end", P, "signal", "Trading days left in the month", "calendar"),
)

# HMM inputs are named in config/model.yaml (regime.features); each must be a feature above.
REGIME_BASE: tuple[str, ...] = tuple(load_config("model")["regime"]["features"])
_unknown = set(REGIME_BASE) - {s.name for s in SPECS}
if _unknown:
    raise ValueError(f"regime.features not in the feature library: {sorted(_unknown)}")
REGIME_SPECS: tuple[FeatureSpec, ...] = tuple(
    _s(f"regime_{b}", "regime_inputs", "regime",
       f"{b}: 5-day mean, 252-day z-score (HMM input)", "regime_input") for b in REGIME_BASE)

# Candidate HMM inputs (cycle 3 research), scaled exactly like the HMM inputs in use.
CANDIDATE_BASE: tuple[str, ...] = tuple(load_config("model")["cycle3"]["candidates"])
CANDIDATE_SPECS: tuple[FeatureSpec, ...] = tuple(
    _s(f"regime_{b}", "regime_inputs", "research",
       f"{b}: 5-day mean, 252-day z-score (candidate HMM input)", "regime_input")
    for b in CANDIDATE_BASE)

ETFS = ("SPY", "RSP", "QQQ", "IWM", "HYG", "LQD", "IEF", "TLT", "SHY", "UUP", "GLD", "USO",
        "CPER", "XLY", "XLP", "SMH")
REQUIRED_SERIES: tuple[str, ...] = (
    *(f"{t}:adj_close" for t in ETFS),
    "^VIX:close", "^VIX3M:close", "^VVIX:close", "^SKEW:close",
    "DGS3MO", "DGS1", "DGS2", "DGS10", "DGS30", "DFII10", "T10YIE", "WALCL", "WTREGEN", "RRPONTSYD",
    "CPIAUCSL", "PCEPILFE", "PAYEMS", "UNRATE", "M2SL", "ICSA",
    "CFTC_ES:lev_long", "CFTC_ES:lev_short", "CFTC_ES:am_long", "CFTC_ES:am_short",
    "CFTC_ES:oi", "NAAIM:number",
)


def all_specs(include_fomc: bool = True) -> tuple[FeatureSpec, ...]:
    """Specs of every built column (``days_to_fomc`` only when a calendar is configured)."""
    specs = SPECS + REGIME_SPECS + CANDIDATE_SPECS
    return specs if include_fomc else tuple(s for s in specs if s.name != "days_to_fomc")


def _days_to_next(dates: pd.DatetimeIndex, events: pd.DatetimeIndex) -> pd.Series:
    """Trading days from each date to the first event strictly after it.

    Events (08:30 ET releases, 14:00 ET FOMC) on day ``t`` happen before the 15:30 ET
    decision, so on an event day the count is to the following event.
    """
    days = business_days("nyse")
    ev = pd.DatetimeIndex(events).normalize().sort_values()
    nxt_i = ev.searchsorted(dates, side="right")
    out = np.full(len(dates), np.nan)
    ok = nxt_i < len(ev)
    nxt = ev[nxt_i[ok]]
    out[ok] = days.searchsorted(nxt, side="left") - days.searchsorted(dates[ok], side="left")
    return pd.Series(out, index=dates)


def _opex_week(dates: pd.DatetimeIndex) -> pd.Series:
    """1 if the date is in the Monday-Friday week of the month's third Friday."""
    first = dates.to_period("M").to_timestamp()
    third_friday = first + pd.to_timedelta((4 - first.day_of_week) % 7 + 14, unit="D")
    week_start = third_friday - pd.Timedelta(days=4)
    return pd.Series(((dates >= week_start) & (dates <= third_friday)).astype(float),
                     index=dates)


def _days_to_month_end(dates: pd.DatetimeIndex) -> pd.Series:
    days = business_days("nyse")
    month_end = dates.to_period("M").to_timestamp(how="end").normalize()
    last = days[days.searchsorted(month_end, side="right") - 1]
    return pd.Series(days.searchsorted(last) - days.searchsorted(dates), index=dates,
                     dtype=float)


def build_features(
    inputs: FeatureInputs,
    dates: pd.DatetimeIndex,
    price_read: PriceRead = "close_proxy",
) -> pd.DataFrame:
    """Build the feature panel for NYSE decision dates.

    Args:
        inputs: Point-in-time inputs (see :func:`regime.features.inputs.load_inputs`).
        dates: NYSE trading days, ascending.
        price_read: ``close_proxy`` for history (close stands in for the 15:30 snapshot)
            or ``decision`` for live snapshots.

    Returns:
        Frame indexed by date with one column per :func:`all_specs` entry.
    """
    cfg = load_config("model")["features"]
    dates = pd.DatetimeIndex(dates).normalize()
    p = Panels(inputs, dates, price_read)
    px = {t: p.get(f"{t}:adj_close") for t in ETFS}
    spy = px["SPY"]
    f: dict[str, pd.Series] = {}

    # Trend and momentum
    f["spy_dist_ma50"] = tf.dist_ma(spy, 50)
    f["spy_dist_ma200"] = tf.dist_ma(spy, 200)
    for n in (20, 60, 120, 252):
        f[f"spy_ret_{n}"] = tf.log_ret(spy, n)
    f["spy_dd_252"] = tf.drawdown(spy, 252)

    # Volatility
    vix, vix3m = p.get("^VIX:close"), p.get("^VIX3M:close")
    f["rv20"] = tf.realized_vol(spy, 20)
    f["vix"] = vix
    f["vix_vix3m"] = vix / vix3m
    f["vvix"] = p.get("^VVIX:close")
    f["vrp"] = vix - 100 * f["rv20"]
    f["skew"] = p.get("^SKEW:close")

    # Rates and Fed
    y = {k: p.get(k) for k in ("DGS3MO", "DGS1", "DGS2", "DGS10", "DGS30")}
    for k in ("DGS2", "DGS10", "DGS30"):
        f[k.lower()] = y[k]
        for n in (5, 20):
            f[f"{k.lower()}_chg{n}"] = y[k].diff(n)
    f["slope_2s10s"] = y["DGS10"] - y["DGS2"]
    f["slope_3m10y"] = y["DGS10"] - y["DGS3MO"]
    f["slope_2s10s_chg20"] = f["slope_2s10s"].diff(20)
    f["slope_3m2y_chg20"] = (y["DGS2"] - y["DGS3MO"]).diff(20)
    f["curve_fly_chg20"] = (2 * y["DGS1"] - y["DGS3MO"] - y["DGS2"]).diff(20)
    f["real10"] = p.get("DFII10")
    f["breakeven10"] = p.get("T10YIE")
    f["shy_ret_20"] = tf.log_ret(px["SHY"], 20)

    # Credit and liquidity
    zw = int(cfg["zscore_window"])
    f["hyg_ief_chg5"] = tf.ratio_trend(px["HYG"], px["IEF"], 5)
    f["hyg_ief_chg20"] = tf.ratio_trend(px["HYG"], px["IEF"], 20)
    f["hyg_ief_z"] = tf.zscore(np.log(px["HYG"] / px["IEF"]), zw)
    f["lqd_ief_chg20"] = tf.ratio_trend(px["LQD"], px["IEF"], 20)
    f["lqd_ief_z"] = tf.zscore(np.log(px["LQD"] / px["IEF"]), zw)
    rrp = p.get("RRPONTSYD").copy()  # billions; WALCL and WTREGEN are millions
    rrp[dates < pd.Timestamp(cfg["rrp_zero_before"])] = 0.0
    net_liq = p.get("WALCL") - p.get("WTREGEN") - 1000.0 * rrp
    f["net_liq_chg4w"] = tf.log_ret(net_liq, 20)
    f["net_liq_chg13w"] = tf.log_ret(net_liq, 65)

    # Breadth and cross-asset
    for a, b in (("RSP", "SPY"), ("IWM", "SPY"), ("XLY", "XLP"), ("SMH", "SPY"),
                 ("CPER", "GLD")):
        for n in (20, 60):
            f[f"{a.lower()}_{b.lower()}_{n}"] = tf.ratio_trend(px[a], px[b], n)
    for t in ("UUP", "GLD", "USO"):
        f[f"{t.lower()}_ret_20"] = tf.log_ret(px[t], 20)

    # Positioning
    pw = int(cfg["positioning_z_window"])
    oi = p.get("CFTC_ES:oi")
    lev = (p.get("CFTC_ES:lev_long") - p.get("CFTC_ES:lev_short")) / oi
    am = (p.get("CFTC_ES:am_long") - p.get("CFTC_ES:am_short")) / oi
    f["cftc_lev_net_z"] = tf.zscore(lev, pw, min_periods=zw)
    f["cftc_am_net_z"] = tf.zscore(am, pw, min_periods=zw)
    f["naaim"] = p.get("NAAIM:number")
    f["naaim_chg4w"] = f["naaim"].diff(20)

    # Macro releases (first-release values, release-to-release changes)
    mo, wk = 35, 8  # max days between consecutive monthly / weekly observations
    f["cpi_mom"] = p.derived("cpi_mom", "CPIAUCSL", release_change(log=True, max_gap_days=mo))
    f["cpi_mom_chg"] = p.derived("cpi_mom_chg", "CPIAUCSL",
                                 release_change_of_change(log=True, max_gap_days=mo))
    f["core_pce_mom"] = p.derived("core_pce_mom", "PCEPILFE",
                                  release_change(log=True, max_gap_days=mo))
    f["payrolls_chg"] = p.derived("payrolls_chg", "PAYEMS",
                                  release_change(log=False, max_gap_days=mo))
    f["payrolls_chg_diff"] = p.derived("payrolls_chg_diff", "PAYEMS",
                                       release_change_of_change(log=False, max_gap_days=mo))
    f["unrate_chg"] = p.derived("unrate_chg", "UNRATE",
                                release_change(log=False, max_gap_days=mo))
    f["claims_chg4w"] = p.derived("claims_chg4w", "ICSA",
                                  release_change(4, log=True, max_gap_days=4 * wk))
    f["m2_yoy"] = p.derived("m2_yoy", "M2SL", release_change(12, log=True,
                                                            max_gap_days=12 * 31 + 3))

    # Calendar (scheduled dates, known in advance)
    f["days_to_cpi"] = _days_to_next(dates, inputs.events.get("cpi", pd.DatetimeIndex([])))
    f["days_to_payrolls"] = _days_to_next(dates, inputs.events.get("payrolls",
                                                                    pd.DatetimeIndex([])))
    fomc = inputs.events.get("fomc", pd.DatetimeIndex([]))
    if len(fomc):
        f["days_to_fomc"] = _days_to_next(dates, fomc)
    f["opex_week"] = _opex_week(dates)
    f["days_to_month_end"] = _days_to_month_end(dates)

    # Regime (HMM) inputs: weekly-smoothed, rolling z-scored
    sm = int(cfg["regime_smoothing_days"])
    for b in REGIME_BASE + CANDIDATE_BASE:
        f[f"regime_{b}"] = tf.zscore(tf.smooth(f[b], sm), zw)

    out = pd.DataFrame(f, index=dates).replace([np.inf, -np.inf], np.nan)
    expected = [s.name for s in all_specs(include_fomc=bool(len(fomc)))]
    if set(out.columns) != set(expected):
        raise RuntimeError(f"Feature columns out of sync with SPECS: "
                           f"{set(out.columns) ^ set(expected)}")
    out = out[expected]
    out.index.name = "date"
    return out
