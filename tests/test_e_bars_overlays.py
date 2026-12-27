"""Tests for Candidate E HTF bar aggregation, causality, missing-data handling, and Tier 2 overlays."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_bot.e_bars import (
    ARCHIVE_CUTOFF_MS,
    BARS_5M_PER_12H,
    DAY_MS,
    EIGHT_HOURS_MS,
    FIVE_MIN_MS,
    MODEL_DELAY_MS,
    TWELVE_HOURS_MS,
    WARMUP_BARS_12H,
    aggregate_1d_bars,
    aggregate_12h_bars,
    build_htf_frames,
    compute_base_features,
    load_oi_5m_for_symbol,
)
from ml_bot.e_overlays import (
    add_overlay_a_features,
    add_overlay_b_states,
    compute_bull_flip_confirm,
    enrich_htf_frames,
    extract_overlay_c_triggers,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = REPO_ROOT / "data" / "candidate_d"
EVENTS_V2_PATH = (
    ARCHIVE_ROOT / "events_v2" / f"2021-12-01-2023-12-31-{ARCHIVE_CUTOFF_MS}" / "events.parquet"
)


def _utc_ms(day: date) -> int:
    return int(datetime.combine(day, datetime.min.time(), UTC).timestamp()) * 1000


def _make_5m_bars(
    start: date,
    end: date,
    *,
    seed: int = 7,
) -> pd.DataFrame:
    """Create a complete synthetic 5m perp bar DataFrame spanning [start, end]."""
    rng = np.random.default_rng(seed)
    start_ms = _utc_ms(start)
    n_days = (end - start).days + 1
    n_bars = n_days * 288
    ts = start_ms + np.arange(n_bars, dtype=np.int64) * FIVE_MIN_MS
    shocks = rng.normal(0.0002, 0.005, size=n_bars)
    closes = 100.0 * np.exp(np.cumsum(shocks))
    opens = np.concatenate(([100.0], closes[:-1]))
    spread = np.abs(rng.normal(0.0, 0.005 * 0.5, size=n_bars))
    highs = np.maximum(opens, closes) * (1.0 + spread)
    lows = np.minimum(opens, closes) * (1.0 - spread)
    volumes = rng.uniform(10.0, 100.0, size=n_bars)
    taker_buys = volumes * rng.uniform(0.3, 0.7, size=n_bars)
    return pd.DataFrame(
        {
            "end_ms": ts + FIVE_MIN_MS,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "taker_buy": taker_buys,
        },
        index=pd.Index(ts, dtype="int64", name="event_ms"),
    )


def _make_oi_5m(bars_5m: pd.DataFrame, *, base_oi: float = 1_000_000.0, seed: int = 11) -> pd.Series:
    rng = np.random.default_rng(seed)
    n = len(bars_5m)
    vals = base_oi * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=n)))
    return pd.Series(vals, index=bars_5m.index.copy(), name="oi", dtype="float64")


def _make_funding(start: date, end: date, *, rate_fn=None, seed: int = 13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_ms = _utc_ms(start)
    end_excl_ms = start_ms + ((end - start).days + 1) * DAY_MS
    slots = np.arange(start_ms, end_excl_ms, EIGHT_HOURS_MS, dtype=np.int64)
    if rate_fn is None:
        rates = rng.normal(0.0001, 0.0002, size=len(slots))
    else:
        rates = np.asarray([float(rate_fn(i, int(s))) for i, s in enumerate(slots)], dtype=np.float64)
    return pd.DataFrame(
        {"event_ms": slots, "rate": rates},
        index=pd.Index(slots, dtype="int64", name="slot_ms"),
    )


def _make_synthetic_12h(
    start: date,
    n_bars: int,
    *,
    close: float = 100.0,
    atr: float = 2.0,
    ema_slow: float = 100.0,
    ema_fast: float = 100.0,
    base_dir: str = "neutral",
) -> pd.DataFrame:
    start_ms = _utc_ms(start)
    open_ms = start_ms + np.arange(n_bars, dtype=np.int64) * TWELVE_HOURS_MS
    end_ms = open_ms + TWELVE_HOURS_MS
    return pd.DataFrame(
        {
            "end_ms": end_ms,
            "model_available_ms": end_ms + MODEL_DELAY_MS,
            "open": np.full(n_bars, close, dtype=np.float64),
            "high": np.full(n_bars, close + 0.5, dtype=np.float64),
            "low": np.full(n_bars, close - 0.5, dtype=np.float64),
            "close": np.full(n_bars, close, dtype=np.float64),
            "volume": np.full(n_bars, 1000.0, dtype=np.float64),
            "taker_buy": np.full(n_bars, 500.0, dtype=np.float64),
            "delta": np.zeros(n_bars, dtype=np.float64),
            "bar_valid": np.ones(n_bars, dtype=bool),
            "oi": np.full(n_bars, 1_000_000.0, dtype=np.float64),
            "atr_14": np.full(n_bars, atr, dtype=np.float64),
            "sigma_hat": np.full(n_bars, 0.5, dtype=np.float64),
            "ema_fast": np.full(n_bars, ema_fast, dtype=np.float64),
            "ema_slow": np.full(n_bars, ema_slow, dtype=np.float64),
            "is_warmup": np.arange(n_bars) < WARMUP_BARS_12H,
            "r1_dist": np.full(n_bars, 2.5 * atr, dtype=np.float64),
            "cost_hurdle_ok": np.ones(n_bars, dtype=bool),
            "base_dir": np.full(n_bars, base_dir, dtype=object),
        },
        index=pd.Index(open_ms, dtype="int64", name="open_ms"),
    )


def test_holdout_firewall_blocks_2024_and_later(tmp_path: Path) -> None:
    empty_5m = pd.DataFrame()
    for bad_end in (date(2024, 1, 1), date(2024, 6, 15)):
        with pytest.raises(ValueError, match="2023"):
            load_oi_5m_for_symbol(
                tmp_path, "BTCUSDT", date(2023, 12, 30), bad_end, ARCHIVE_CUTOFF_MS,
            )
        with pytest.raises(ValueError, match="2023"):
            build_htf_frames(
                tmp_path, date(2023, 12, 30), bad_end, ARCHIVE_CUTOFF_MS,
            )
        with pytest.raises(ValueError, match="2023"):
            aggregate_12h_bars(empty_5m, date(2023, 12, 30), bad_end)
        with pytest.raises(ValueError, match="2023"):
            aggregate_1d_bars(empty_5m, date(2023, 12, 30), bad_end)

    # extract_overlay_c_triggers allows 2023-12-31T23:30:00Z, rejects 2024-01-01T00:00:00Z.
    dec31_last_open = _utc_ms(date(2023, 12, 31)) + DAY_MS - 1_800_000
    jan01_open = _utc_ms(date(2024, 1, 1))
    base_row = {
        "symbol": "BTCUSDT",
        "event": True,
        "direction": "long",
        "votes": 2,
        "two_plus": True,
        "flow_group": "long",
        "positioning": "neutral",
        "cross": "long",
    }
    ok_df = pd.DataFrame([
        {**base_row, "open_ms": dec31_last_open, "end_ms": jan01_open, "model_available_ms": jan01_open + MODEL_DELAY_MS}
    ])
    parsed = extract_overlay_c_triggers(ok_df)
    assert len(parsed["BTCUSDT"]) == 1

    bad_df = pd.DataFrame([
        {**base_row, "open_ms": jan01_open, "end_ms": jan01_open + 1_800_000, "model_available_ms": jan01_open + 1_800_000 + MODEL_DELAY_MS}
    ])
    with pytest.raises(ValueError, match="2023"):
        extract_overlay_c_triggers(bad_df)


def test_firewall_rejects_bad_range_and_cutoff(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="start"):
        load_oi_5m_for_symbol(
            tmp_path, "BTCUSDT", date(2023, 1, 5), date(2023, 1, 1), ARCHIVE_CUTOFF_MS,
        )
    with pytest.raises(ValueError, match="cutoff_ms"):
        build_htf_frames(
            tmp_path, date(2023, 1, 1), date(2023, 1, 2), cutoff_ms=-1,
        )


def test_future_perturbation_bit_identical_causality() -> None:
    start = date(2022, 1, 1)
    end = date(2022, 6, 15)  # 166 days = 332 12H bars (well past warmup & quantiles)

    bars_a = _make_5m_bars(start, end, seed=101)
    oi_a = _make_oi_5m(bars_a, seed=202)
    fund_a = _make_funding(start, end, seed=303)

    # Cutoff T at an exact 12H boundary well past warmup and quantile windows.
    cutoff_day = date(2022, 5, 10)
    T_ms = _utc_ms(cutoff_day) + TWELVE_HOURS_MS  # 12:00 UTC

    # Perturb everything strictly AFTER T_ms.
    bars_b = bars_a.copy(deep=True)
    future_bars = bars_b.index >= T_ms  # 5m bars opening at or after T_ms (end_ms > T_ms)
    bars_b.loc[future_bars, ["open", "high", "low", "close"]] *= 3.7
    bars_b.loc[future_bars, ["volume", "taker_buy"]] *= 9.2

    oi_b = oi_a.copy(deep=True)
    oi_b.loc[oi_b.index >= T_ms] *= 0.15

    fund_b = fund_a.copy(deep=True)
    fund_b.loc[fund_b.index > T_ms, "rate"] = -0.05

    def _run_pipeline(b5: pd.DataFrame, oi: pd.Series, fd: pd.DataFrame):
        b12 = aggregate_12h_bars(b5, start, end, oi_5m=oi)
        b1d = aggregate_1d_bars(b5, start, end)
        base = compute_base_features(b12, b1d)
        enriched = enrich_htf_frames({"BTCUSDT": base}, {"BTCUSDT": fd})["BTCUSDT"]
        return b12, b1d, base, enriched

    b12_a, b1d_a, base_a, enr_a = _run_pipeline(bars_a, oi_a, fund_a)
    b12_b, b1d_b, base_b, enr_b = _run_pipeline(bars_b, oi_b, fund_b)

    mask_12 = b12_a["end_ms"] <= T_ms
    mask_1d = b1d_a["end_ms"] <= T_ms
    assert mask_12.sum() > 200
    assert mask_1d.sum() > 100

    pd.testing.assert_frame_equal(b12_a.loc[mask_12], b12_b.loc[mask_12], check_exact=True)
    pd.testing.assert_frame_equal(b1d_a.loc[mask_1d], b1d_b.loc[mask_1d], check_exact=True)
    pd.testing.assert_frame_equal(base_a.loc[mask_12], base_b.loc[mask_12], check_exact=True)
    pd.testing.assert_frame_equal(enr_a.loc[mask_12], enr_b.loc[mask_12], check_exact=True)


def test_missing_single_5m_bar_fails_closed_and_freezes_state() -> None:
    start = date(2022, 1, 1)
    end = date(2022, 3, 20)  # 79 days = 158 12H bars
    bars = _make_5m_bars(start, end, seed=19)
    oi = _make_oi_5m(bars, seed=29)

    # Drop 1 of 144 bars from 2022-03-10 [00:00, 12:00).
    gap_open_ms = _utc_ms(date(2022, 3, 10))
    drop_ts = gap_open_ms + 42 * FIVE_MIN_MS
    bars_gapped = bars.drop(index=drop_ts)

    # Also drop the exact OI timestamp at end_ms - 300_000 for 2022-03-11 00:00 UTC close.
    missing_oi_bucket = _utc_ms(date(2022, 3, 10)) + TWELVE_HOURS_MS
    missing_oi_ts = missing_oi_bucket + TWELVE_HOURS_MS - FIVE_MIN_MS
    oi_gapped = oi.drop(index=missing_oi_ts)

    b12 = aggregate_12h_bars(bars_gapped, start, end, oi_5m=oi_gapped)
    b1d = aggregate_1d_bars(bars_gapped, start, end)
    base = compute_base_features(b12, b1d)

    # 12H bar with 143/144 5m bars must be completely invalid & NaN.
    assert bool(b12.loc[gap_open_ms, "bar_valid"]) is False
    for col in ("open", "high", "low", "close", "volume", "taker_buy", "delta"):
        assert math.isnan(b12.loc[gap_open_ms, col])

    # Sibling 12H bar [12:00, 24:00) on the same day is unaffected (144/144 valid).
    assert bool(b12.loc[missing_oi_bucket, "bar_valid"]) is True
    # Missing OI does NOT forward-fill.
    assert math.isnan(b12.loc[missing_oi_bucket, "oi"])

    # Daily bar missing 1 of 288 bars is invalid.
    assert bool(b1d.loc[gap_open_ms, "bar_valid"]) is False
    assert math.isnan(b1d.loc[gap_open_ms, "tr_1d"])
    assert math.isnan(b1d.loc[gap_open_ms, "log_ret_1d"])

    # Day immediately following an invalid 1D bar: log_ret_1d MUST be NaN (no 2-day jump),
    # while tr_1d may still use the prior valid close within <= 3 days.
    next_day_ms = gap_open_ms + DAY_MS
    assert bool(b1d.loc[next_day_ms, "bar_valid"]) is True
    assert math.isnan(b1d.loc[next_day_ms, "log_ret_1d"])
    assert math.isfinite(b1d.loc[next_day_ms, "tr_1d"])

    # EMAs freeze cleanly across the invalid 12H bar.
    prev_open_ms = gap_open_ms - TWELVE_HOURS_MS
    assert base.loc[gap_open_ms, "ema_fast"] == base.loc[prev_open_ms, "ema_fast"]
    assert base.loc[gap_open_ms, "ema_slow"] == base.loc[prev_open_ms, "ema_slow"]
    assert base.loc[gap_open_ms, "base_dir"] == "unavailable"
    assert bool(base.loc[gap_open_ms, "cost_hurdle_ok"]) is False

    # Overlay B state freezes cleanly across invalid bar.
    ovb = add_overlay_b_states(base, k1=3.5, k2=2.0, suffix="k20")
    assert ovb.loc[gap_open_ms, "ovB_state_k20"] == ovb.loc[prev_open_ms, "ovB_state_k20"]
    assert bool(ovb.loc[gap_open_ms, "ovB_stage1_trigger_k20"]) is False
    assert bool(ovb.loc[gap_open_ms, "ovB_stage2_trigger_k20"]) is False
    assert bool(ovb.loc[gap_open_ms, "ovB_stage3_trigger_k20"]) is False


def test_missing_funding_slot_propagates_nan_f_deform() -> None:
    start = date(2022, 1, 1)
    end = date(2022, 4, 15)
    bars = _make_5m_bars(start, end, seed=31)
    oi = _make_oi_5m(bars, seed=32)
    fund = _make_funding(start, end, seed=33)

    # Drop one 8h funding slot on 2022-04-01 00:00 UTC.
    drop_slot = _utc_ms(date(2022, 4, 1))
    fund_gap = fund.drop(index=drop_slot)

    b12 = aggregate_12h_bars(bars, start, end, oi_5m=oi)
    b1d = aggregate_1d_bars(bars, start, end)
    base = compute_base_features(b12, b1d)
    ova = add_overlay_a_features(base, fund_gap)

    # At 2022-04-01 00:00 UTC close, latest slot is drop_slot -> f_deform must be NaN and ovA_available False.
    bar_open = drop_slot - TWELVE_HOURS_MS
    assert math.isnan(ova.loc[bar_open, "f_sw"])
    assert math.isnan(ova.loc[bar_open, "f_deform"])
    assert bool(ova.loc[bar_open, "ovA_available"]) is False
    assert bool(ova.loc[bar_open, "ovA_crowded_unflushed_long"]) is False
    assert bool(ova.loc[bar_open, "ovA_crowded_unflushed_short"]) is False


def test_invalid_ohlc_or_duplicate_invalidates_12h_bucket() -> None:
    start = date(2022, 1, 1)
    end = date(2022, 1, 2)
    bars = _make_5m_bars(start, end, seed=5)
    # Corrupt taker_buy > volume in bucket 0.
    bad = bars.copy(deep=True)
    first_ts = int(bad.index[0])
    bad.loc[first_ts, "taker_buy"] = bad.loc[first_ts, "volume"] + 1.0
    # Add duplicate timestamp in bucket 1.
    dup_row = bad.iloc[[BARS_5M_PER_12H]].copy()
    bad_dup = pd.concat([bad, dup_row])

    b12 = aggregate_12h_bars(bad_dup, start, end)
    assert bool(b12.iloc[0]["bar_valid"]) is False
    assert bool(b12.iloc[1]["bar_valid"]) is False
    assert bool(b12.iloc[2]["bar_valid"]) is True
    assert bool(b12.iloc[3]["bar_valid"]) is True


def test_overlay_a_stationary_vs_trending_and_rms_floor() -> None:
    start = date(2022, 1, 1)
    n_bars = 160  # 80 days
    end = start + timedelta(days=79)

    # Identical high positive funding in both scenarios (include final 00:00 UTC close slot).
    fund_high = _make_funding(start, end + timedelta(days=1), rate_fn=lambda i, s: 0.0001 if i < 150 else 0.0010)

    # Stationary price with tiny noise (so sigma_12h > 0 but 7d move ~ 0).
    rng = np.random.default_rng(77)
    stat_df = _make_synthetic_12h(start, n_bars, close=100.0)
    stat_close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=n_bars)))
    stat_close[-15:] = stat_close[-15]  # zero 7d travel
    stat_df["close"] = stat_close

    # Strongly trending price over the last 7d (14 bars).
    trend_df = stat_df.copy(deep=True)
    trend_close = stat_close.copy()
    trend_close[-14:] = stat_close[-15] * np.exp(np.linspace(0.01, 0.25, 14))
    trend_df["close"] = trend_close

    ova_stat = add_overlay_a_features(stat_df, fund_high)
    ova_trend = add_overlay_a_features(trend_df, fund_high)

    assert np.isfinite(ova_stat["f_deform"].iloc[-1])
    assert np.isfinite(ova_trend["f_deform"].iloc[-1])
    assert abs(ova_stat["f_deform"].iloc[-1]) > abs(ova_trend["f_deform"].iloc[-1]) * 3.0

    # Zero funding series must hit RMS floor without division by zero / inf.
    fund_zero = _make_funding(start, end + timedelta(days=1), rate_fn=lambda i, s: 0.0)
    ova_zero = add_overlay_a_features(stat_df, fund_zero)
    assert np.isfinite(ova_zero["f_deform"].iloc[-1])
    assert ova_zero["f_deform"].iloc[-1] == 0.0


def test_overlay_a_oi_flush_and_funding_flip_clear_crowded_flag() -> None:
    start = date(2022, 1, 1)
    n_bars = 220  # 110 days (past q_def_80 & q_oi_75 warmup)
    end = start + timedelta(days=109)

    rng = np.random.default_rng(42)
    df = _make_synthetic_12h(start, n_bars, close=100.0)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=n_bars)))
    closes[-20:] = closes[-20]  # flat recent price -> high f_deform
    df["close"] = closes

    # Steady rising OI with tiny noise historically and positive drift in the final 4 bars (no random flush).
    oi_rets = rng.normal(0.0, 0.005, size=n_bars)
    oi_rets[-8:] = 0.005
    oi_vals = 1_000_000.0 * np.exp(np.cumsum(oi_rets))
    df["oi"] = oi_vals

    # Modest positive funding historically, then sustained high positive funding at the end.
    fund = _make_funding(start, end + timedelta(days=1), rate_fn=lambda i, s: 0.0001 if i < 290 else 0.0020)
    ova_base = add_overlay_a_features(df, fund)
    assert bool(ova_base["ovA_available"].iloc[-1]) is True
    assert bool(ova_base["crowded_long"].iloc[-1]) is True
    assert bool(ova_base["oi_flush_recent_long"].iloc[-1]) is False
    assert bool(ova_base["ovA_crowded_unflushed_long"].iloc[-1]) is True

    # Warmup bars always have ovA_available == False; bar 120 has finite q_def_80 & ovA_available == True.
    assert bool(ova_base["ovA_available"].iloc[WARMUP_BARS_12H - 1]) is False
    assert np.isfinite(ova_base["f_deform"].iloc[WARMUP_BARS_12H])
    assert np.isfinite(ova_base["q_def_80"].iloc[WARMUP_BARS_12H])
    assert bool(ova_base["ovA_available"].iloc[WARMUP_BARS_12H]) is True

    # Inject a sharp OI drop 2 bars ago -> clears ovA_crowded_unflushed_long.
    df_flush = df.copy(deep=True)
    df_flush.iloc[-1, df_flush.columns.get_loc("oi")] = df_flush["oi"].iloc[-3] * 0.70
    ova_flush = add_overlay_a_features(df_flush, fund)
    assert bool(ova_flush["crowded_long"].iloc[-1]) is True
    assert bool(ova_flush["oi_flush_bar"].iloc[-1]) is True
    assert bool(ova_flush["ovA_crowded_unflushed_long"].iloc[-1]) is False

    # Half-open (end_ms - 48h, end_ms] check: slot at EXACTLY end_ms - 48h is EXCLUDED (6 slots, not 7).
    end_last = int(df["end_ms"].iloc[-1])
    fund_edge = fund.copy(deep=True)
    fund_edge.loc[end_last - 48 * 3_600_000, "rate"] = -0.00001
    ova_edge = add_overlay_a_features(df, fund_edge)
    assert bool(ova_edge["funding_reset_long"].iloc[-1]) is False

    # Slot at end_last - 40h IS inside (end_ms - 48h, end_ms] -> funding_reset_long clears flag.
    fund_flip = fund.copy(deep=True)
    fund_flip.loc[end_last - 40 * 3_600_000, "rate"] = -0.00001
    ova_flip = add_overlay_a_features(df, fund_flip)
    assert bool(ova_flip["funding_reset_long"].iloc[-1]) is True
    assert bool(ova_flip["ovA_crowded_unflushed_long"].iloc[-1]) is False


def test_overlay_b_full_lifecycle_and_revert() -> None:
    start = date(2022, 1, 1)
    n_bars = 170  # 120 warmup + 50 post-warmup
    df = _make_synthetic_12h(start, n_bars, close=100.0, atr=2.0, ema_slow=100.0, base_dir="short")
    df["high"] = 100.0
    df["low"] = 99.0

    # Bar 120: crash dd_atr = (92 - 100) / 2 = -4.0 <= -3.5, close < ema_slow (100) -> CASCADE (low=90)
    b = 120
    df.iloc[b, df.columns.get_loc("close")] = 92.0
    df.iloc[b, df.columns.get_loc("low")] = 90.0
    # Bars 121..123 (cascade_bars=1..3): stay low
    for i in range(121, 124):
        df.iloc[i, df.columns.get_loc("close")] = 91.5
        df.iloc[i, df.columns.get_loc("low")] = 90.0
    # Bar 124 (cascade_bars=4): bounce_atr = (94.4 - 90) / 2 = 2.2 >= 2.0 (but < 2.5!)
    # k2=2.0 -> RANGE_FORMING (Stage 1), k2=2.5 -> stays CASCADE!
    df.iloc[124, df.columns.get_loc("close")] = 94.4
    df.iloc[124, df.columns.get_loc("low")] = 92.0
    # Bars 125..127 (range_bars=1..3): hold above range_low=90
    for i in range(125, 128):
        df.iloc[i, df.columns.get_loc("close")] = 94.0
        df.iloc[i, df.columns.get_loc("low")] = 92.5
    # Bar 128 (range_bars=4): higher-low retest! low=91.5 <= 90+2.0=92.0, close=93.0 > 90+2.5=92.5 -> Stage 2
    df.iloc[128, df.columns.get_loc("low")] = 91.5
    df.iloc[128, df.columns.get_loc("close")] = 93.0
    # Bar 129 (range_bars=5): another qualifying retest -> Stage 2 must NOT fire twice!
    df.iloc[129, df.columns.get_loc("low")] = 91.2
    df.iloc[129, df.columns.get_loc("close")] = 93.2
    # Bar 130 (range_bars=6): base_dir turns "long" -> RANGE_FORMING -> NORMAL (Stage 3)
    df.iloc[130, df.columns.get_loc("close")] = 102.0
    df.iloc[130, df.columns.get_loc("low")] = 99.0
    df.iloc[130, df.columns.get_loc("base_dir")] = "long"

    out_k20 = add_overlay_b_states(df, k1=3.5, k2=2.0, suffix="k20")
    out_k25 = add_overlay_b_states(df, k1=3.5, k2=2.5, suffix="k25")

    assert out_k20["ovB_state_k20"].iloc[119] == "NORMAL"
    assert out_k20["ovB_state_k20"].iloc[120] == "CASCADE"
    assert bool(out_k20["ovB_long_blocked_k20"].iloc[120]) is True
    assert out_k20["ovB_state_k20"].iloc[123] == "CASCADE"
    # Stage 1 separation between k2=2.0 and k2=2.5:
    assert out_k20["ovB_state_k20"].iloc[124] == "RANGE_FORMING"
    assert bool(out_k20["ovB_stage1_trigger_k20"].iloc[124]) is True
    assert out_k20["ovB_range_low_k20"].iloc[124] == 90.0
    assert out_k25["ovB_state_k25"].iloc[124] == "CASCADE"
    assert bool(out_k25["ovB_stage1_trigger_k25"].iloc[124]) is False
    # Stage 2 fires once at bar 128 only:
    assert bool(out_k20["ovB_stage2_trigger_k20"].iloc[128]) is True
    assert bool(out_k20["ovB_stage2_trigger_k20"].iloc[129]) is False
    # Stage 3 fires at bar 130:
    assert out_k20["ovB_state_k20"].iloc[130] == "NORMAL"
    assert bool(out_k20["ovB_stage3_trigger_k20"].iloc[130]) is True

    # Test RANGE_FORMING -> CASCADE revert on close < range_low:
    df_rev = df.copy(deep=True)
    df_rev.iloc[126, df_rev.columns.get_loc("close")] = 89.0
    df_rev.iloc[126, df_rev.columns.get_loc("low")] = 88.5
    out_rev = add_overlay_b_states(df_rev, k1=3.5, k2=2.0, suffix="k20")
    assert out_rev["ovB_state_k20"].iloc[125] == "RANGE_FORMING"
    assert out_rev["ovB_state_k20"].iloc[126] == "CASCADE"
    assert out_rev["ovB_cascade_low_k20"].iloc[126] == 88.5
    assert math.isnan(out_rev["ovB_range_low_k20"].iloc[126])


def test_overlay_b_timeout_exit_without_stage3() -> None:
    start = date(2022, 1, 1)
    n_bars = 170
    df = _make_synthetic_12h(start, n_bars, close=100.0, atr=2.0, ema_slow=100.0, base_dir="neutral")
    df["high"] = 100.0
    df["low"] = 99.0
    df.iloc[120, df.columns.get_loc("close")] = 92.0
    df.iloc[120, df.columns.get_loc("low")] = 90.0
    for i in range(121, 124):
        df.iloc[i, df.columns.get_loc("close")] = 92.0
        df.iloc[i, df.columns.get_loc("low")] = 90.0
    for i in range(124, 160):
        df.iloc[i, df.columns.get_loc("close")] = 96.0
        df.iloc[i, df.columns.get_loc("low")] = 94.0

    out = add_overlay_b_states(df, k1=3.5, k2=2.0, suffix="k20")
    assert out["ovB_state_k20"].iloc[124] == "RANGE_FORMING"
    # At bar 124 + 28 = 152, range_bars reaches 28 -> exits to NORMAL without Stage 3.
    assert out["ovB_state_k20"].iloc[151] == "RANGE_FORMING"
    assert out["ovB_state_k20"].iloc[152] == "NORMAL"
    assert bool(out["ovB_stage3_trigger_k20"].iloc[152]) is False


def test_extract_overlay_c_triggers() -> None:
    events = pd.DataFrame(
        [
            {
                "symbol": "BTCUSDT", "open_ms": 1000, "end_ms": 2000, "model_available_ms": 2300,
                "event": True, "direction": "long", "votes": 2, "two_plus": True,
                "flow_group": "long", "positioning": "neutral", "cross": "long",
            },
            {
                "symbol": "BTCUSDT", "open_ms": 500, "end_ms": 1500, "model_available_ms": 1800,
                "event": True, "direction": "short", "votes": 2, "two_plus": True,
                "flow_group": "short", "positioning": "short", "cross": "neutral",
            },
            {
                "symbol": "BTCUSDT", "open_ms": 3000, "end_ms": 4000, "model_available_ms": 4300,
                "event": False, "direction": "long", "votes": 3, "two_plus": True,
                "flow_group": "long", "positioning": "long", "cross": "long",
            },
            {
                "symbol": "BTCUSDT", "open_ms": 4000, "end_ms": 5000, "model_available_ms": 5300,
                "event": True, "direction": "neutral", "votes": 0, "two_plus": False,
                "flow_group": "neutral", "positioning": "neutral", "cross": "neutral",
            },
        ]
    )
    out = extract_overlay_c_triggers(events)
    btc = out["BTCUSDT"]
    eth = out["ETHUSDT"]
    assert list(btc.index) == [1800, 2300]
    assert btc.index.name == "model_available_ms"
    assert list(btc["is_two_plus"]) == [True, True]
    assert list(btc["is_flow_cross"]) == [False, True]
    assert eth.empty
    assert eth.index.name == "model_available_ms"


def test_compute_bull_flip_confirm_streak_across_gap() -> None:
    start = date(2022, 1, 1)
    n_bars = 128
    df = _make_synthetic_12h(start, n_bars, close=100.0, atr=2.0, ema_slow=100.0, ema_fast=101.0)
    # Warmup bar 119 satisfies condition, but MUST NOT carry into post-warmup.
    df.iloc[119, df.columns.get_loc("close")] = 105.0
    # Bar 120: cond True (1st valid post-warmup bar -> False)
    df.iloc[120, df.columns.get_loc("close")] = 103.0
    # Bar 121: invalid gap -> False, preserves streak
    df.iloc[121, df.columns.get_loc("bar_valid")] = False
    df.iloc[121, df.columns.get_loc("close")] = np.nan
    # Bar 122: cond True -> 2nd consecutive VALID bar -> True!
    df.iloc[122, df.columns.get_loc("close")] = 102.5
    # Bar 123: cond False (close <= ema_slow + atr) -> False, resets streak
    df.iloc[123, df.columns.get_loc("close")] = 102.0
    # Bar 124: cond True -> False (only 1st bar after reset)
    df.iloc[124, df.columns.get_loc("close")] = 103.0
    # Bar 125: cond True -> True
    df.iloc[125, df.columns.get_loc("close")] = 103.0

    sig = compute_bull_flip_confirm(df)
    assert list(sig.iloc[119:126]) == [False, False, False, True, False, False, True]


# ---------------------------------------------------------------------------
# 7. Real-archive dev-only integrity smoke test (2021-12-01..2023-12-31 ONLY)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not ARCHIVE_ROOT.exists(), reason="pinned archive not present")
def test_real_archive_dev_integrity_smoke() -> None:
    start = date(2021, 12, 1)
    end = date(2023, 12, 31)
    htf_frames, _bars_5m, funding, _meta = build_htf_frames(
        ARCHIVE_ROOT, start, end, cutoff_ms=ARCHIVE_CUTOFF_MS, allow_eval=False,
    )
    enriched = enrich_htf_frames(htf_frames, funding)

    expected_rows = ((end - start).days + 1) * 2
    assert len(enriched["BTCUSDT"]) == expected_rows
    assert len(enriched["ETHUSDT"]) == expected_rows

    # Known excluded/outage perp days must yield bar_valid == False.
    for day_str in ("2022-06-23", "2022-07-04", "2023-11-14"):
        d_ms = _utc_ms(date.fromisoformat(day_str))
        assert bool(enriched["BTCUSDT"].loc[d_ms, "bar_valid"]) is False
        assert bool(enriched["ETHUSDT"].loc[d_ms, "bar_valid"]) is False
    eth_may1_ms = _utc_ms(date(2022, 5, 1))
    assert bool(enriched["ETHUSDT"].loc[eth_may1_ms, "bar_valid"]) is False
    assert bool(enriched["BTCUSDT"].loc[eth_may1_ms, "bar_valid"]) is True

    # Post-warmup ATR_14, f_deform, q_def_80, and ovA_available zero-gap warmup check (no returns computed!).
    for sym in ("BTCUSDT", "ETHUSDT"):
        post = enriched[sym].loc[~enriched[sym]["is_warmup"]]
        # Bar 120 (2022-01-30 00:00 UTC) must be immediately initialized with zero post-warmup gap.
        first_post = post.iloc[0]
        assert np.isfinite(first_post["f_deform"]), f"{sym} bar 120 f_deform is NaN"
        assert np.isfinite(first_post["q_def_80"]), f"{sym} bar 120 q_def_80 is NaN"
        assert bool(first_post["ovA_available"]) is True, f"{sym} bar 120 ovA_available is False"
        atr_cov = float(np.isfinite(post["atr_14"]).mean())
        fdef_cov = float(np.isfinite(post["f_deform"]).mean())
        ova_cov = float(post["ovA_available"].mean())
        assert atr_cov > 0.99, f"{sym} post-warmup atr_14 coverage too low: {atr_cov:.4f}"
        assert fdef_cov > 0.98, f"{sym} post-warmup f_deform coverage too low: {fdef_cov:.4f}"
        assert ova_cov > 0.98, f"{sym} post-warmup ovA_available coverage too low: {ova_cov:.4f}"

    if EVENTS_V2_PATH.exists():
        events_v2_df = pd.read_parquet(EVENTS_V2_PATH)
        ovc = extract_overlay_c_triggers(events_v2_df)
        assert not ovc["BTCUSDT"].empty
        assert not ovc["ETHUSDT"].empty
        assert ovc["BTCUSDT"].index.is_monotonic_increasing
        assert ovc["ETHUSDT"].index.is_monotonic_increasing
