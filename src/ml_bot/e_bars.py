"""Candidate E higher-timeframe (12H / 1D) bar aggregation and causal base features."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .d_archive import SYMBOLS, now_ms, read_snapshot, versions
from .d_coverage import FIVE_MIN_MS, coverage
from .d_events import provenance
from .d_sim import DAY_MS, EIGHT_HOURS_MS, _valid_price, load_market_data
from .d_v2_signals import _coerce_date

__all__ = [
    "DEV_EVAL_CUTOFF_DATE",
    "FIVE_MIN_MS",
    "EIGHT_HOURS_MS",
    "TWELVE_HOURS_MS",
    "DAY_MS",
    "MODEL_DELAY_MS",
    "WARMUP_BARS_12H",
    "BARS_5M_PER_12H",
    "BARS_5M_PER_1D",
    "ARCHIVE_CUTOFF_MS",
    "COST_HURDLE_FRAC",
    "load_oi_5m_for_symbol",
    "aggregate_12h_bars",
    "aggregate_1d_bars",
    "compute_base_features",
    "build_htf_frames",
]

DEV_EVAL_CUTOFF_DATE = date(2024, 1, 1)
TWELVE_HOURS_MS = 12 * 3_600_000
MODEL_DELAY_MS = 300_000
WARMUP_BARS_12H = 120
BARS_5M_PER_12H = 144
BARS_5M_PER_1D = 288
ARCHIVE_CUTOFF_MS = 1797569637907
COST_HURDLE_FRAC = 0.0060

_EMA_FAST_ALPHA = 2.0 / 21.0
_EMA_SLOW_ALPHA = 2.0 / 61.0
_MAX_DAILY_AGE_DAYS = 3
_MAX_DAILY_AGE_MS = _MAX_DAILY_AGE_DAYS * DAY_MS


def _utc_day_start_ms(day: date) -> int:
    return int(datetime.combine(day, datetime.min.time(), UTC).timestamp()) * 1000


def _check_date_range(start: date, end: date, allow_eval: bool) -> tuple[date, date]:
    start_day = _coerce_date(start, "start")
    end_day = _coerce_date(end, "end")
    if start_day > end_day:
        raise ValueError("start must be on or before end")
    if not allow_eval and end_day >= DEV_EVAL_CUTOFF_DATE:
        raise ValueError("only development dates through 2023 permitted without allow_eval")
    return start_day, end_day


def _check_firewall(start: date, end: date, cutoff_ms: int, allow_eval: bool) -> tuple[date, date]:
    start_day, end_day = _check_date_range(start, end, allow_eval)
    if type(cutoff_ms) is not int or not 0 <= cutoff_ms <= now_ms():
        raise ValueError("cutoff_ms must be int in [0, now_ms()]")
    return start_day, end_day


def _to_int64_index(index: pd.Index, name: str) -> np.ndarray:
    try:
        numeric = pd.to_numeric(index, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be integer milliseconds") from exc
    arr = np.asarray(numeric, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or not np.all(arr == np.trunc(arr)):
        raise ValueError(f"{name} must contain finite integer milliseconds")
    return arr.astype(np.int64)


def load_oi_5m_for_symbol(
    root: Path,
    symbol: str,
    start: date,
    end: date,
    cutoff_ms: int,
    *,
    allow_eval: bool = False,
) -> tuple[pd.Series, dict]:
    """Load pinned 5m Binance metrics OI series for one symbol without forward-filling."""
    root_path = Path(root)
    start_day, end_day = _check_firewall(start, end, cutoff_ms, allow_eval)

    sources: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}
    timestamps: list[int] = []
    values: list[float] = []
    missing_slots = 0
    missing_snapshots = 0
    nonpositive_or_invalid_oi = 0

    current = start_day
    while current <= end_day:
        day_start_ms = _utc_day_start_ms(current)
        folder = root_path / "binance" / symbol / "metrics" / str(current)
        key = f"{symbol}/metrics/{current}"
        selected = versions(folder, cutoff_ms)
        if not selected:
            diagnostics[key] = "no snapshot at cutoff"
            missing_snapshots += 1
            missing_slots += BARS_5M_PER_1D
            current += timedelta(days=1)
            continue

        path = selected[-1]
        rows = read_snapshot(path)
        if any(
            r["symbol"] != symbol
            or r["venue"] != "binance"
            or not day_start_ms <= r["event_ms"] < day_start_ms + DAY_MS
            for r in rows
        ):
            raise ValueError(f"wrong source {path}")

        stats = coverage(rows, str(current))
        diagnostics[key] = stats
        if stats["duplicates"] or stats["invalid"]:
            raise ValueError(f"bad OI grid {key}")
        missing_slots += int(stats["missing"])

        sources[str(path.relative_to(root_path))] = provenance(path, rows[0]["payload_hash"])
        for row in rows:
            oi_raw = row.get("oi")
            if _valid_price(oi_raw):
                timestamps.append(int(row["event_ms"]))
                values.append(float(oi_raw))
            else:
                nonpositive_or_invalid_oi += 1

        current += timedelta(days=1)

    order = np.argsort(np.asarray(timestamps, dtype=np.int64), kind="mergesort")
    ts_arr = np.asarray(timestamps, dtype=np.int64)[order]
    val_arr = np.asarray(values, dtype=np.float64)[order]
    oi_series = pd.Series(val_arr, index=pd.Index(ts_arr, dtype="int64", name="event_ms"), name="oi", dtype="float64")

    info = {
        "sources": sources,
        "diagnostics": diagnostics,
        "missing_slots": missing_slots,
        "missing_snapshots": missing_snapshots,
        "observed_valid_oi": int(len(oi_series)),
        "nonpositive_or_invalid_oi": nonpositive_or_invalid_oi,
    }
    return oi_series, info


def _aggregate_grid_bars(
    bars_5m_perp: pd.DataFrame,
    start_day: date,
    end_day: date,
    bar_ms: int,
    bars_per_bucket: int,
) -> pd.DataFrame:
    """Strictly aggregate verified 5m perp bars onto a regular UTC grid (fail-closed)."""
    start_ms = _utc_day_start_ms(start_day)
    n_days = (end_day - start_day).days + 1
    end_excl_ms = start_ms + n_days * DAY_MS
    grid_open = np.arange(start_ms, end_excl_ms, bar_ms, dtype=np.int64)
    grid_end = grid_open + bar_ms
    n_buckets = len(grid_open)

    open_out = np.full(n_buckets, np.nan, dtype=np.float64)
    high_out = np.full(n_buckets, np.nan, dtype=np.float64)
    low_out = np.full(n_buckets, np.nan, dtype=np.float64)
    close_out = np.full(n_buckets, np.nan, dtype=np.float64)
    vol_out = np.full(n_buckets, np.nan, dtype=np.float64)
    tbuy_out = np.full(n_buckets, np.nan, dtype=np.float64)
    delta_out = np.full(n_buckets, np.nan, dtype=np.float64)
    valid_out = np.zeros(n_buckets, dtype=bool)

    required = ("end_ms", "open", "high", "low", "close", "volume", "taker_buy")
    if bars_5m_perp is not None and not bars_5m_perp.empty:
        missing_cols = [c for c in required if c not in bars_5m_perp.columns]
        if missing_cols:
            raise ValueError(f"bars_5m_perp missing required columns: {missing_cols}")

        ts_all = _to_int64_index(bars_5m_perp.index, "bars_5m_perp.index")
        in_range = (ts_all >= start_ms) & (ts_all < end_excl_ms)
        if np.any(in_range):
            sub_idx = np.flatnonzero(in_range)
            ts_sub = ts_all[sub_idx]
            order = np.argsort(ts_sub, kind="mergesort")
            sub_idx = sub_idx[order]
            ts_sub = ts_sub[order]

            o_arr = pd.to_numeric(bars_5m_perp["open"], errors="coerce").to_numpy(dtype=np.float64)[sub_idx]
            h_arr = pd.to_numeric(bars_5m_perp["high"], errors="coerce").to_numpy(dtype=np.float64)[sub_idx]
            l_arr = pd.to_numeric(bars_5m_perp["low"], errors="coerce").to_numpy(dtype=np.float64)[sub_idx]
            c_arr = pd.to_numeric(bars_5m_perp["close"], errors="coerce").to_numpy(dtype=np.float64)[sub_idx]
            v_arr = pd.to_numeric(bars_5m_perp["volume"], errors="coerce").to_numpy(dtype=np.float64)[sub_idx]
            tb_arr = pd.to_numeric(bars_5m_perp["taker_buy"], errors="coerce").to_numpy(dtype=np.float64)[sub_idx]

            end_arr = pd.to_numeric(bars_5m_perp["end_ms"], errors="coerce").to_numpy(dtype=np.float64)[sub_idx]
            end_ok = np.isfinite(end_arr) & (end_arr == (ts_sub + FIVE_MIN_MS))

            rel = ts_sub - start_ms
            bucket_ids = rel // bar_ms
            on_grid = (rel % FIVE_MIN_MS) == 0

            # Duplicate timestamps anywhere invalidate their bucket.
            _, counts = np.unique(ts_sub, return_counts=True)
            is_dup_group = counts > 1
            dup_mask = np.repeat(is_dup_group, counts)

            row_ok = (
                on_grid
                & end_ok
                & (~dup_mask)
                & np.isfinite(o_arr) & (o_arr > 0.0)
                & np.isfinite(h_arr) & (h_arr > 0.0)
                & np.isfinite(l_arr) & (l_arr > 0.0)
                & np.isfinite(c_arr) & (c_arr > 0.0)
                & (l_arr <= o_arr) & (o_arr <= h_arr)
                & (l_arr <= c_arr) & (c_arr <= h_arr)
                & np.isfinite(v_arr) & (v_arr >= 0.0)
                & np.isfinite(tb_arr) & (tb_arr >= 0.0) & (tb_arr <= v_arr)
            )

            # Locate contiguous slices per bucket (ts_sub is sorted ascending).
            boundaries = np.flatnonzero(np.diff(bucket_ids)) + 1
            starts = np.concatenate(([0], boundaries))
            ends = np.concatenate((boundaries, [len(bucket_ids)]))

            for s, e in zip(starts, ends):
                if (e - s) != bars_per_bucket:
                    continue
                if not np.all(row_ok[s:e]):
                    continue
                b = int(bucket_ids[s])
                vol_sum = float(np.sum(v_arr[s:e]))
                tb_sum = float(np.sum(tb_arr[s:e]))
                delta_sum = 2.0 * tb_sum - vol_sum
                open_out[b] = float(o_arr[s])
                high_out[b] = float(np.max(h_arr[s:e]))
                low_out[b] = float(np.min(l_arr[s:e]))
                close_out[b] = float(c_arr[e - 1])
                vol_out[b] = vol_sum
                tbuy_out[b] = tb_sum
                delta_out[b] = delta_sum
                valid_out[b] = True

    return pd.DataFrame(
        {
            "end_ms": grid_end,
            "open": open_out,
            "high": high_out,
            "low": low_out,
            "close": close_out,
            "volume": vol_out,
            "taker_buy": tbuy_out,
            "delta": delta_out,
            "bar_valid": valid_out,
        },
        index=pd.Index(grid_open, dtype="int64", name="open_ms"),
    )


def aggregate_12h_bars(
    bars_5m_perp: pd.DataFrame,
    start: date,
    end: date,
    *,
    oi_5m: pd.Series | None = None,
    allow_eval: bool = False,
) -> pd.DataFrame:
    """Build exact regular UTC 12H bar grid from verified 5m perp bars and optional 5m OI."""
    start_day, end_day = _check_date_range(start, end, allow_eval)

    df = _aggregate_grid_bars(bars_5m_perp, start_day, end_day, TWELVE_HOURS_MS, BARS_5M_PER_12H)
    end_ms = df["end_ms"].to_numpy(dtype=np.int64)

    oi_out = np.full(len(df), np.nan, dtype=np.float64)
    if oi_5m is not None and not oi_5m.empty:
        oi_ts = _to_int64_index(oi_5m.index, "oi_5m.index")
        if len(np.unique(oi_ts)) != len(oi_ts):
            raise ValueError("oi_5m index must not contain duplicates")
        oi_vals = pd.to_numeric(oi_5m, errors="coerce").to_numpy(dtype=np.float64)
        clean = pd.Series(oi_vals, index=oi_ts)
        target_ms = end_ms - FIVE_MIN_MS
        sampled = clean.reindex(target_ms).to_numpy(dtype=np.float64)
        good = np.isfinite(sampled) & (sampled > 0.0)
        oi_out[good] = sampled[good]

    df.insert(1, "model_available_ms", end_ms + MODEL_DELAY_MS)
    df["oi"] = oi_out
    return df


def aggregate_1d_bars(
    bars_5m_perp: pd.DataFrame,
    start: date,
    end: date,
    *,
    allow_eval: bool = False,
) -> pd.DataFrame:
    """Build exact regular UTC 1D bar grid with causal TR, ATR_14, log returns, and sigma_hat."""
    start_day, end_day = _check_date_range(start, end, allow_eval)

    base = _aggregate_grid_bars(bars_5m_perp, start_day, end_day, DAY_MS, BARS_5M_PER_1D)
    n = len(base)
    valid = base["bar_valid"].to_numpy(dtype=bool)
    high = base["high"].to_numpy(dtype=np.float64)
    low = base["low"].to_numpy(dtype=np.float64)
    close = base["close"].to_numpy(dtype=np.float64)

    tr_1d = np.full(n, np.nan, dtype=np.float64)
    log_ret_1d = np.full(n, np.nan, dtype=np.float64)
    last_valid_idx = -1
    last_valid_close = np.nan

    for i in range(n):
        if not valid[i]:
            continue
        if last_valid_idx >= 0 and (i - last_valid_idx) <= _MAX_DAILY_AGE_DAYS:
            prev_c = last_valid_close
            tr_1d[i] = max(high[i] - low[i], abs(high[i] - prev_c), abs(low[i] - prev_c))
        if i > 0 and valid[i - 1]:
            log_ret_1d[i] = math.log(close[i] / close[i - 1])
        last_valid_idx = i
        last_valid_close = close[i]

    tr_s = pd.Series(tr_1d, index=base.index, dtype="float64")
    lr_s = pd.Series(log_ret_1d, index=base.index, dtype="float64")
    atr_14 = tr_s.rolling(window=14, min_periods=11).mean()
    sigma_hat = math.sqrt(365.0) * lr_s.rolling(window=20, min_periods=15).std(ddof=1)

    return base.drop(columns=["taker_buy", "delta"]).assign(
        tr_1d=tr_s, atr_14=atr_14, log_ret_1d=lr_s, sigma_hat=sigma_hat
    )


def _asof_bind_daily(
    bar_end_ms: np.ndarray,
    daily_end_ms: np.ndarray,
    daily_vals: np.ndarray,
) -> np.ndarray:
    """Strictly causal backward as-of bind from completed daily bars (day_end_ms <= bar_end_ms)."""
    out = np.full(len(bar_end_ms), np.nan, dtype=np.float64)
    finite_mask = np.isfinite(daily_vals)
    if not np.any(finite_mask):
        return out
    d_end = daily_end_ms[finite_mask]
    d_val = daily_vals[finite_mask]

    idx = np.searchsorted(d_end, bar_end_ms, side="right") - 1
    has_match = idx >= 0
    matched = np.where(has_match, idx, 0)
    age = bar_end_ms - d_end[matched]
    ok = has_match & (age >= 0) & (age <= _MAX_DAILY_AGE_MS)
    out[ok] = d_val[matched[ok]]
    return out


def compute_base_features(bars_12h: pd.DataFrame, bars_1d: pd.DataFrame) -> pd.DataFrame:
    """Bind causal 1D ATR_14 / sigma_hat and compute frozen-on-gap 12H EMAs and base_dir."""
    df = bars_12h.copy(deep=True)
    n = len(df)

    bar_end_ms = df["end_ms"].to_numpy(dtype=np.int64)
    valid = df["bar_valid"].to_numpy(dtype=bool)
    close = df["close"].to_numpy(dtype=np.float64)

    daily_end_ms = bars_1d["end_ms"].to_numpy(dtype=np.int64)
    daily_atr = bars_1d["atr_14"].to_numpy(dtype=np.float64)
    daily_sig = bars_1d["sigma_hat"].to_numpy(dtype=np.float64)

    atr_14 = _asof_bind_daily(bar_end_ms, daily_end_ms, daily_atr)
    sigma_hat = _asof_bind_daily(bar_end_ms, daily_end_ms, daily_sig)

    ema_fast = np.full(n, np.nan, dtype=np.float64)
    ema_slow = np.full(n, np.nan, dtype=np.float64)
    ef = math.nan
    es = math.nan
    initialized = False

    for i in range(n):
        if valid[i] and math.isfinite(close[i]) and close[i] > 0.0:
            if not initialized:
                ef = close[i]
                es = close[i]
                initialized = True
            else:
                ef = _EMA_FAST_ALPHA * close[i] + (1.0 - _EMA_FAST_ALPHA) * ef
                es = _EMA_SLOW_ALPHA * close[i] + (1.0 - _EMA_SLOW_ALPHA) * es
        ema_fast[i] = ef
        ema_slow[i] = es

    is_warmup = np.arange(n, dtype=np.int64) < WARMUP_BARS_12H
    r1_dist = 2.5 * atr_14
    cost_hurdle_ok = valid & ((r1_dist / close) >= COST_HURDLE_FRAC)

    base_dir = np.full(n, "unavailable", dtype=object)
    inputs_ok = (
        (~is_warmup)
        & valid
        & np.isfinite(atr_14) & (atr_14 > 0.0)
        & np.isfinite(sigma_hat) & (sigma_hat > 0.0)
    )
    long_mask = inputs_ok & (ema_fast > ema_slow) & (close > ema_slow)
    short_mask = inputs_ok & (ema_fast < ema_slow) & (close < ema_slow)
    neutral_mask = inputs_ok & (~long_mask) & (~short_mask)
    base_dir[long_mask] = "long"
    base_dir[short_mask] = "short"
    base_dir[neutral_mask] = "neutral"

    df["atr_14"] = atr_14
    df["sigma_hat"] = sigma_hat
    df["ema_fast"] = ema_fast
    df["ema_slow"] = ema_slow
    df["is_warmup"] = is_warmup
    df["r1_dist"] = r1_dist
    df["cost_hurdle_ok"] = cost_hurdle_ok
    df["base_dir"] = base_dir
    return df


def build_htf_frames(
    root: Path,
    start: date,
    end: date,
    cutoff_ms: int = ARCHIVE_CUTOFF_MS,
    *,
    allow_eval: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[tuple[str, str], pd.DataFrame], dict[str, pd.DataFrame], dict]:
    """Load pinned 5m bars, funding, and OI, returning causal HTF base frames for all symbols."""
    root_path = Path(root)
    start_day, end_day = _check_firewall(start, end, cutoff_ms, allow_eval)

    bars_5m, funding, market_meta = load_market_data(
        root_path, start_day, end_day, cutoff_ms, allow_eval=allow_eval,
    )

    htf_frames: dict[str, pd.DataFrame] = {}
    sources = dict(market_meta.get("sources", {}))
    diagnostics = dict(market_meta.get("diagnostics", {}))
    oi_info_by_symbol: dict[str, dict] = {}

    for symbol in SYMBOLS:
        oi_5m, oi_info = load_oi_5m_for_symbol(
            root_path, symbol, start_day, end_day, cutoff_ms, allow_eval=allow_eval,
        )
        sources.update(oi_info["sources"])
        diagnostics.update(oi_info["diagnostics"])
        oi_info_by_symbol[symbol] = {
            k: v for k, v in oi_info.items() if k not in ("sources", "diagnostics")
        }

        perp_df = bars_5m[(symbol, "perp")]
        bars_12h = aggregate_12h_bars(perp_df, start_day, end_day, oi_5m=oi_5m, allow_eval=allow_eval)
        bars_1d = aggregate_1d_bars(perp_df, start_day, end_day, allow_eval=allow_eval)
        htf_frames[symbol] = compute_base_features(bars_12h, bars_1d)

    meta = {
        "start": str(start_day),
        "end": str(end_day),
        "cutoff_ms": cutoff_ms,
        "allow_eval": allow_eval,
        "symbols": list(SYMBOLS),
        "sources": sources,
        "diagnostics": diagnostics,
        "oi_info": oi_info_by_symbol,
    }
    return htf_frames, bars_5m, funding, meta
