"""Candidate E causal Tier 2 overlays: Funding Deformation (A), Cascade Lock (B), Flow Override (C), and Runner/Partial helpers (D)."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from .e_bars import DEV_EVAL_CUTOFF_DATE, EIGHT_HOURS_MS

__all__ = [
    "add_overlay_a_features",
    "add_overlay_b_states",
    "extract_overlay_c_triggers",
    "compute_bull_flip_confirm",
    "enrich_htf_frames",
]

_FUNDING_RMS_FLOOR = 0.0001
_FUNDING_STD_CLIP = 4.0
_FUNDING_RMS_WINDOW = 90
_FUNDING_RMS_MIN_PERIODS = 45
_FUNDING_SUM_WINDOW = 21
_FUNDING_MAX_AGE_MS = 16 * 3_600_000
_FUNDING_RESET_LOOKBACK_MS = 48 * 3_600_000
_VOL_7D_FLOOR = 1e-4
_DEV_EVAL_CUTOFF_MS = int(datetime.combine(DEV_EVAL_CUTOFF_DATE, datetime.min.time(), UTC).timestamp()) * 1000


def _normalize_funding_series(funding_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted unique (slot_ms, rate) arrays with finite funding rates."""
    if "rate" not in funding_df.columns:
        raise ValueError("funding_df must contain 'rate'")

    raw_slots = funding_df["slot_ms"] if "slot_ms" in funding_df.columns else pd.Series(funding_df.index)
    slots_num = pd.to_numeric(raw_slots, errors="coerce").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(slots_num)) or not np.all(slots_num == np.trunc(slots_num)):
        raise ValueError("funding_df slot_ms must be finite integers")
    slots_arr = slots_num.astype(np.int64)
    if len(np.unique(slots_arr)) != len(slots_arr):
        raise ValueError("funding_df must not contain duplicate slot_ms")

    rates_arr = pd.to_numeric(funding_df["rate"], errors="coerce").to_numpy(dtype=np.float64)
    rates_arr = np.where(np.isfinite(rates_arr), rates_arr, np.nan)

    order = np.argsort(slots_arr, kind="mergesort")
    return slots_arr[order], rates_arr[order]


def add_overlay_a_features(bars_12h: pd.DataFrame, funding_df: pd.DataFrame) -> pd.DataFrame:
    """Add causal Overlay A Funding-Time Deformation and OI-flush gating columns."""
    df = bars_12h.copy(deep=True)
    n = len(df)
    end_ms = df["end_ms"].to_numpy(dtype=np.int64)
    bar_valid = df["bar_valid"].to_numpy(dtype=bool)

    is_warmup = df["is_warmup"].to_numpy(dtype=bool)

    # Build regular 8h funding grid so missing slots are explicit NaNs.
    f_sw = np.full(n, np.nan, dtype=np.float64)
    funding_reset_long = np.zeros(n, dtype=bool)
    funding_reset_short = np.zeros(n, dtype=bool)

    slots_sorted, rates_sorted = _normalize_funding_series(funding_df)
    if len(slots_sorted) > 0:
        grid_min = int((slots_sorted[0] // EIGHT_HOURS_MS) * EIGHT_HOURS_MS)
        grid_max = int((slots_sorted[-1] // EIGHT_HOURS_MS) * EIGHT_HOURS_MS)
        grid_slots = np.arange(grid_min, grid_max + EIGHT_HOURS_MS, EIGHT_HOURS_MS, dtype=np.int64)
        snapped_slots = (slots_sorted // EIGHT_HOURS_MS) * EIGHT_HOURS_MS
        if len(np.unique(snapped_slots)) != len(snapped_slots):
            raise ValueError("funding_df contains multiple rows in the same 8h slot")

        grid_rates = np.full(len(grid_slots), np.nan, dtype=np.float64)
        pos = (snapped_slots - grid_min) // EIGHT_HOURS_MS
        grid_rates[pos] = rates_sorted

        r_s = pd.Series(grid_rates, index=grid_slots, dtype="float64")
        rms_prior = np.sqrt(
            (r_s * r_s)
            .shift(1)
            .rolling(window=_FUNDING_RMS_WINDOW, min_periods=_FUNDING_RMS_MIN_PERIODS)
            .mean()
        )
        scale_f = np.maximum(rms_prior, _FUNDING_RMS_FLOOR)
        f_std = (r_s / scale_f).clip(lower=-_FUNDING_STD_CLIP, upper=_FUNDING_STD_CLIP)
        # Missing rate or missing scale propagates as NaN cleanly.
        sw_grid = f_std.rolling(window=_FUNDING_SUM_WINDOW, min_periods=_FUNDING_SUM_WINDOW).sum()
        sw_vals = sw_grid.to_numpy(dtype=np.float64)

        # Map each 12H close to its canonical latest 8h slot <= end_ms (exact grid slot).
        target_slot = (end_ms // EIGHT_HOURS_MS) * EIGHT_HOURS_MS
        age = end_ms - target_slot
        in_grid = (
            (target_slot >= grid_min)
            & (target_slot <= grid_max)
            & (age >= 0)
            & (age <= _FUNDING_MAX_AGE_MS)
        )
        if np.any(in_grid):
            idx = ((target_slot[in_grid] - grid_min) // EIGHT_HOURS_MS).astype(np.int64)
            f_sw[in_grid] = sw_vals[idx]

        # Funding sign reset within trailing half-open 48h (end_ms - 48h, end_ms] (exact 6 slots).
        finite_f = np.isfinite(rates_sorted)
        fs_fin = slots_sorted[finite_f]
        fr_fin = rates_sorted[finite_f]
        if len(fs_fin) > 0:
            lo_idx = np.searchsorted(fs_fin, end_ms - _FUNDING_RESET_LOOKBACK_MS, side="right")
            hi_idx = np.searchsorted(fs_fin, end_ms, side="right")
            for i in range(n):
                lo, hi = int(lo_idx[i]), int(hi_idx[i])
                if hi > lo:
                    window_rates = fr_fin[lo:hi]
                    funding_reset_long[i] = bool(np.any(window_rates <= 0.0))
                    funding_reset_short[i] = bool(np.any(window_rates >= 0.0))

    # Price-travel denominator on the regular 12H grid.
    close_raw = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)
    close_clean = np.where(bar_valid & np.isfinite(close_raw) & (close_raw > 0.0), close_raw, np.nan)
    close_s = pd.Series(close_clean, index=df.index, dtype="float64")

    log_ret_12h = np.log(close_s / close_s.shift(1))
    ret_7d = np.log(close_s / close_s.shift(14))

    sigma_12h = log_ret_12h.shift(1).rolling(window=60, min_periods=30).std(ddof=1)
    vol_7d = sigma_12h * math.sqrt(14.0)
    f_sw_s = pd.Series(f_sw, index=df.index, dtype="float64")

    denom = 1.0 + ret_7d.abs() / np.maximum(vol_7d, _VOL_7D_FLOOR)
    f_deform = f_sw_s / denom
    q_def_80 = (
        f_deform.abs()
        .shift(1)
        .rolling(window=120, min_periods=60)
        .quantile(0.80, interpolation="linear")
    )

    f_def_arr = f_deform.to_numpy(dtype=np.float64)
    q_def_arr = q_def_80.to_numpy(dtype=np.float64)
    ov_a_available = np.isfinite(f_def_arr) & np.isfinite(q_def_arr) & (~is_warmup)
    crowded_long = np.isfinite(f_def_arr) & np.isfinite(q_def_arr) & (f_def_arr > q_def_arr)
    crowded_short = np.isfinite(f_def_arr) & np.isfinite(q_def_arr) & (f_def_arr < -q_def_arr)

    # OI flush gate (strictly causal, no forward-fill).
    oi_raw = pd.to_numeric(df["oi"], errors="coerce").to_numpy(dtype=np.float64)
    oi_clean = np.where(np.isfinite(oi_raw) & (oi_raw > 0.0), oi_raw, np.nan)
    oi_s = pd.Series(oi_clean, index=df.index, dtype="float64")
    doi_24h = oi_s / oi_s.shift(2) - 1.0
    q_oi_75 = (
        doi_24h.abs()
        .shift(1)
        .rolling(window=120, min_periods=60)
        .quantile(0.75, interpolation="linear")
    )

    doi_arr = doi_24h.to_numpy(dtype=np.float64)
    q_oi_arr = q_oi_75.to_numpy(dtype=np.float64)
    oi_flush_bar = np.isfinite(doi_arr) & np.isfinite(q_oi_arr) & (doi_arr < -q_oi_arr)
    oi_flush_4bar = (
        pd.Series(oi_flush_bar.astype(np.float64), index=df.index)
        .rolling(window=4, min_periods=1)
        .max()
        .to_numpy(dtype=np.float64)
        > 0.5
    )

    oi_flush_recent_long = oi_flush_4bar | funding_reset_long
    oi_flush_recent_short = oi_flush_4bar | funding_reset_short

    df["f_sw"] = f_sw
    df["ret_7d"] = ret_7d.to_numpy(dtype=np.float64)
    df["vol_7d"] = vol_7d.to_numpy(dtype=np.float64)
    df["f_deform"] = f_def_arr
    df["q_def_80"] = q_def_arr
    df["crowded_long"] = crowded_long
    df["crowded_short"] = crowded_short
    df["doi_24h"] = doi_arr
    df["q_oi_75"] = q_oi_arr
    df["oi_flush_bar"] = oi_flush_bar
    df["funding_reset_long"] = funding_reset_long
    df["funding_reset_short"] = funding_reset_short
    df["oi_flush_recent_long"] = oi_flush_recent_long
    df["oi_flush_recent_short"] = oi_flush_recent_short
    df["ovA_available"] = ov_a_available
    df["ovA_crowded_unflushed_long"] = crowded_long & (~oi_flush_recent_long) & (~is_warmup)
    df["ovA_crowded_unflushed_short"] = crowded_short & (~oi_flush_recent_short) & (~is_warmup)
    return df


def add_overlay_b_states(
    bars_12h: pd.DataFrame,
    *,
    k1: float = 3.5,
    k2: float = 2.0,
    suffix: str = "k20",
) -> pd.DataFrame:
    """Add deterministic 3-state Overlay B Cascade Lock & Staged Re-Entry columns."""
    df = bars_12h.copy(deep=True)
    n = len(df)
    valid = df["bar_valid"].to_numpy(dtype=bool)
    high_raw = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=np.float64)
    low_raw = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=np.float64)
    close_raw = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)
    atr_arr = pd.to_numeric(df["atr_14"], errors="coerce").to_numpy(dtype=np.float64)
    ema_slow = pd.to_numeric(df["ema_slow"], errors="coerce").to_numpy(dtype=np.float64)
    base_dir = df["base_dir"].to_numpy(dtype=object)

    is_warmup = df["is_warmup"].to_numpy(dtype=bool)

    high_clean = pd.Series(
        np.where(valid & np.isfinite(high_raw) & (high_raw > 0.0), high_raw, np.nan),
        index=df.index,
        dtype="float64",
    )
    high_20d = high_clean.shift(1).rolling(window=40, min_periods=32).max().to_numpy(dtype=np.float64)

    close_clean = np.where(valid & np.isfinite(close_raw) & (close_raw > 0.0), close_raw, np.nan)
    atr_pos = np.where(np.isfinite(atr_arr) & (atr_arr > 0.0), atr_arr, np.nan)
    dd_atr = (close_clean - high_20d) / atr_pos

    state_out = np.full(n, "NORMAL", dtype=object)
    cascade_low_out = np.full(n, np.nan, dtype=np.float64)
    range_low_out = np.full(n, np.nan, dtype=np.float64)
    bounce_atr_out = np.full(n, np.nan, dtype=np.float64)
    stage1_out = np.zeros(n, dtype=bool)
    stage2_out = np.zeros(n, dtype=bool)
    stage3_out = np.zeros(n, dtype=bool)

    state = "NORMAL"
    cascade_low = math.nan
    range_low = math.nan
    cascade_bars = 0
    range_bars = 0
    stage2_fired = False

    for i in range(n):
        if is_warmup[i]:
            continue

        bar_inputs_ok = (
            valid[i]
            and math.isfinite(atr_arr[i]) and atr_arr[i] > 0.0
            and math.isfinite(ema_slow[i]) and ema_slow[i] > 0.0
        )
        if not bar_inputs_ok:
            # Freeze state without mutating trackers or emitting triggers.
            state_out[i] = state
            cascade_low_out[i] = cascade_low
            range_low_out[i] = range_low
            continue

        c = close_raw[i]
        lo = low_raw[i]
        atr = atr_arr[i]
        es = ema_slow[i]

        if state == "NORMAL":
            if math.isfinite(dd_atr[i]) and dd_atr[i] <= -k1 and c < es:
                state = "CASCADE"
                cascade_low = lo
                cascade_bars = 0
                bounce_atr_out[i] = (c - cascade_low) / atr
        elif state == "CASCADE":
            cascade_low = min(cascade_low, lo)
            cascade_bars += 1
            bounce = (c - cascade_low) / atr
            bounce_atr_out[i] = bounce
            if bounce >= k2 and cascade_bars >= 4:
                state = "RANGE_FORMING"
                range_low = cascade_low
                cascade_low = math.nan
                range_bars = 0
                stage2_fired = False
                stage1_out[i] = True
        elif state == "RANGE_FORMING":
            if c < range_low:
                state = "CASCADE"
                cascade_low = lo
                cascade_bars = 0
                range_low = math.nan
                bounce_atr_out[i] = (c - cascade_low) / atr
            else:
                range_bars += 1
                if (
                    not stage2_fired
                    and range_bars >= 4
                    and lo <= range_low + 1.0 * atr
                    and c > range_low + 1.25 * atr
                ):
                    stage2_fired = True
                    stage2_out[i] = True
                if base_dir[i] == "long" or range_bars >= 28:
                    reclaim_long = base_dir[i] == "long"
                    state = "NORMAL"
                    range_low = math.nan
                    if reclaim_long:
                        stage3_out[i] = True

        state_out[i] = state
        cascade_low_out[i] = cascade_low
        range_low_out[i] = range_low

    df["high_20d"] = high_20d
    df["dd_atr"] = dd_atr
    df[f"ovB_state_{suffix}"] = state_out
    df[f"ovB_cascade_low_{suffix}"] = cascade_low_out
    df[f"ovB_range_low_{suffix}"] = range_low_out
    df[f"ovB_bounce_atr_{suffix}"] = bounce_atr_out
    df[f"ovB_long_blocked_{suffix}"] = state_out == "CASCADE"
    df[f"ovB_stage1_trigger_{suffix}"] = stage1_out
    df[f"ovB_stage2_trigger_{suffix}"] = stage2_out
    df[f"ovB_stage3_trigger_{suffix}"] = stage3_out
    return df


def extract_overlay_c_triggers(
    events_v2_df: pd.DataFrame,
    *,
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT"),
    allow_eval: bool = False,
) -> dict[str, pd.DataFrame]:
    """Filter frozen Candidate D v2 triggers read-only per symbol, indexed by model_available_ms."""
    required = {
        "symbol", "open_ms", "end_ms", "model_available_ms", "event",
        "direction", "votes", "two_plus", "flow_group", "positioning", "cross",
    }
    missing = sorted(required - set(events_v2_df.columns))
    if missing:
        raise ValueError(f"events_v2_df missing required columns: {missing}")

    if not allow_eval and not events_v2_df.empty:
        open_ms_vals = pd.to_numeric(events_v2_df["open_ms"], errors="coerce").to_numpy(dtype=np.float64)
        if np.any(np.isfinite(open_ms_vals) & (open_ms_vals >= _DEV_EVAL_CUTOFF_MS)):
            raise ValueError("only development dates through 2023 permitted without allow_eval")

    triggers = events_v2_df[
        events_v2_df["event"].astype(bool) & events_v2_df["direction"].isin(["long", "short"])
    ].copy()

    result: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        sub = triggers[triggers["symbol"] == sym].sort_values("model_available_ms", kind="mergesort").copy()
        out = pd.DataFrame(
            {
                "open_ms": sub["open_ms"].astype("int64").to_numpy(),
                "end_ms": sub["end_ms"].astype("int64").to_numpy(),
                "direction": sub["direction"].astype("object").to_numpy(),
                "votes": sub["votes"].astype("int64").to_numpy(),
                "two_plus": sub["two_plus"].astype("bool").to_numpy(),
                "flow_group": sub["flow_group"].astype("object").to_numpy(),
                "positioning": sub["positioning"].astype("object").to_numpy(),
                "cross": sub["cross"].astype("object").to_numpy(),
            },
            index=pd.Index(sub["model_available_ms"].astype("int64").to_numpy(), dtype="int64", name="model_available_ms"),
        )
        out["is_two_plus"] = out["two_plus"].astype("bool")
        out["is_flow_cross"] = (
            (out["flow_group"] == out["direction"])
            & (out["cross"] == out["direction"])
        ).astype("bool")
        result[sym] = out

    return result


def compute_bull_flip_confirm(bars_12h: pd.DataFrame) -> pd.Series:
    """Return True iff bull-flip condition held on both bar t and the prior valid post-warmup 12H bar."""
    n = len(bars_12h)
    valid = bars_12h["bar_valid"].to_numpy(dtype=bool)
    ema_fast = pd.to_numeric(bars_12h["ema_fast"], errors="coerce").to_numpy(dtype=np.float64)
    ema_slow = pd.to_numeric(bars_12h["ema_slow"], errors="coerce").to_numpy(dtype=np.float64)
    close = pd.to_numeric(bars_12h["close"], errors="coerce").to_numpy(dtype=np.float64)
    atr_14 = pd.to_numeric(bars_12h["atr_14"], errors="coerce").to_numpy(dtype=np.float64)

    is_warmup = bars_12h["is_warmup"].to_numpy(dtype=bool)

    out = np.zeros(n, dtype=bool)
    prev_cond = False

    for i in range(n):
        if is_warmup[i]:
            continue

        bar_inputs_ok = (
            valid[i]
            and math.isfinite(ema_fast[i]) and ema_fast[i] > 0.0
            and math.isfinite(ema_slow[i]) and ema_slow[i] > 0.0
            and math.isfinite(atr_14[i]) and atr_14[i] > 0.0
        )
        if not bar_inputs_ok:
            # Do not reset or advance the consecutive valid-bar streak.
            continue

        cond = (ema_fast[i] > ema_slow[i]) and (close[i] > ema_slow[i] + 1.0 * atr_14[i])
        out[i] = bool(cond and prev_cond)
        prev_cond = cond

    return pd.Series(out, index=bars_12h.index, name="ovD_bull_flip_2bar", dtype="bool")


def enrich_htf_frames(
    htf_frames: dict[str, pd.DataFrame],
    funding: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Apply Overlays A, B (k2=2.0 & k2=2.5), and D bull-flip confirmation to each symbol frame."""
    enriched: dict[str, pd.DataFrame] = {}
    for sym, frame in htf_frames.items():
        out = add_overlay_a_features(frame, funding[sym])
        out = add_overlay_b_states(out, k1=3.5, k2=2.0, suffix="k20")
        out = add_overlay_b_states(out, k1=3.5, k2=2.5, suffix="k25")
        out["ovD_bull_flip_2bar"] = compute_bull_flip_confirm(out)
        enriched[sym] = out
    return enriched
