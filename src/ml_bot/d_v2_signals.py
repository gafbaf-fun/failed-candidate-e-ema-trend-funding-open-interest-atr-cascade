"""Candidate D v2 causal signal generation, publishing, and offline replay verification."""

from __future__ import annotations

import argparse
import calendar
import json
import math
import numbers
import os
import platform
import tempfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow

from .d_archive import ROOT, SYMBOLS, digest, now_ms, read_snapshot, sync_directory, versions
from .d_events import FIELDS, STEP, load_day, provenance
from .d_features import _clean_numeric, _finite, _prior_quantile, features
from .d_funding import funding_coverage
from .d_votes import VALID, _merge, decide, transition

__all__ = [
    "EDGE_V2",
    "FUNDING_MAX_AGE_MS",
    "HTF_SMA_WINDOW",
    "WARMUP_SLOTS",
    "v2_features",
    "classify_v2_bar",
    "_window_merge",
    "events_v2",
    "validate_v2",
    "build_v2",
    "publish_v2",
    "replay_v2",
    "main",
]

EDGE_V2 = 0.005
MISSING = "unavailable"
DAY_MS = 86_400_000
SLOTS_PER_DAY = 48
MODEL_DELAY_MS = 300_000
EIGHT_HOURS_MS = 8 * 3_600_000
FUNDING_MAX_AGE_MS = 16 * 3_600_000
HTF_SMA_WINDOW = 336
WARMUP_SLOTS = 2880
DEFAULT_CONFIRM_WINDOW = 4

_DIRECTIONAL = frozenset({"long", "short"})
_RANGE_KEYS = ("high", "low", "prior_high", "prior_low", "close")
_V2_QUANTILE_COLUMNS = (
    "q_flow_75",
    "q_sell_75",
    "q_volume_75",
    "q_move_75",
    "q_oi_75",
    "q_med_50",
)
_V2_REQUIRED_COLUMNS = (
    "open_ms",
    "end_ms",
    "model_available_ms",
    "symbol",
    "flow",
    "absorption",
    "buildup",
    "release",
    "sequence",
    "cross_raw",
    "flow_group_raw",
    "positioning_raw",
    "same_bar_direction",
    "same_bar_votes",
    "same_bar_bucket",
    "flow_group",
    "positioning",
    "cross",
    "direction",
    "votes",
    "bucket",
    "two_plus",
    "event",
    "reason",
    "in_favorable_half",
    "htf_trend",
    "htf_aligned",
    "funding_favorable",
    "prior_funding_rate",
    "close",
    "htf_sma",
)
_INT_COLUMNS = ("open_ms", "end_ms", "model_available_ms", "same_bar_votes", "votes")
_BOOL_COLUMNS = ("two_plus", "event", "in_favorable_half", "htf_aligned", "funding_favorable")
_FLOAT_COLUMNS = ("prior_funding_rate", "close", "htf_sma")


def _finite_float(value: Any) -> float:
    """Return finite float value or NaN when missing/non-finite."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return float("nan")
    if isinstance(value, numbers.Real):
        out = float(value)
        return out if math.isfinite(out) else float("nan")
    return float("nan")


def valid(row: Any, *keys: str) -> bool:
    """Return True only when every requested key exists and is finite real."""
    for key in keys:
        value = row.get(key)
        if value is None or isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            return False
        if not math.isfinite(float(value)):
            return False
    return True


def side(long_cond: bool, short_cond: bool) -> str:
    """Map directional predicates to long/short/conflicted/neutral."""
    if long_cond and short_cond:
        return "conflicted"
    return "long" if long_cond else "short" if short_cond else "neutral"


def _index_to_ms(index: pd.Index) -> np.ndarray:
    """Convert a monotonic bar index (int ms or DatetimeIndex) into int64 ms."""
    if pd.api.types.is_datetime64_any_dtype(index):
        dt_index = pd.DatetimeIndex(index)
        if dt_index.tz is not None:
            dt_index = dt_index.tz_convert("UTC")
        return dt_index.as_unit("ms").asi8.astype(np.int64, copy=False)
    try:
        numeric = pd.to_numeric(index, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("index must be integer milliseconds or timestamps when funding_df is provided") from exc
    arr = numeric.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(arr)) or not np.all(arr == np.trunc(arr)):
        raise ValueError("index must contain finite integer milliseconds")
    return arr.astype(np.int64)


def _prior_funding_series(index: pd.Index, funding_df: pd.DataFrame | None) -> pd.Series:
    """Look up the latest realized 8h funding rate with slot_ms <= open_ms and age <= 16h."""
    if funding_df is None or funding_df.empty:
        return pd.Series(np.nan, index=index, dtype="float64")
    if not isinstance(funding_df, pd.DataFrame):
        raise TypeError("funding_df must be a pandas DataFrame or None")
    if "rate" not in funding_df.columns:
        raise ValueError("funding_df must contain 'rate'")

    raw_slots = funding_df["slot_ms"] if "slot_ms" in funding_df.columns else pd.Series(funding_df.index)
    slots_num = pd.to_numeric(raw_slots, errors="coerce")
    if bool(slots_num.isna().any()):
        raise ValueError("funding_df slot_ms must be finite integers")
    slots_float = slots_num.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(slots_float)) or not np.all(slots_float == np.trunc(slots_float)):
        raise ValueError("funding_df slot_ms must be finite integers")
    slots_arr = slots_float.astype(np.int64)
    rates_arr = _clean_numeric(funding_df["rate"]).to_numpy(dtype=np.float64)

    order = np.argsort(slots_arr, kind="mergesort")
    slots_sorted = slots_arr[order]
    rates_sorted = rates_arr[order]
    if len(slots_sorted) > 1:
        keep = np.concatenate(([True], slots_sorted[1:] != slots_sorted[:-1]))
        slots_sorted = slots_sorted[keep]
        rates_sorted = rates_sorted[keep]

    open_ms = _index_to_ms(index)
    pos = np.searchsorted(slots_sorted, open_ms, side="right") - 1
    out = np.full(len(open_ms), np.nan, dtype=np.float64)
    has_match = pos >= 0
    matched_idx = pos[has_match]
    ages = open_ms[has_match] - slots_sorted[matched_idx]
    fresh = (ages >= 0) & (ages <= FUNDING_MAX_AGE_MS)
    valid_targets = np.flatnonzero(has_match)[fresh]
    out[valid_targets] = rates_sorted[matched_idx[fresh]]
    return pd.Series(out, index=index, dtype="float64")


def v2_features(frame: pd.DataFrame, funding_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return `frame` plus causal v1 and v2 features and conditioning columns."""
    result = features(frame)
    close = _clean_numeric(result["close"])
    spot_flow = result["spot_flow"]
    perp_flow = result["perp_flow"]
    volume4 = result["volume4"]
    move4 = result["move4"]
    oi4 = result["oi4"]

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        abs_move4 = move4.abs()
        new_columns = {
            "q_flow_75": _prior_quantile((spot_flow - perp_flow).abs(), 0.75),
            "q_sell_75": _prior_quantile(perp_flow.abs(), 0.75),
            "q_volume_75": _prior_quantile(volume4, 0.75),
            "q_move_75": _prior_quantile(abs_move4, 0.75),
            "q_oi_75": _prior_quantile(oi4.abs(), 0.75),
            "q_med_50": _prior_quantile(abs_move4, 0.50),
            "range_mid": _finite(0.5 * (result["prior_low"] + result["prior_high"])),
            "htf_sma": _finite(
                close.shift(1).rolling(window=HTF_SMA_WINDOW, min_periods=HTF_SMA_WINDOW).mean()
            ),
            "prior_funding_rate": _prior_funding_series(result.index, funding_df),
        }

    for column, series in new_columns.items():
        result[column] = series

    return result


def classify_v2_bar(r: Any, peer: Any, prior_builds: list[str]) -> dict:
    """Compute pure per-bar v2 directional tags and same-bar decision."""
    flow = absorption = cross = buildup = release = MISSING

    if valid(r, "spot_flow", "perp_flow", "q_flow_75"):
        gap = float(r["spot_flow"]) - float(r["perp_flow"])
        flow = side(
            float(r["spot_flow"]) > 0 and gap > float(r["q_flow_75"]),
            float(r["spot_flow"]) < 0 and gap < -float(r["q_flow_75"]),
        )

    if valid(r, *_RANGE_KEYS):
        inside = float(r["prior_low"]) < float(r["close"]) < float(r["prior_high"])
        at_low = float(r["low"]) <= float(r["prior_low"]) * (1.0 + EDGE_V2)
        at_high = float(r["high"]) >= float(r["prior_high"]) * (1.0 - EDGE_V2)

        if valid(peer, *_RANGE_KEYS):
            cross = side(
                inside and float(r["low"]) < float(r["prior_low"]) and float(peer["low"]) >= float(peer["prior_low"]),
                inside and float(r["high"]) > float(r["prior_high"]) and float(peer["high"]) <= float(peer["prior_high"]),
            )

        if valid(r, "perp_flow", "q_sell_75", "volume4", "q_volume_75", "move4", "q_med_50"):
            heavy_vol = float(r["volume4"]) > float(r["q_volume_75"])
            absorption = side(
                inside
                and at_low
                and heavy_vol
                and float(r["perp_flow"]) < -float(r["q_sell_75"])
                and float(r["move4"]) >= -float(r["q_med_50"]),
                inside
                and at_high
                and heavy_vol
                and float(r["perp_flow"]) > float(r["q_sell_75"])
                and float(r["move4"]) <= float(r["q_med_50"]),
            )

    if valid(r, "oi4", "q_oi_75", "move4", "q_move_75", "q_med_50"):
        compression = float(r["oi4"]) > float(r["q_oi_75"]) and abs(float(r["move4"])) <= float(r["q_med_50"])
        buildup = side(
            compression and float(r["move4"]) < 0,
            compression and float(r["move4"]) > 0,
        )
        unwind = float(r["oi4"]) < -float(r["q_oi_75"])
        release = side(
            unwind and float(r["move4"]) > float(r["q_move_75"]),
            unwind and float(r["move4"]) < -float(r["q_move_75"]),
        )

    positioning_raw = _merge((buildup, release))
    flow_group_raw = _merge((flow, absorption))

    sequence = MISSING
    if release != MISSING and len(prior_builds) == 4 and MISSING not in prior_builds:
        sequence = release if release in _DIRECTIONAL and release in prior_builds else "neutral"

    same_bar = decide(flow, absorption, positioning_raw, cross)
    return {
        "flow": flow,
        "absorption": absorption,
        "buildup": buildup,
        "release": release,
        "sequence": sequence,
        "cross": cross,
        "flow_group_raw": flow_group_raw,
        "positioning_raw": positioning_raw,
        "same_bar_direction": same_bar["direction"],
        "same_bar_votes": same_bar["votes"],
        "same_bar_bucket": same_bar["bucket"],
    }


def _validate_confirm_window(confirm_window: int) -> int:
    if isinstance(confirm_window, bool) or not isinstance(confirm_window, numbers.Integral) or int(confirm_window) < 1:
        raise ValueError(f"confirm_window must be a positive integer, got {confirm_window!r}")
    return int(confirm_window)


def _window_merge(history: list[str], *, confirm_window: int = DEFAULT_CONFIRM_WINDOW) -> str:
    """Merge a group's trailing `confirm_window` raw states under the 5-state rule."""
    window = _validate_confirm_window(confirm_window)
    if len(history) < window:
        return MISSING
    return _merge(tuple(history[-window:]))


def _conditioning_tags(row: Any, direction: str) -> dict[str, Any]:
    """Compute strictly causal conditioning tags and preserved state values."""
    close_val = _finite_float(row.get("close"))
    htf_sma_val = _finite_float(row.get("htf_sma"))
    range_mid_val = _finite_float(row.get("range_mid"))
    funding_val = _finite_float(row.get("prior_funding_rate"))

    if math.isfinite(close_val) and math.isfinite(htf_sma_val):
        if close_val > htf_sma_val:
            htf_trend = "up"
        elif close_val < htf_sma_val:
            htf_trend = "down"
        else:
            htf_trend = MISSING
    else:
        htf_trend = MISSING

    if direction == "long":
        in_favorable_half = bool(
            math.isfinite(close_val) and math.isfinite(range_mid_val) and close_val < range_mid_val
        )
        htf_aligned = htf_trend == "up"
        funding_favorable = bool(math.isfinite(funding_val) and funding_val <= 0.0)
    elif direction == "short":
        in_favorable_half = bool(
            math.isfinite(close_val) and math.isfinite(range_mid_val) and close_val > range_mid_val
        )
        htf_aligned = htf_trend == "down"
        funding_favorable = bool(math.isfinite(funding_val) and funding_val >= 0.0)
    else:
        in_favorable_half = False
        htf_aligned = False
        funding_favorable = False

    return {
        "in_favorable_half": in_favorable_half,
        "htf_trend": htf_trend,
        "htf_aligned": htf_aligned,
        "funding_favorable": funding_favorable,
        "prior_funding_rate": funding_val,
        "close": close_val,
        "htf_sma": htf_sma_val,
    }


def events_v2(frame: pd.DataFrame, peer: pd.DataFrame, *, confirm_window: int = DEFAULT_CONFIRM_WINDOW):
    """Yield causal v2 signal rows over aligned monotonic half-hour asset frames."""
    window = _validate_confirm_window(confirm_window)
    if not frame.index.equals(peer.index):
        raise ValueError("unaligned asset clocks")
    if (
        frame.index.has_duplicates
        or bool(frame.index.isna().any())
        or not frame.index.is_monotonic_increasing
    ):
        raise ValueError("invalid clock")

    previous: dict | None = None
    prior_builds: list[str] = []
    flow_hist: list[str] = []
    pos_hist: list[str] = []
    cross_hist: list[str] = []

    stamps = frame.index.tolist()
    rows = frame.to_dict("records")
    peers = peer.to_dict("records")

    for stamp, row, other in zip(stamps, rows, peers, strict=True):
        raw = classify_v2_bar(row, other, prior_builds)

        flow_hist = (flow_hist + [raw["flow_group_raw"]])[-window:]
        pos_hist = (pos_hist + [raw["positioning_raw"]])[-window:]
        cross_hist = (cross_hist + [raw["cross"]])[-window:]

        flow_group = _window_merge(flow_hist, confirm_window=window)
        positioning = _window_merge(pos_hist, confirm_window=window)
        cross_win = _window_merge(cross_hist, confirm_window=window)

        current = decide(flow_group, "neutral", positioning, cross_win)
        event = transition(previous, current)
        reason = "trigger" if event else "repeat" if current["votes"] else current["bucket"]
        cond = _conditioning_tags(row, current["direction"])

        open_ms = int(stamp)
        end_ms = open_ms + STEP
        yield {
            "open_ms": open_ms,
            "end_ms": end_ms,
            "model_available_ms": end_ms + MODEL_DELAY_MS,
            "flow": raw["flow"],
            "absorption": raw["absorption"],
            "buildup": raw["buildup"],
            "release": raw["release"],
            "sequence": raw["sequence"],
            "cross_raw": raw["cross"],
            "flow_group_raw": raw["flow_group_raw"],
            "positioning_raw": raw["positioning_raw"],
            "same_bar_direction": raw["same_bar_direction"],
            "same_bar_votes": raw["same_bar_votes"],
            "same_bar_bucket": raw["same_bar_bucket"],
            "flow_group": current["flow_group"],
            "positioning": current["positioning"],
            "cross": current["cross"],
            "direction": current["direction"],
            "votes": current["votes"],
            "bucket": current["bucket"],
            "two_plus": current["votes"] >= 2,
            "event": event,
            "reason": reason,
            **cond,
        }

        prior_builds = (prior_builds + [raw["buildup"]])[-4:]
        previous = current


def _coerce_date(value: Any, name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raise ValueError(f"{name} must be a datetime.date, got {value!r}")


def _as_int(value: Any, column: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{column} must be an integer, got {value!r}")
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        if math.isfinite(number) and number.is_integer():
            return int(number)
    raise ValueError(f"{column} must be an integer, got {value!r}")


def _as_bool(value: Any, column: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, numbers.Real):
        integer = _as_int(value, column)
        if integer in (0, 1):
            return bool(integer)
    raise ValueError(f"{column} must be boolean, got {value!r}")


def validate_v2(
    table: pd.DataFrame,
    start: date,
    end: date,
    *,
    confirm_window: int = DEFAULT_CONFIRM_WINDOW,
) -> None:
    """Validate a Candidate D v2 decision table (offline, pure, strict causality)."""
    window = _validate_confirm_window(confirm_window)
    start_day = _coerce_date(start, "start")
    end_day = _coerce_date(end, "end")
    if start_day > end_day:
        raise ValueError(f"start {start_day} must be on or before end {end_day}")

    if not isinstance(table, pd.DataFrame):
        raise ValueError(f"table must be a pandas DataFrame, got {type(table).__name__}")
    if table.columns.has_duplicates:
        raise ValueError("table must not contain duplicate columns")
    missing = [col for col in _V2_REQUIRED_COLUMNS if col not in table.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    symbols_raw = table["symbol"].tolist()
    opens = [_as_int(v, "open_ms") for v in table["open_ms"].tolist()]
    ends = [_as_int(v, "end_ms") for v in table["end_ms"].tolist()]
    available = [_as_int(v, "model_available_ms") for v in table["model_available_ms"].tolist()]
    votes = [_as_int(v, "votes") for v in table["votes"].tolist()]
    same_bar_votes = [_as_int(v, "same_bar_votes") for v in table["same_bar_votes"].tolist()]
    events = [_as_bool(v, "event") for v in table["event"].tolist()]
    two_plus = [_as_bool(v, "two_plus") for v in table["two_plus"].tolist()]
    in_favorable_half = [_as_bool(v, "in_favorable_half") for v in table["in_favorable_half"].tolist()]
    htf_aligned = [_as_bool(v, "htf_aligned") for v in table["htf_aligned"].tolist()]
    funding_favorable = [_as_bool(v, "funding_favorable") for v in table["funding_favorable"].tolist()]

    indices_by_symbol = {symbol: [] for symbol in SYMBOLS}
    for index, symbol in enumerate(symbols_raw):
        if not isinstance(symbol, str) or symbol not in SYMBOLS:
            raise ValueError(f"invalid symbol {symbol!r} at row {index}: expected one of {list(SYMBOLS)}")
        indices_by_symbol[symbol].append(index)

    seen: set[tuple[str, int]] = set()
    for symbol, open_ms in zip(symbols_raw, opens, strict=True):
        key = (symbol, open_ms)
        if key in seen:
            raise ValueError(f"duplicate (symbol, open_ms) row for {symbol} at open_ms={open_ms}")
        seen.add(key)

    start_ms = calendar.timegm(start_day.timetuple()) * 1000
    days = (end_day - start_day).days + 1
    end_exclusive_ms = start_ms + days * DAY_MS

    for symbol, open_ms, end_ms, avail_ms in zip(symbols_raw, opens, ends, available, strict=True):
        if open_ms < start_ms:
            raise ValueError(f"row for {symbol} at open_ms={open_ms} is before start {start_day}")
        if open_ms >= end_exclusive_ms:
            raise ValueError(f"future row for {symbol} at open_ms={open_ms} is after end {end_day}")
        if open_ms % STEP != 0:
            raise ValueError(f"open_ms={open_ms} for {symbol} is not aligned to {STEP} ms grid")
        if end_ms != open_ms + STEP:
            raise ValueError(f"end_ms mismatch for {symbol} at open_ms={open_ms}")
        if avail_ms != end_ms + MODEL_DELAY_MS:
            raise ValueError(f"model_available_ms mismatch for {symbol} at open_ms={open_ms}")

    sorted_indices = {
        symbol: sorted(indices, key=lambda idx: opens[idx])
        for symbol, indices in indices_by_symbol.items()
    }
    expected_opens = list(range(start_ms, end_exclusive_ms, STEP))
    for symbol in SYMBOLS:
        symbol_opens = [opens[idx] for idx in sorted_indices[symbol]]
        if symbol_opens != expected_opens:
            raise ValueError(
                f"{symbol} must have exactly {SLOTS_PER_DAY} half-hour slots per UTC day "
                f"from {start_day} through {end_day}: expected {len(expected_opens)}, got {len(symbol_opens)}"
            )

    cols = {name: table[name].tolist() for name in (
        "flow", "absorption", "buildup", "release", "sequence",
        "cross_raw", "flow_group_raw", "positioning_raw",
        "same_bar_direction", "same_bar_bucket",
        "flow_group", "positioning", "cross",
        "direction", "bucket", "reason", "htf_trend",
        "prior_funding_rate", "close", "htf_sma",
    )}

    state_cols = (
        "flow", "absorption", "buildup", "release", "sequence",
        "cross_raw", "flow_group_raw", "positioning_raw",
        "flow_group", "positioning", "cross",
    )

    for symbol in SYMBOLS:
        previous: dict | None = None
        prior_builds: list[str] = []
        flow_hist: list[str] = []
        pos_hist: list[str] = []
        cross_hist: list[str] = []

        for slot, idx in enumerate(sorted_indices[symbol]):
            open_ms = opens[idx]
            for name in state_cols:
                val = cols[name][idx]
                if not isinstance(val, str) or val not in VALID:
                    raise ValueError(f"{name} must be valid state for {symbol} at {open_ms}, got {val!r}")

            if cols["flow_group_raw"][idx] != _merge((cols["flow"][idx], cols["absorption"][idx])):
                raise ValueError(f"flow_group_raw mismatch for {symbol} at open_ms={open_ms}")
            if cols["positioning_raw"][idx] != _merge((cols["buildup"][idx], cols["release"][idx])):
                raise ValueError(f"positioning_raw mismatch for {symbol} at open_ms={open_ms}")

            same_bar = decide(
                cols["flow"][idx],
                cols["absorption"][idx],
                cols["positioning_raw"][idx],
                cols["cross_raw"][idx],
            )
            if cols["same_bar_direction"][idx] != same_bar["direction"]:
                raise ValueError(f"same_bar_direction mismatch for {symbol} at open_ms={open_ms}")
            if same_bar_votes[idx] != same_bar["votes"]:
                raise ValueError(f"same_bar_votes mismatch for {symbol} at open_ms={open_ms}")
            if cols["same_bar_bucket"][idx] != same_bar["bucket"]:
                raise ValueError(f"same_bar_bucket mismatch for {symbol} at open_ms={open_ms}")

            flow_hist = (flow_hist + [cols["flow_group_raw"][idx]])[-window:]
            pos_hist = (pos_hist + [cols["positioning_raw"][idx]])[-window:]
            cross_hist = (cross_hist + [cols["cross_raw"][idx]])[-window:]

            exp_flow_group = _window_merge(flow_hist, confirm_window=window)
            exp_pos = _window_merge(pos_hist, confirm_window=window)
            exp_cross = _window_merge(cross_hist, confirm_window=window)

            if cols["flow_group"][idx] != exp_flow_group:
                raise ValueError(f"flow_group mismatch for {symbol} at open_ms={open_ms}")
            if cols["positioning"][idx] != exp_pos:
                raise ValueError(f"positioning mismatch for {symbol} at open_ms={open_ms}")
            if cols["cross"][idx] != exp_cross:
                raise ValueError(f"cross mismatch for {symbol} at open_ms={open_ms}")

            expected = decide(exp_flow_group, "neutral", exp_pos, exp_cross)
            if cols["direction"][idx] != expected["direction"]:
                raise ValueError(f"direction mismatch for {symbol} at open_ms={open_ms}")
            if votes[idx] != expected["votes"]:
                raise ValueError(f"votes mismatch for {symbol} at open_ms={open_ms}")
            if cols["bucket"][idx] != expected["bucket"]:
                raise ValueError(f"bucket mismatch for {symbol} at open_ms={open_ms}")

            if slot < WARMUP_SLOTS and expected["direction"] in _DIRECTIONAL:
                raise ValueError(
                    f"directional state in first {WARMUP_SLOTS} slots for {symbol} "
                    f"at slot {slot} (open_ms={open_ms}): direction={expected['direction']!r}"
                )

            current = {
                "flow_group": expected["flow_group"],
                "positioning": expected["positioning"],
                "cross": expected["cross"],
                "direction": expected["direction"],
            }
            expected_event = transition(previous, current)
            if events[idx] != expected_event:
                raise ValueError(f"event mismatch for {symbol} at open_ms={open_ms}")
            expected_reason = (
                "trigger"
                if expected_event
                else "repeat"
                if expected["votes"]
                else expected["bucket"]
            )
            if cols["reason"][idx] != expected_reason:
                raise ValueError(f"reason mismatch for {symbol} at open_ms={open_ms}")
            if two_plus[idx] != (expected["votes"] >= 2):
                raise ValueError(f"two_plus mismatch for {symbol} at open_ms={open_ms}")

            release = cols["release"][idx]
            exp_seq = MISSING
            if len(prior_builds) == 4 and MISSING not in prior_builds and release != MISSING:
                exp_seq = release if release in _DIRECTIONAL and release in prior_builds else "neutral"
            if cols["sequence"][idx] != exp_seq:
                raise ValueError(f"sequence mismatch for {symbol} at open_ms={open_ms}")

            close_val = _finite_float(cols["close"][idx])
            sma_val = _finite_float(cols["htf_sma"][idx])
            funding_val = _finite_float(cols["prior_funding_rate"][idx])
            exp_trend = (
                "up"
                if math.isfinite(close_val) and math.isfinite(sma_val) and close_val > sma_val
                else "down"
                if math.isfinite(close_val) and math.isfinite(sma_val) and close_val < sma_val
                else MISSING
            )
            if cols["htf_trend"][idx] != exp_trend:
                raise ValueError(f"htf_trend mismatch for {symbol} at open_ms={open_ms}")

            direction = expected["direction"]
            if direction not in _DIRECTIONAL:
                if in_favorable_half[idx] or htf_aligned[idx] or funding_favorable[idx]:
                    raise ValueError(f"non-directional conditioning flag True for {symbol} at open_ms={open_ms}")
            else:
                exp_htf_aligned = exp_trend == ("up" if direction == "long" else "down")
                exp_fund_fav = math.isfinite(funding_val) and (
                    funding_val <= 0.0 if direction == "long" else funding_val >= 0.0
                )
                if htf_aligned[idx] != exp_htf_aligned:
                    raise ValueError(f"htf_aligned mismatch for {symbol} at open_ms={open_ms}")
                if funding_favorable[idx] != exp_fund_fav:
                    raise ValueError(f"funding_favorable mismatch for {symbol} at open_ms={open_ms}")

            prior_builds = (prior_builds + [cols["buildup"][idx]])[-4:]
            previous = current


def _load_funding_for_symbol(
    root: Path,
    symbol: str,
    start: date,
    end: date,
    cutoff: int,
    sources: dict,
    diagnostics: dict,
) -> pd.DataFrame:
    """Load pinned as-of monthly Binance funding snapshots indexed by 8h slot_ms."""
    rows_all: list[dict] = []
    current = date(start.year, start.month, 1)
    end_month = date(end.year, end.month, 1)
    while current <= end_month:
        month_str = current.strftime("%Y-%m")
        folder = root / "binance" / symbol / "funding" / month_str
        key = f"{symbol}/funding/{month_str}"
        selected = versions(folder, cutoff)
        if not selected:
            diagnostics[key] = "no snapshot at cutoff"
        else:
            path = selected[-1]
            rows = read_snapshot(path)
            if any(
                (r.get("symbol") not in (None, symbol)) or (r.get("venue") not in (None, "binance"))
                for r in rows
            ):
                raise ValueError(f"wrong source {path}")
            stats = funding_coverage(rows, month_str)
            if not stats["complete"]:
                diagnostics[key] = (
                    f"incomplete funding: missing={stats['missing']}, "
                    f"duplicates={stats['duplicates']}, invalid={stats['invalid']}"
                )
            else:
                sources[str(path.relative_to(root))] = provenance(path, rows[0]["payload_hash"])
                for r in rows:
                    event_ms = int(r["event_ms"])
                    rows_all.append({
                        "slot_ms": (event_ms // EIGHT_HOURS_MS) * EIGHT_HOURS_MS,
                        "event_ms": event_ms,
                        "rate": float(r["rate"]),
                    })
        current = date(current.year + (current.month // 12), (current.month % 12) + 1, 1)

    if not rows_all:
        return pd.DataFrame(
            {"event_ms": pd.Series(dtype="int64"), "rate": pd.Series(dtype="float64")},
            index=pd.Index([], dtype="int64", name="slot_ms"),
        )
    df = pd.DataFrame(rows_all).set_index("slot_ms")
    df.index = df.index.astype("int64")
    df.index.name = "slot_ms"
    df["event_ms"] = df["event_ms"].astype("int64")
    df["rate"] = df["rate"].astype("float64")
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df[["event_ms", "rate"]]


def build_v2(
    root: Path,
    start: date,
    end: date,
    cutoff: int,
    *,
    confirm_window: int = DEFAULT_CONFIRM_WINDOW,
    diagnostics: dict | None = None,
    allow_eval: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Build a causal Candidate D v2 decision table from pinned local archive snapshots."""
    root_path = Path(root)
    start_day = _coerce_date(start, "start")
    end_day = _coerce_date(end, "end")
    window = _validate_confirm_window(confirm_window)
    if type(cutoff) is not int or not 0 <= cutoff <= now_ms():
        raise ValueError("invalid or future archive cutoff")
    if start_day > end_day:
        raise ValueError("start must be on or before end")
    if not allow_eval and end_day >= date(2024, 1, 1):
        raise ValueError("only development dates through 2023 permitted without allow_eval")

    if diagnostics is None:
        diagnostics = {}

    sources: dict = {}
    frames: dict[str, pd.DataFrame] = {}
    days = (end_day - start_day).days + 1
    for symbol in SYMBOLS:
        rows = [
            row
            for i in range(days)
            for row in load_day(root_path, symbol, start_day + timedelta(days=i), cutoff, sources, diagnostics)
        ]
        frame = pd.DataFrame(rows).set_index("open_ms").reindex(columns=FIELDS)
        funding_df = _load_funding_for_symbol(root_path, symbol, start_day, end_day, cutoff, sources, diagnostics)
        computed = v2_features(frame, funding_df=funding_df)
        q_cols = [col for col in computed.columns if col.startswith("q_")]
        computed.loc[computed.index[:WARMUP_SLOTS], q_cols] = float("nan")
        frames[symbol] = computed

    tables = []
    for symbol, peer in (SYMBOLS, SYMBOLS[::-1]):
        table = pd.DataFrame(events_v2(frames[symbol], frames[peer], confirm_window=window))
        table["symbol"] = symbol
        tables.append(table)

    result = pd.concat(tables, ignore_index=True).sort_values(["open_ms", "symbol"]).reset_index(drop=True)
    for col in _INT_COLUMNS:
        result[col] = result[col].astype("int64")
    for col in _BOOL_COLUMNS:
        result[col] = result[col].astype("bool")
    for col in _FLOAT_COLUMNS:
        result[col] = result[col].astype("float64")

    validate_v2(result, start_day, end_day, confirm_window=window)
    return result, sources


def v2_source_hashes() -> dict[str, str]:
    """Return SHA-256 hashes of v2 signal code, dependencies, and frozen registry."""
    pkg = Path(__file__).resolve().parent
    files = [
        pkg / name
        for name in (
            "d_v2_signals.py",
            "d_features.py",
            "d_votes.py",
            "d_events.py",
            "d_bars.py",
            "d_funding.py",
            "d_archive.py",
            "d_collect.py",
            "d_coverage.py",
            "d_binance.py",
        )
    ]
    registry = pkg.parents[1] / "docs/candidate_d_v2_registry.md"
    return {path.name: digest(path.read_bytes()) for path in [*files, registry]}


def summary_v2(table: pd.DataFrame) -> str:
    """Return CSV summary counts by symbol and reason."""
    return table.groupby(["symbol", "reason"]).size().rename("count").to_csv()


def v2_metadata(
    table: pd.DataFrame,
    start: date,
    end: date,
    cutoff: int,
    hashes: dict[str, str],
    sources: dict,
    diagnostics: dict,
    output_hash: str,
    *,
    confirm_window: int = DEFAULT_CONFIRM_WINDOW,
) -> dict:
    """Build deterministic manifest metadata for a published v2 event run."""
    return {
        "signal_version": "v2",
        "confirm_window": confirm_window,
        "start": str(start),
        "end": str(end),
        "archive_cutoff_ms": cutoff,
        "files": hashes,
        "cutoff_utc": datetime.fromtimestamp(cutoff / 1000, UTC).isoformat(),
        "missing_snapshots": sum(v == "no snapshot at cutoff" for v in diagnostics.values()),
        "historical_availability": "modeled, not observed",
        "warmup_slots": WARMUP_SLOTS,
        "first_possible_open": str(start + timedelta(days=60)),
        "diagnostics": diagnostics,
        "runtime": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "unavailable_by_group": {
            k: int((table[k] == "unavailable").sum())
            for k in ("flow_group", "positioning", "cross")
        },
        "inputs": sources,
        "output_hash": output_hash,
        "rows": len(table),
        "triggers": int(table["event"].sum()),
        "buckets": {str(k): int(v) for k, v in table["bucket"].value_counts().to_dict().items()},
    }


def publish_v2(
    root: Path,
    start: date,
    end: date,
    cutoff: int,
    *,
    confirm_window: int = DEFAULT_CONFIRM_WINDOW,
) -> Path:
    """Build, validate, and atomically publish a Candidate D v2 event run."""
    root_path = Path(root)
    hashes = v2_source_hashes()
    diagnostics: dict = {}
    table, sources = build_v2(
        root_path,
        start,
        end,
        cutoff,
        confirm_window=confirm_window,
        diagnostics=diagnostics,
    )
    validate_v2(table, start, end, confirm_window=confirm_window)

    folder = root_path / "events_v2"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = folder / f"{start}-{end}-{cutoff}"
    if target.exists():
        raise FileExistsError(target)

    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        output = stage / "events.parquet"
        table.to_parquet(output, index=False)
        meta = v2_metadata(
            table,
            start,
            end,
            cutoff,
            hashes,
            sources,
            diagnostics,
            digest(output.read_bytes()),
            confirm_window=confirm_window,
        )
        (stage / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
        (stage / "summary.csv").write_text(summary_v2(table))
        for path in stage.iterdir():
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
        sync_directory(stage)
        os.rename(stage, target)
        sync_directory(folder)
    return target


def replay_v2(root: Path, folder: Path) -> int:
    """Verify a published v2 event run by rebuilding offline from the recorded cutoff."""
    root_path = Path(root)
    run_path = Path(folder)
    manifest = json.loads((run_path / "manifest.json").read_text())
    hashes = v2_source_hashes()
    if manifest.get("files") != hashes:
        raise ValueError("source set or source hash changed")

    output = run_path / "events.parquet"
    output_hash = digest(output.read_bytes())
    if output_hash != manifest.get("output_hash"):
        raise ValueError("event output changed")

    start = date.fromisoformat(manifest["start"])
    end = date.fromisoformat(manifest["end"])
    confirm_window = _validate_confirm_window(manifest.get("confirm_window", DEFAULT_CONFIRM_WINDOW))

    table = pd.read_parquet(output)
    validate_v2(table, start, end, confirm_window=confirm_window)

    diagnostics: dict = {}
    rebuilt, inputs = build_v2(
        root_path,
        start,
        end,
        manifest["archive_cutoff_ms"],
        confirm_window=confirm_window,
        diagnostics=diagnostics,
    )
    if inputs != manifest.get("inputs") or diagnostics != manifest.get("diagnostics"):
        raise ValueError("archive versions or source exclusions changed")

    pd.testing.assert_frame_equal(table, rebuilt.reset_index(drop=True), check_exact=True)

    expected = v2_metadata(
        rebuilt,
        start,
        end,
        manifest["archive_cutoff_ms"],
        hashes,
        inputs,
        diagnostics,
        output_hash,
        confirm_window=confirm_window,
    )
    if manifest != expected:
        raise ValueError("manifest or runtime mismatch")

    if (run_path / "summary.csv").read_bytes() != summary_v2(rebuilt).encode():
        raise ValueError("summary mismatch")

    return len(table)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building and replaying Candidate D v2 event tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build and publish v2 events")
    build_parser.add_argument("start", type=date.fromisoformat)
    build_parser.add_argument("end", type=date.fromisoformat)
    build_parser.add_argument("--cutoff", type=int, default=now_ms())
    build_parser.add_argument("--confirm-window", type=int, default=DEFAULT_CONFIRM_WINDOW)
    build_parser.add_argument("--root", type=Path, default=ROOT)

    replay_parser = subparsers.add_parser("replay", help="Verify a published v2 event run")
    replay_parser.add_argument("run", type=Path)
    replay_parser.add_argument("--root", type=Path, default=ROOT)

    args = parser.parse_args(argv)
    if args.command == "build":
        print(publish_v2(args.root, args.start, args.end, args.cutoff, confirm_window=args.confirm_window))
        return 0
    if args.command == "replay":
        print(f"Verified {replay_v2(args.root, args.run)} decision rows")
        return 0
    return 1  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
