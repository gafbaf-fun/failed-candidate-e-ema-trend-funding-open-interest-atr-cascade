"""Candidate D causal 5-minute execution simulator, event study, and parallel-ledger portfolio engine."""
from __future__ import annotations

import heapq
import math
import numbers
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .d_archive import SYMBOLS, now_ms, read_snapshot, versions
from .d_collect import verify_half_hours
from .d_coverage import coverage
from .d_events import provenance
from .d_funding import funding_coverage

STEP_MS = 300_000
HALF_HOUR_MS = 1_800_000
EIGHT_HOURS_MS = 8 * 3_600_000
DAY_MS = 86_400_000
FUNDING_MAX_MARK_AGE_MS = 600_000
STALE_MARK_AGE_MS = 3_600_000

Market = Literal["spot", "perp"]
Direction = Literal["long", "short"]
Arm = Literal["long_spot", "spot_long_perp_short", "perp_both"]

_BAR_COLUMNS = ["end_ms", "open", "high", "low", "close", "volume", "taker_buy"]
_FUNDING_COLUMNS = ["event_ms", "rate"]
_EVENT_STUDY_META_COLS = [
    "open_ms", "end_ms", "model_available_ms", "symbol", "direction",
    "votes", "bucket", "two_plus", "flow", "absorption", "buildup",
    "release", "sequence", "cross", "flow_group", "positioning",
]
_EVENT_STUDY_COLS = [
    *_EVENT_STUDY_META_COLS,
    "horizon_ms", "market", "status", "entry_ms", "exit_ms",
    "entry_open", "exit_open", "gross_ret", "fee_cost", "slippage_cost",
    "funding_ret", "net_ret", "mae", "mfe", "n_funding",
    "missing_funding_slots", "missing_marks",
]
_DELAYED_CONFIRM_COLS = [
    "open_ms", "symbol", "direction", "imm_net_ret",
    "wait_net_ret", "wait_policy_net_ret", "wait_conditional_net_ret",
    "diff_wait_minus_imm", "diff_policy_wait_minus_imm", "diff_cond_wait_minus_imm",
    "confirmed", "wait_bars", "imm_status", "wait_status",
]
_BARRIER_COLS = [
    "open_ms", "end_ms", "model_available_ms", "symbol", "direction",
    "market", "status", "outcome", "entry_ms", "exit_ms", "entry_open",
    "exit_price", "gross_ret", "fee_cost", "slippage_cost", "funding_ret",
    "net_ret", "n_funding", "missing_funding_slots", "missing_marks",
    "missing_bar_gaps",
]
_TRADE_COLS = [
    "symbol", "side", "market", "entry_ms", "exit_ms", "entry_open",
    "entry_px", "exit_open", "exit_px", "qty", "notional", "gross_pnl",
    "fee_usd", "slippage_usd", "funding_usd", "net_pnl", "status",
    "missing_funding_slots", "missing_funding_marks", "has_missing_funding",
]
_SKIPPED_COLS = ["symbol", "reason", "model_available_ms", "entry_ms", "direction"]
_EQUITY_COLS = [
    "equity", "cash", "gross_exposure", "n_positions",
    "cum_fees", "cum_slippage", "cum_funding",
    "max_mark_age_ms", "stale_mark",
]


def _is_int(value: object) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_))


def _is_finite_real(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        return False
    return math.isfinite(float(value))


@dataclass(frozen=True)
class SimConfig:
    """Configuration for the causal execution simulator."""

    initial_capital: float = 100_000.0
    arm: Arm = "spot_long_perp_short"
    hold_ms: int = 24 * 3_600_000
    extra_delay_ms: int = 0
    fee_bps: float = 5.0
    slippage_bps: float = 5.0
    spot_fee_bps: float | None = None
    perp_fee_bps: float | None = None
    per_asset_cap: float = 0.5
    max_gross_leverage: float = 1.0
    cash_yield_annual: float = 0.0
    charge_terminal_liquidation: bool = True

    def __post_init__(self) -> None:
        if not _is_finite_real(self.initial_capital) or self.initial_capital <= 0:
            raise ValueError("initial_capital must be finite and positive")
        if self.arm not in ("long_spot", "spot_long_perp_short", "perp_both"):
            raise ValueError(f"invalid arm: {self.arm!r}")
        if not _is_int(self.hold_ms) or self.hold_ms <= 0 or self.hold_ms % STEP_MS != 0:
            raise ValueError("hold_ms must be a positive multiple of 300_000")
        if not _is_int(self.extra_delay_ms) or self.extra_delay_ms < 0 or self.extra_delay_ms % STEP_MS != 0:
            raise ValueError("extra_delay_ms must be a non-negative multiple of 300_000")
        if not _is_finite_real(self.fee_bps) or self.fee_bps < 0:
            raise ValueError("fee_bps must be finite and >= 0")
        if not _is_finite_real(self.slippage_bps) or self.slippage_bps < 0:
            raise ValueError("slippage_bps must be finite and >= 0")
        if self.spot_fee_bps is not None and (not _is_finite_real(self.spot_fee_bps) or self.spot_fee_bps < 0):
            raise ValueError("spot_fee_bps must be finite and >= 0")
        if self.perp_fee_bps is not None and (not _is_finite_real(self.perp_fee_bps) or self.perp_fee_bps < 0):
            raise ValueError("perp_fee_bps must be finite and >= 0")
        if not _is_finite_real(self.per_asset_cap) or not 0 < self.per_asset_cap <= 1.0:
            raise ValueError("per_asset_cap must be finite and in (0, 1]")
        if not _is_finite_real(self.max_gross_leverage) or not 0 < self.max_gross_leverage <= 1.0:
            raise ValueError("max_gross_leverage must be finite and in (0, 1]")
        if not _is_finite_real(self.cash_yield_annual) or self.cash_yield_annual < 0:
            raise ValueError("cash_yield_annual must be finite and >= 0")
        if not isinstance(self.charge_terminal_liquidation, bool):
            raise ValueError("charge_terminal_liquidation must be a bool")


def _empty_bars_df() -> pd.DataFrame:
    return pd.DataFrame(
        {col: pd.Series(dtype="int64" if col == "end_ms" else "float64") for col in _BAR_COLUMNS},
        index=pd.Index([], dtype="int64", name="event_ms"),
    )


def _empty_funding_df() -> pd.DataFrame:
    return pd.DataFrame(
        {"event_ms": pd.Series(dtype="int64"), "rate": pd.Series(dtype="float64")},
        index=pd.Index([], dtype="int64", name="slot_ms"),
    )


def _empty_equity_df() -> pd.DataFrame:
    dtypes = {
        "n_positions": "int64",
        "max_mark_age_ms": "int64",
        "stale_mark": "bool",
    }
    return pd.DataFrame(
        {
            col: pd.Series(dtype=dtypes.get(col, "float64"))
            for col in _EQUITY_COLS
        },
        index=pd.Index([], dtype="int64", name="timestamp_ms"),
    )


def _load_symbol_kind_day(
    root: Path,
    symbol: str,
    kind: Market,
    day: date,
    cutoff_ms: int,
    sources: dict,
    diagnostics: dict,
) -> dict[int, dict] | None:
    """Load and verify one UTC day of 5m candles using d_events.load_day rules."""
    start_ms = int(datetime.combine(day, datetime.min.time(), UTC).timestamp()) * 1000
    folder = root / "binance" / symbol / kind / str(day)
    key = f"{symbol}/{kind}/{day}"
    selected = versions(folder, cutoff_ms)
    if not selected:
        diagnostics[key] = "no snapshot at cutoff"
        return None
    path = selected[-1]
    rows = read_snapshot(path)
    if any(
        r["symbol"] != symbol
        or r["venue"] != "binance"
        or not start_ms <= r["event_ms"] < start_ms + DAY_MS
        for r in rows
    ):
        raise ValueError(f"wrong source {path}")
    stats = coverage(rows, str(day))
    refs = versions(folder / "reference", cutoff_ms)
    if not refs or not stats["complete"]:
        diagnostics[key] = "missing reference or incomplete candles"
        return None
    ref = refs[-1]
    ref_hash = read_snapshot(ref)[0]["payload_hash"]
    try:
        verify_half_hours(rows, (ref / "raw").read_bytes(), str(day))
    except (ValueError, KeyError, IndexError) as exc:
        diagnostics[key] = {"reason": str(exc), "reference": ref_hash, "main": rows[0]["payload_hash"]}
        return None
    sources[str(ref.relative_to(root))] = provenance(ref, ref_hash)
    sources[str(path.relative_to(root))] = provenance(path, rows[0]["payload_hash"])
    return {int(r["event_ms"]): r for r in rows}


def _build_bars_5m_for_symbol(
    root: Path,
    symbol: str,
    start: date,
    end: date,
    cutoff_ms: int,
    sources: dict,
    diagnostics: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load verified 5-minute spot and perp bar DataFrames without imputation."""
    out: dict[Market, pd.DataFrame] = {}
    for kind in ("spot", "perp"):
        records: list[dict] = []
        current = start
        while current <= end:
            day_map = _load_symbol_kind_day(root, symbol, kind, current, cutoff_ms, sources, diagnostics)
            if day_map is not None:
                for stamp in sorted(day_map):
                    bar = day_map[stamp]
                    records.append({
                        "event_ms": int(bar["event_ms"]),
                        "end_ms": int(bar["end_ms"]),
                        "open": float(bar["open"]),
                        "high": float(bar["high"]),
                        "low": float(bar["low"]),
                        "close": float(bar["close"]),
                        "volume": float(bar["volume"]),
                        "taker_buy": float(bar["taker_buy"]),
                    })
            current += timedelta(days=1)
        if not records:
            out[kind] = _empty_bars_df()
        else:
            df = pd.DataFrame(records).set_index("event_ms")
            df.index = df.index.astype("int64")
            df.index.name = "event_ms"
            df["end_ms"] = df["end_ms"].astype("int64")
            df = df[~df.index.duplicated(keep="first")].sort_index()
            out[kind] = df[_BAR_COLUMNS]
    return out["spot"], out["perp"]


def _load_funding_for_symbol(
    root: Path,
    symbol: str,
    start: date,
    end: date,
    cutoff_ms: int,
    sources: dict,
    diagnostics: dict,
) -> pd.DataFrame:
    """Load pinned as-of monthly funding snapshots indexed by 8h slot_ms."""
    rows_all: list[dict] = []
    current = date(start.year, start.month, 1)
    end_month = date(end.year, end.month, 1)
    while current <= end_month:
        month_str = current.strftime("%Y-%m")
        folder = root / "binance" / symbol / "funding" / month_str
        key = f"{symbol}/funding/{month_str}"
        selected = versions(folder, cutoff_ms)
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
        return _empty_funding_df()
    df = pd.DataFrame(rows_all).set_index("slot_ms")
    df.index = df.index.astype("int64")
    df.index.name = "slot_ms"
    df["event_ms"] = df["event_ms"].astype("int64")
    df["rate"] = df["rate"].astype("float64")
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df[_FUNDING_COLUMNS]


def load_market_data(
    root: Path,
    start: date,
    end: date,
    cutoff_ms: int,
    *,
    allow_eval: bool = False,
) -> tuple[dict[tuple[str, str], pd.DataFrame], dict[str, pd.DataFrame], dict]:
    """Load pinned as-of daily 5m bars and monthly funding data for [start, end]."""
    root_path = Path(root)
    if start > end:
        raise ValueError("start must be on or before end")
    if not allow_eval and end >= date(2024, 1, 1):
        raise ValueError("only development dates through 2023 permitted without allow_eval")
    if type(cutoff_ms) is not int or not 0 <= cutoff_ms <= now_ms():
        raise ValueError("cutoff_ms must be int in [0, now_ms()]")

    sources: dict = {}
    diagnostics: dict = {}
    bars_5m: dict[tuple[str, str], pd.DataFrame] = {}
    funding: dict[str, pd.DataFrame] = {}

    for symbol in SYMBOLS:
        spot_df, perp_df = _build_bars_5m_for_symbol(root_path, symbol, start, end, cutoff_ms, sources, diagnostics)
        bars_5m[(symbol, "spot")] = spot_df
        bars_5m[(symbol, "perp")] = perp_df
        funding[symbol] = _load_funding_for_symbol(root_path, symbol, start, end, cutoff_ms, sources, diagnostics)

    return bars_5m, funding, {"sources": sources, "diagnostics": diagnostics}


def _resolve_market(arm: Arm, direction: Direction) -> tuple[Market, str | None]:
    if arm == "long_spot":
        return ("spot", None) if direction == "long" else ("spot", "skipped_arm")
    if arm == "spot_long_perp_short":
        return ("spot", None) if direction == "long" else ("perp", None)
    return ("perp", None)


def _fee_rate(config: SimConfig, market: Market) -> float:
    if market == "spot" and config.spot_fee_bps is not None:
        return float(config.spot_fee_bps) / 10_000.0
    if market == "perp" and config.perp_fee_bps is not None:
        return float(config.perp_fee_bps) / 10_000.0
    return float(config.fee_bps) / 10_000.0


def _valid_price(val: object) -> bool:
    return _is_finite_real(val) and float(val) > 0.0


def _bar_scalar(bars: pd.DataFrame, ts: int, col: str) -> object:
    val = bars.loc[ts, col]
    if isinstance(val, pd.Series):
        return val.iloc[0]
    return val


def _latest_completed_bar(bars: pd.DataFrame, m_ms: int) -> tuple[float, int] | None:
    """Return (close, end_ms) of latest completed 5m bar with end_ms <= m_ms, or None."""
    if bars.empty:
        return None
    if not bars.index.is_monotonic_increasing:
        bars = bars.sort_index()
    if "end_ms" in bars.columns:
        end_vals = bars["end_ms"].to_numpy(dtype=np.int64)
        close_vals = bars["close"].to_numpy(dtype=np.float64)
        if bars["end_ms"].is_monotonic_increasing:
            idx = int(np.searchsorted(end_vals, m_ms, side="right")) - 1
            while idx >= 0:
                c = float(close_vals[idx])
                if math.isfinite(c) and c > 0.0:
                    return c, int(end_vals[idx])
                idx -= 1
            return None
        mask = (end_vals <= m_ms) & np.isfinite(close_vals) & (close_vals > 0.0)
        if not np.any(mask):
            return None
        valid_pos = np.flatnonzero(mask)
        best = int(valid_pos[int(np.argmax(end_vals[valid_pos]))])
        return float(close_vals[best]), int(end_vals[best])
    idx_vals = bars.index.to_numpy(dtype=np.int64)
    close_vals = bars["close"].to_numpy(dtype=np.float64)
    idx = int(np.searchsorted(idx_vals, m_ms - STEP_MS, side="right")) - 1
    while idx >= 0:
        c = float(close_vals[idx])
        if math.isfinite(c) and c > 0.0:
            return c, int(idx_vals[idx]) + STEP_MS
        idx -= 1
    return None


def _latest_completed_close(bars: pd.DataFrame, m_ms: int) -> float | None:
    """Return close of latest completed 5m bar with end_ms <= m_ms, or None."""
    res = _latest_completed_bar(bars, m_ms)
    return res[0] if res is not None else None


def funding_cashflows(
    symbol: str,
    direction: int,
    qty: float,
    entry_ms: int,
    exit_ms: int,
    bars_perp: pd.DataFrame,
    funding_df: pd.DataFrame,
    *,
    max_mark_age_ms: int = FUNDING_MAX_MARK_AGE_MS,
) -> tuple[float, int, int, int]:
    """Calculate realized signed Binance 8h funding cashflows for a perp position."""
    del symbol
    if not _is_int(direction) or int(direction) not in (+1, -1):
        raise ValueError("direction must be +1 (long) or -1 (short)")
    direction_i = int(direction)
    if not _is_finite_real(qty) or float(qty) <= 0.0:
        raise ValueError("qty must be finite and positive")
    if not _is_int(max_mark_age_ms) or int(max_mark_age_ms) < 0:
        raise ValueError("max_mark_age_ms must be a non-negative integer")
    qty_f = float(qty)
    max_age_i = int(max_mark_age_ms)

    if exit_ms <= entry_ms:
        return 0.0, 0, 0, 0

    first_slot = ((int(entry_ms) // EIGHT_HOURS_MS) + 1) * EIGHT_HOURS_MS
    if first_slot > int(exit_ms):
        return 0.0, 0, 0, 0

    has_funding = funding_df is not None and not funding_df.empty
    has_bars = bars_perp is not None and not bars_perp.empty
    if has_bars and not bars_perp.index.is_monotonic_increasing:
        bars_perp = bars_perp.sort_index()

    total_funding = 0.0
    n_settlements = 0
    missing_marks = 0
    missing_funding_slots = 0

    slot_ms = first_slot
    while slot_ms <= int(exit_ms):
        if not has_funding or slot_ms not in funding_df.index:
            missing_funding_slots += 1
            slot_ms += EIGHT_HOURS_MS
            continue

        rate_raw = funding_df.loc[slot_ms, "rate"]
        if isinstance(rate_raw, pd.Series):
            rate_raw = rate_raw.iloc[0]
        if not _is_finite_real(rate_raw):
            missing_funding_slots += 1
            slot_ms += EIGHT_HOURS_MS
            continue
        rate_f = float(rate_raw)

        mark_price: float | None = None
        prev_bar_ms = slot_ms - STEP_MS
        if has_bars and prev_bar_ms in bars_perp.index:
            cand = _bar_scalar(bars_perp, prev_bar_ms, "close")
            if _valid_price(cand):
                mark_price = float(cand)
        if mark_price is None and has_bars and slot_ms in bars_perp.index:
            cand = _bar_scalar(bars_perp, slot_ms, "open")
            if _valid_price(cand):
                mark_price = float(cand)
        if mark_price is None and has_bars:
            latest = _latest_completed_bar(bars_perp, slot_ms)
            if latest is not None and (slot_ms - latest[1]) <= max_age_i:
                mark_price = latest[0]

        if mark_price is None:
            missing_marks += 1
            slot_ms += EIGHT_HOURS_MS
            continue

        cashflow = -direction_i * (qty_f * mark_price) * rate_f
        total_funding += cashflow
        n_settlements += 1
        slot_ms += EIGHT_HOURS_MS

    return float(total_funding), int(n_settlements), int(missing_marks), int(missing_funding_slots)


def _compute_mae_mfe(
    bars: pd.DataFrame,
    entry_ms: int,
    exit_ms: int,
    entry_open: float,
    direction: int,
) -> tuple[float, float]:
    """Compute MAE (<= 0) and MFE (>= 0) relative to entry_open across [entry_ms, exit_ms)."""
    if bars.empty:
        return 0.0, 0.0
    trade_bars = bars[(bars.index >= entry_ms) & (bars.index < exit_ms)]
    if trade_bars.empty:
        return 0.0, 0.0
    lows = trade_bars["low"].dropna()
    highs = trade_bars["high"].dropna()
    if direction == 1:
        mae = float(lows.min() / entry_open - 1.0) if not lows.empty else 0.0
        mfe = float(highs.max() / entry_open - 1.0) if not highs.empty else 0.0
    else:
        mae = float(1.0 - highs.max() / entry_open) if not highs.empty else 0.0
        mfe = float(1.0 - lows.min() / entry_open) if not lows.empty else 0.0
    return min(0.0, mae), max(0.0, mfe)


def _find_exit_bar(bars: pd.DataFrame, target_exit_ms: int, max_wait_ms: int = DAY_MS) -> tuple[int | None, float | None, str]:
    """Resolve exact exit bar or first observable bar in (target_exit_ms, target_exit_ms + max_wait_ms]."""
    if bars.empty:
        return None, None, "unclosed_missing_exit"
    if not bars.index.is_monotonic_increasing:
        bars = bars.sort_index()
    if target_exit_ms in bars.index:
        exit_open = _bar_scalar(bars, target_exit_ms, "open")
        if _valid_price(exit_open):
            return int(target_exit_ms), float(exit_open), "ok"
    forward = bars[(bars.index > target_exit_ms) & (bars.index <= target_exit_ms + max_wait_ms)]
    for idx, bar in forward.iterrows():
        if _valid_price(bar["open"]):
            return int(idx), float(bar["open"]), "delayed_exit_missing_data"
    return None, None, "unclosed_missing_exit"


def _row_meta(row: pd.Series) -> dict:
    return {k: row[k] if k in row.index else np.nan for k in _EVENT_STUDY_META_COLS}


def _unit_trade_metrics(
    symbol: str,
    market: Market,
    sign: int,
    entry_ms: int,
    exit_ms: int,
    entry_open: float,
    exit_price: float,
    config: SimConfig,
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
) -> dict:
    slip = float(config.slippage_bps) / 10_000.0
    fee_rate = _fee_rate(config, market)
    entry_px = entry_open * (1.0 + sign * slip)
    exit_px = exit_price * (1.0 - sign * slip)
    qty = 1.0 / entry_px

    gross_ret = sign * (exit_price / entry_open - 1.0)
    slipped_ret = sign * (exit_px / entry_px - 1.0)
    slippage_cost = gross_ret - slipped_ret
    fee_cost = qty * (entry_px + exit_px) * fee_rate

    funding_ret = 0.0
    n_funding = 0
    missing_marks = 0
    missing_funding_slots = 0
    if market == "perp":
        bars_perp = bars_5m.get((symbol, "perp"), _empty_bars_df())
        funding_df = funding.get(symbol, _empty_funding_df())
        funding_usd, n_funding, missing_marks, missing_funding_slots = funding_cashflows(
            symbol, sign, qty, entry_ms, exit_ms, bars_perp, funding_df,
        )
        funding_ret = funding_usd

    if market == "perp" and (missing_funding_slots > 0 or missing_marks > 0):
        funding_ret_out = np.nan
        net_ret_out = np.nan
    else:
        funding_ret_out = float(funding_ret)
        net_ret_out = float(slipped_ret - fee_cost + funding_ret)

    return {
        "gross_ret": float(gross_ret),
        "fee_cost": float(fee_cost),
        "slippage_cost": float(slippage_cost),
        "funding_ret": funding_ret_out,
        "net_ret": net_ret_out,
        "n_funding": int(n_funding),
        "missing_funding_slots": int(missing_funding_slots),
        "missing_marks": int(missing_marks),
    }


def evaluate_events(
    events_df: pd.DataFrame,
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
    config: SimConfig,
    *,
    horizons_ms: tuple[int, ...] = (6 * 3_600_000, 24 * 3_600_000, 72 * 3_600_000),
    only_triggers: bool = True,
) -> pd.DataFrame:
    """Pure offline causal event study on $1.00 unit notional."""
    if not horizons_ms or any(not _is_int(h) or h <= 0 for h in horizons_ms):
        raise ValueError("horizons_ms must be a non-empty tuple of positive integers")

    df = events_df[events_df["direction"].isin(["long", "short"])].copy()
    if only_triggers and "event" in df.columns:
        df = df[df["event"].astype(bool)].copy()

    results: list[dict] = []
    for _, row in df.iterrows():
        symbol = str(row["symbol"])
        direction: Direction = row["direction"]
        sign = 1 if direction == "long" else -1
        meta = _row_meta(row)

        entry_ms = int(row["model_available_ms"]) + config.extra_delay_ms
        if entry_ms < int(row["end_ms"]) + STEP_MS:
            raise ValueError(f"causal violation: entry_ms={entry_ms} < end_ms+300_000 for {symbol}")

        market, skip_reason = _resolve_market(config.arm, direction)
        if skip_reason:
            for horizon_ms in horizons_ms:
                results.append({
                    **meta,
                    "horizon_ms": int(horizon_ms), "market": market, "status": skip_reason,
                    "entry_ms": np.nan, "exit_ms": np.nan, "entry_open": np.nan, "exit_open": np.nan,
                    "gross_ret": np.nan, "fee_cost": np.nan, "slippage_cost": np.nan,
                    "funding_ret": np.nan, "net_ret": np.nan, "mae": np.nan, "mfe": np.nan, "n_funding": 0,
                    "missing_funding_slots": 0, "missing_marks": 0,
                })
            continue

        bars = bars_5m.get((symbol, market), _empty_bars_df())
        entry_open_raw = _bar_scalar(bars, entry_ms, "open") if (not bars.empty and entry_ms in bars.index) else np.nan
        if not _valid_price(entry_open_raw):
            for horizon_ms in horizons_ms:
                results.append({
                    **meta,
                    "horizon_ms": int(horizon_ms), "market": market, "status": "missed_missing_entry",
                    "entry_ms": entry_ms, "exit_ms": np.nan, "entry_open": np.nan, "exit_open": np.nan,
                    "gross_ret": np.nan, "fee_cost": np.nan, "slippage_cost": np.nan,
                    "funding_ret": np.nan, "net_ret": np.nan, "mae": np.nan, "mfe": np.nan, "n_funding": 0,
                    "missing_funding_slots": 0, "missing_marks": 0,
                })
            continue

        entry_open = float(entry_open_raw)
        for horizon_ms in horizons_ms:
            target_exit_ms = entry_ms + int(horizon_ms)
            exit_ms, exit_open, status = _find_exit_bar(bars, target_exit_ms, max_wait_ms=DAY_MS)
            if exit_ms is None or exit_open is None:
                results.append({
                    **meta,
                    "horizon_ms": int(horizon_ms), "market": market, "status": status,
                    "entry_ms": entry_ms, "exit_ms": np.nan, "entry_open": entry_open, "exit_open": np.nan,
                    "gross_ret": np.nan, "fee_cost": np.nan, "slippage_cost": np.nan,
                    "funding_ret": np.nan, "net_ret": np.nan, "mae": np.nan, "mfe": np.nan, "n_funding": 0,
                    "missing_funding_slots": 0, "missing_marks": 0,
                })
                continue

            metrics = _unit_trade_metrics(symbol, market, sign, entry_ms, exit_ms, entry_open, exit_open, config, bars_5m, funding)
            if market == "perp":
                if metrics["missing_funding_slots"] > 0:
                    status = "missing_funding"
                    metrics["funding_ret"] = np.nan
                    metrics["net_ret"] = np.nan
                elif metrics["missing_marks"] > 0:
                    status = "stale_funding_mark"
                    metrics["funding_ret"] = np.nan
                    metrics["net_ret"] = np.nan
            mae, mfe = _compute_mae_mfe(bars, entry_ms, exit_ms, entry_open, sign)
            results.append({
                **meta,
                "horizon_ms": int(horizon_ms), "market": market, "status": status,
                "entry_ms": entry_ms, "exit_ms": exit_ms, "entry_open": entry_open, "exit_open": exit_open,
                **metrics, "mae": mae, "mfe": mfe,
            })

    if not results:
        return pd.DataFrame(columns=_EVENT_STUDY_COLS)
    return pd.DataFrame(results, columns=_EVENT_STUDY_COLS)


def evaluate_delayed_confirmation(
    events_df: pd.DataFrame,
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
    config: SimConfig,
    *,
    max_wait_bars: int = 4,
) -> pd.DataFrame:
    """Compare immediate entry on single triggers vs waiting for same-side two_plus confirmation."""
    if not _is_int(max_wait_bars) or max_wait_bars < 1:
        raise ValueError("max_wait_bars must be a positive integer")

    singles = events_df[
        events_df["event"].astype(bool)
        & (events_df["bucket"] == "single")
        & events_df["direction"].isin(["long", "short"])
    ].copy()

    if singles.empty:
        return pd.DataFrame(columns=_DELAYED_CONFIRM_COLS)

    base_config = replace(config, extra_delay_ms=0)
    results: list[dict] = []

    for _, row in singles.iterrows():
        symbol = str(row["symbol"])
        direction: Direction = row["direction"]
        open_ms = int(row["open_ms"])

        imm_df = evaluate_events(
            pd.DataFrame([row]), bars_5m, funding, base_config,
            horizons_ms=(config.hold_ms,), only_triggers=False,
        )
        imm_net_ret = float(imm_df.iloc[0]["net_ret"]) if not imm_df.empty else np.nan
        imm_status = str(imm_df.iloc[0]["status"]) if not imm_df.empty else "error"

        max_open_ms = open_ms + max_wait_bars * HALF_HOUR_MS
        subsequent = events_df[
            (events_df["symbol"] == symbol)
            & (events_df["open_ms"] > open_ms)
            & (events_df["open_ms"] <= max_open_ms)
        ].sort_values("open_ms")

        confirmed = False
        wait_bars: int | None = None
        wait_policy_net_ret = 0.0
        wait_conditional_net_ret = np.nan
        wait_status = "unconfirmed"

        for _, cand in subsequent.iterrows():
            cand_dir = cand["direction"]
            cand_event = bool(cand["event"]) if "event" in cand.index else False
            cand_votes = int(cand["votes"]) if "votes" in cand.index and pd.notna(cand["votes"]) else 0
            if cand_event and cand_votes >= 2 and cand_dir == direction:
                confirmed = True
                wait_bars = max(1, round((int(cand["open_ms"]) - open_ms) / HALF_HOUR_MS))
                wait_df = evaluate_events(
                    pd.DataFrame([cand]), bars_5m, funding, base_config,
                    horizons_ms=(config.hold_ms,), only_triggers=False,
                )
                wait_policy_net_ret = float(wait_df.iloc[0]["net_ret"]) if not wait_df.empty else np.nan
                wait_conditional_net_ret = wait_policy_net_ret
                wait_status = str(wait_df.iloc[0]["status"]) if not wait_df.empty else "error"
                break
            if cand_dir in ("long", "short") and cand_dir != direction:
                break

        diff_policy = (
            float(wait_policy_net_ret - imm_net_ret)
            if np.isfinite(imm_net_ret) and np.isfinite(wait_policy_net_ret)
            else np.nan
        )
        diff_cond = (
            float(wait_conditional_net_ret - imm_net_ret)
            if np.isfinite(imm_net_ret) and np.isfinite(wait_conditional_net_ret)
            else np.nan
        )
        results.append({
            "open_ms": open_ms,
            "symbol": symbol,
            "direction": direction,
            "imm_net_ret": imm_net_ret,
            "wait_net_ret": wait_policy_net_ret,
            "wait_policy_net_ret": wait_policy_net_ret,
            "wait_conditional_net_ret": wait_conditional_net_ret,
            "diff_wait_minus_imm": diff_policy,
            "diff_policy_wait_minus_imm": diff_policy,
            "diff_cond_wait_minus_imm": diff_cond,
            "confirmed": confirmed,
            "wait_bars": wait_bars,
            "imm_status": imm_status,
            "wait_status": wait_status,
        })

    return pd.DataFrame(results, columns=_DELAYED_CONFIRM_COLS)


def _count_missing_bar_gaps(bars: pd.DataFrame, start_ms: int, end_ms: int) -> int:
    if end_ms <= start_ms:
        return 0
    s_ms, e_ms = int(start_ms), int(end_ms)
    n_expected = (e_ms - s_ms + STEP_MS - 1) // STEP_MS
    if bars.empty:
        return n_expected
    idx = bars.index.to_numpy(dtype=np.int64)
    if not bars.index.is_monotonic_increasing:
        idx = np.sort(idx)
    lo = int(np.searchsorted(idx, s_ms, side="left"))
    hi = int(np.searchsorted(idx, e_ms, side="left"))
    sub = idx[lo:hi]
    if sub.size == 0:
        return n_expected
    on_grid = sub[((sub - s_ms) % STEP_MS) == 0]
    n_present = int(np.unique(on_grid).size)
    return max(0, n_expected - n_present)


def evaluate_symmetric_barrier(
    events_df: pd.DataFrame,
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
    config: SimConfig,
    *,
    barrier_pct: float = 0.015,
    max_hold_ms: int | None = None,
) -> pd.DataFrame:
    """Symmetric 1R barrier walk with adverse stop-first ambiguity resolution."""
    if not _is_finite_real(barrier_pct) or barrier_pct <= 0.0:
        raise ValueError("barrier_pct must be finite and positive")
    if max_hold_ms is not None and (not _is_int(max_hold_ms) or max_hold_ms <= 0 or max_hold_ms % STEP_MS != 0):
        raise ValueError("max_hold_ms must be a positive multiple of 300_000")

    max_hold = int(max_hold_ms) if max_hold_ms is not None else config.hold_ms
    triggers = events_df[
        events_df["event"].astype(bool) & events_df["direction"].isin(["long", "short"])
    ].copy()

    if triggers.empty:
        return pd.DataFrame(columns=_BARRIER_COLS)

    results: list[dict] = []
    for _, row in triggers.iterrows():
        symbol = str(row["symbol"])
        direction: Direction = row["direction"]
        sign = 1 if direction == "long" else -1
        base = {
            "open_ms": int(row["open_ms"]),
            "end_ms": int(row["end_ms"]),
            "model_available_ms": int(row["model_available_ms"]),
            "symbol": symbol,
            "direction": direction,
        }

        entry_ms = int(row["model_available_ms"]) + config.extra_delay_ms
        if entry_ms < int(row["end_ms"]) + STEP_MS:
            raise ValueError(f"causal violation: entry_ms={entry_ms} < end_ms+300_000 for {symbol}")

        market, skip_reason = _resolve_market(config.arm, direction)
        if skip_reason:
            results.append({
                **base, "market": market, "status": skip_reason, "outcome": "skipped_arm",
                "entry_ms": np.nan, "exit_ms": np.nan, "entry_open": np.nan, "exit_price": np.nan,
                "gross_ret": np.nan, "fee_cost": np.nan, "slippage_cost": np.nan,
                "funding_ret": np.nan, "net_ret": np.nan, "n_funding": 0,
                "missing_funding_slots": 0, "missing_marks": 0, "missing_bar_gaps": 0,
            })
            continue

        bars = bars_5m.get((symbol, market), _empty_bars_df())
        if not bars.empty and not bars.index.is_monotonic_increasing:
            bars = bars.sort_index()
        entry_open_raw = _bar_scalar(bars, entry_ms, "open") if (not bars.empty and entry_ms in bars.index) else np.nan
        if not _valid_price(entry_open_raw):
            results.append({
                **base, "market": market, "status": "missed_missing_entry", "outcome": "missed_missing_entry",
                "entry_ms": entry_ms, "exit_ms": np.nan, "entry_open": np.nan, "exit_price": np.nan,
                "gross_ret": np.nan, "fee_cost": np.nan, "slippage_cost": np.nan,
                "funding_ret": np.nan, "net_ret": np.nan, "n_funding": 0,
                "missing_funding_slots": 0, "missing_marks": 0, "missing_bar_gaps": 0,
            })
            continue

        entry_open = float(entry_open_raw)
        tp = entry_open * (1.0 + sign * float(barrier_pct))
        sl = entry_open * (1.0 - sign * float(barrier_pct))

        idx_arr = bars.index.to_numpy(dtype=np.int64)
        lo_pos = int(np.searchsorted(idx_arr, entry_ms, side="left"))
        hi_pos = int(np.searchsorted(idx_arr, entry_ms + max_hold, side="left"))
        walk_bars = bars.iloc[lo_pos:hi_pos]
        outcome = "timeout"
        exit_ms: int | None = None
        exit_price: float | None = None
        status = "ok"

        for bar_ms_raw, bar in walk_bars.iterrows():
            bar_ms = int(bar_ms_raw)
            bar_open = float(bar["open"])
            high, low = float(bar["high"]), float(bar["low"])
            if not (math.isfinite(high) and math.isfinite(low)):
                continue
            hit_tp = (high >= tp) if sign == 1 else (low <= tp)
            hit_sl = (low <= sl) if sign == 1 else (high >= sl)
            stop_fill = (
                (min(bar_open, sl) if sign == 1 else max(bar_open, sl))
                if math.isfinite(bar_open)
                else sl
            )
            if hit_tp and hit_sl:
                outcome = "ambiguous"
                exit_ms = bar_ms + STEP_MS
                exit_price = stop_fill
                break
            if hit_sl:
                outcome = "stop"
                exit_ms = bar_ms + STEP_MS
                exit_price = stop_fill
                break
            if hit_tp:
                outcome = "target"
                exit_ms = bar_ms + STEP_MS
                exit_price = tp
                break

        if outcome == "timeout":
            exit_ms, exit_price, status = _find_exit_bar(bars, entry_ms + max_hold, max_wait_ms=DAY_MS)
            if exit_ms is None or exit_price is None:
                gaps = _count_missing_bar_gaps(bars, entry_ms, entry_ms + max_hold)
                results.append({
                    **base, "market": market, "status": status, "outcome": "timeout",
                    "entry_ms": entry_ms, "exit_ms": np.nan, "entry_open": entry_open, "exit_price": np.nan,
                    "gross_ret": np.nan, "fee_cost": np.nan, "slippage_cost": np.nan,
                    "funding_ret": np.nan, "net_ret": np.nan, "n_funding": 0,
                    "missing_funding_slots": 0, "missing_marks": 0, "missing_bar_gaps": int(gaps),
                })
                continue

        assert exit_ms is not None and exit_price is not None
        gaps = _count_missing_bar_gaps(bars, entry_ms, exit_ms)
        metrics = _unit_trade_metrics(symbol, market, sign, entry_ms, exit_ms, entry_open, exit_price, config, bars_5m, funding)
        if market == "perp":
            if metrics["missing_funding_slots"] > 0:
                outcome = "missing_funding"
                status = "missing_funding"
                metrics["funding_ret"] = np.nan
                metrics["net_ret"] = np.nan
            elif metrics["missing_marks"] > 0:
                outcome = "stale_funding_mark"
                status = "stale_funding_mark"
                metrics["funding_ret"] = np.nan
                metrics["net_ret"] = np.nan
        results.append({
            **base,
            "market": market, "status": status, "outcome": outcome,
            "entry_ms": entry_ms, "exit_ms": exit_ms, "entry_open": entry_open, "exit_price": exit_price,
            **metrics, "missing_bar_gaps": int(gaps),
        })

    return pd.DataFrame(results, columns=_BARRIER_COLS)


def _daily_utc_marks(window_start_ms: int, window_end_ms: int) -> set[int]:
    if window_end_ms < window_start_ms:
        return set()
    first_day = ((window_start_ms + DAY_MS - 1) // DAY_MS) * DAY_MS
    return set(range(first_day, window_end_ms + 1, DAY_MS))


def _position_mtm(pos: dict, mark_price: float) -> float:
    sign = 1 if pos["side"] == "long" else -1
    return pos["collateral"] + sign * pos["qty"] * (mark_price - pos["entry_px"])


def simulate_portfolio(
    events_df: pd.DataFrame,
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
    config: SimConfig,
    *,
    signal_mask: pd.Series | None = None,
    mark_timestamps_ms: list[int] | None = None,
    window_start_ms: int | None = None,
    window_end_ms: int | None = None,
) -> dict:
    """Shared-capital BTCUSDT+ETHUSDT causal parallel-ledger portfolio simulator."""
    if signal_mask is None:
        mask = events_df["event"].astype(bool) & events_df["direction"].isin(["long", "short"])
    else:
        if not isinstance(signal_mask, pd.Series) or not signal_mask.index.equals(events_df.index):
            raise ValueError("signal_mask index must match events_df index")
        mask = signal_mask.fillna(False).astype(bool)

    eligible = events_df[mask & events_df["direction"].isin(["long", "short"])].copy()
    if not eligible.empty:
        eligible["entry_ms"] = eligible["model_available_ms"].astype("int64") + config.extra_delay_ms
        if (eligible["entry_ms"] < eligible["end_ms"].astype("int64") + STEP_MS).any():
            raise ValueError("causal violation: entry_ms < end_ms + 300_000")
        eligible = eligible.sort_values(["entry_ms", "symbol"])

    mark_list = sorted({int(m) for m in mark_timestamps_ms}) if mark_timestamps_ms is not None else None
    if window_start_ms is None:
        starts = ([int(eligible["entry_ms"].min())] if not eligible.empty else []) + ([mark_list[0]] if mark_list else [])
        window_start_ms = min(starts) if starts else 0
    if window_end_ms is None:
        ends = ([int(eligible["entry_ms"].max()) + config.hold_ms + DAY_MS] if not eligible.empty else []) + ([mark_list[-1]] if mark_list else [])
        window_end_ms = max(ends) if ends else window_start_ms
    if window_end_ms < window_start_ms:
        raise ValueError("window_end_ms must be >= window_start_ms")

    if not eligible.empty:
        eligible = eligible[(eligible["entry_ms"] >= window_start_ms) & (eligible["entry_ms"] < window_end_ms)].copy()

    daily_utc_set = _daily_utc_marks(window_start_ms, window_end_ms)
    if mark_list is not None:
        user_marks_set = {m for m in mark_list if window_start_ms <= m <= window_end_ms}
    else:
        user_marks_set = set(daily_utc_set) | {window_end_ms}

    entry_groups = {int(ts): grp for ts, grp in eligible.groupby("entry_ms", sort=True)} if not eligible.empty else {}
    fee_rates: dict[Market, float] = {m: _fee_rate(config, m) for m in ("spot", "perp")}
    slip = float(config.slippage_bps) / 10_000.0

    cash = float(config.initial_capital)
    positions: dict[str, dict] = {}
    trades: list[dict] = []
    skipped: list[dict] = []
    user_equity_marks: list[dict] = []
    daily_equity_marks: list[dict] = []
    cum_fees = 0.0
    cum_slippage = 0.0
    cum_funding = 0.0
    total_missing_funding_slots = 0
    total_missing_funding_marks = 0
    bankrupt = False

    def causal_mark_info(
        symbol: str, market: Market, m_ms: int, fallback: float, entry_ms: int,
    ) -> tuple[float, int, bool]:
        latest = _latest_completed_bar(bars_5m.get((symbol, market), _empty_bars_df()), m_ms)
        if latest is None:
            age = max(0, int(m_ms - entry_ms))
            return fallback, age, True
        mark_px, bar_end_ms = latest
        age = max(0, int(m_ms - bar_end_ms))
        return mark_px, age, age > STALE_MARK_AGE_MS

    def settle_pos_funding(symbol: str, pos: dict, m_ms: int) -> None:
        nonlocal cash, cum_funding, total_missing_funding_slots, total_missing_funding_marks
        if pos["market"] != "perp" or m_ms <= pos["last_funding_ms"]:
            return
        bars_perp = bars_5m.get((symbol, "perp"), _empty_bars_df())
        funding_df = funding.get(symbol, _empty_funding_df())
        sign = 1 if pos["side"] == "long" else -1
        delta_f, delta_n, delta_miss_marks, delta_miss_slots = funding_cashflows(
            symbol, sign, pos["qty"], pos["last_funding_ms"], m_ms, bars_perp, funding_df,
        )
        cash += delta_f
        cum_funding += delta_f
        pos["accrued_funding"] += delta_f
        pos["n_funding"] += delta_n
        pos["missing_funding_marks"] += delta_miss_marks
        pos["missing_funding_slots"] += delta_miss_slots
        total_missing_funding_slots += delta_miss_slots
        total_missing_funding_marks += delta_miss_marks
        pos["last_funding_ms"] = m_ms

    def close_position(sym: str, pos: dict, exit_ms: int, exit_base_price: float, status: str) -> None:
        nonlocal cash, cum_fees, cum_slippage
        settle_pos_funding(sym, pos, exit_ms)
        sign = 1 if pos["side"] == "long" else -1
        fee_rate = fee_rates[pos["market"]]
        exit_px = exit_base_price * (1.0 - sign * slip)
        qty = pos["qty"]
        exit_fee = qty * exit_px * fee_rate
        exit_slip = sign * qty * (exit_base_price - exit_px)
        realized_price_pnl = sign * qty * (exit_px - pos["entry_px"])

        cash += pos["collateral"] + realized_price_pnl - exit_fee
        cum_fees += exit_fee
        cum_slippage += exit_slip

        gross_pnl = sign * qty * (exit_base_price - pos["entry_open"])
        total_fee = pos["entry_fee"] + exit_fee
        total_slip = pos["entry_slippage"] + exit_slip
        net_pnl = gross_pnl - total_fee - total_slip + pos["accrued_funding"]

        trades.append({
            "symbol": sym,
            "side": pos["side"],
            "market": pos["market"],
            "entry_ms": pos["entry_ms"],
            "exit_ms": exit_ms,
            "entry_open": pos["entry_open"],
            "entry_px": pos["entry_px"],
            "exit_open": exit_base_price,
            "exit_px": exit_px,
            "qty": qty,
            "notional": qty * pos["entry_px"],
            "gross_pnl": gross_pnl,
            "fee_usd": total_fee,
            "slippage_usd": total_slip,
            "funding_usd": pos["accrued_funding"],
            "net_pnl": net_pnl,
            "status": status,
            "missing_funding_slots": int(pos["missing_funding_slots"]),
            "missing_funding_marks": int(pos["missing_funding_marks"]),
            "has_missing_funding": bool(pos["missing_funding_slots"] > 0 or pos["missing_funding_marks"] > 0),
        })

    def compute_portfolio_mtm(m_ms: int) -> tuple[float, float, int, bool]:
        mtm_value = 0.0
        gross_exposure = 0.0
        max_age = 0
        any_stale = False
        for sym, pos in positions.items():
            mark, age, is_stale = causal_mark_info(
                sym, pos["market"], m_ms, pos["entry_open"], pos["entry_ms"],
            )
            mtm_value += _position_mtm(pos, mark)
            gross_exposure += pos["qty"] * mark
            if age > max_age:
                max_age = age
            if is_stale:
                any_stale = True
        return cash + mtm_value, gross_exposure, int(max_age), bool(any_stale)

    def check_bankruptcy(m_ms: int) -> None:
        nonlocal bankrupt
        if bankrupt:
            return
        equity_check, _, _, _ = compute_portfolio_mtm(m_ms)
        if equity_check <= 0.0:
            bankrupt = True
            for sym in sorted(list(positions.keys())):
                pos = positions.pop(sym)
                mark_px, _, _ = causal_mark_info(
                    sym, pos["market"], m_ms, pos["entry_open"], pos["entry_ms"],
                )
                close_position(sym, pos, m_ms, mark_px, "bankrupt_liquidation")

    heap: list[int] = sorted(
        {window_start_ms, window_end_ms}
        | set(entry_groups.keys())
        | user_marks_set
        | daily_utc_set
    )
    heapq.heapify(heap)
    scheduled_set = set(heap)

    def push_time(ts: int) -> None:
        if ts <= window_end_ms and ts not in scheduled_set:
            scheduled_set.add(ts)
            heapq.heappush(heap, ts)

    prev_t = window_start_ms
    while heap:
        t = heapq.heappop(heap)
        if config.cash_yield_annual > 0.0 and t > prev_t and cash > 0.0:
            dt_years = (t - prev_t) / (365.25 * DAY_MS)
            cash *= (1.0 + config.cash_yield_annual) ** dt_years
        prev_t = t

        # 1. Process scheduled exits at t (deferring cleanly if exact bar missing)
        for sym in sorted(list(positions.keys())):
            pos = positions[sym]
            if pos["actual_exit_ms"] > t:
                continue
            bars = bars_5m.get((sym, pos["market"]), _empty_bars_df())
            bar_open = bars.loc[t, "open"] if (not bars.empty and t in bars.index) else np.nan
            if _valid_price(bar_open):
                positions.pop(sym)
                close_position(sym, pos, t, float(bar_open), pos["exit_status"])
            elif t < window_end_ms:
                max_delay_end = min(pos["target_exit_ms"] + DAY_MS, window_end_ms)
                delayed_ms, _, _ = _find_exit_bar(bars, t, max_wait_ms=max(0, max_delay_end - t))
                if delayed_ms is not None and delayed_ms <= window_end_ms:
                    pos["actual_exit_ms"] = delayed_ms
                    pos["exit_status"] = "delayed_exit_missing_data"
                    push_time(delayed_ms)
                else:
                    pos["actual_exit_ms"] = window_end_ms + 1  # Wait for terminal window_end_ms

        # 2. Settle funding for open perp positions up to t
        for sym in sorted(positions):
            settle_pos_funding(sym, positions[sym], t)

        check_bankruptcy(t)

        # 3. Terminal liquidation at window_end_ms using latest completed 5m close <= window_end_ms
        if t == window_end_ms and config.charge_terminal_liquidation:
            for sym in sorted(list(positions.keys())):
                pos = positions.pop(sym)
                bars = bars_5m.get((sym, pos["market"]), _empty_bars_df())
                term_close = _latest_completed_close(bars, window_end_ms)
                if term_close is None:
                    skipped.append({
                        "symbol": sym, "reason": "terminal_no_bars",
                        "model_available_ms": pos["model_available_ms"],
                        "entry_ms": pos["entry_ms"], "direction": pos["side"],
                    })
                    continue
                close_position(sym, pos, window_end_ms, term_close, "terminal_liquidation")
            check_bankruptcy(t)

        # 4. Causal marks at user_marks and daily_utc_marks
        if t in user_marks_set or t in daily_utc_set:
            raw_equity_now, gross_now, max_age_now, stale_now = compute_portfolio_mtm(t)
            equity_now = max(0.0, raw_equity_now)
            mark_row = {
                "timestamp_ms": t,
                "equity": equity_now,
                "cash": cash,
                "gross_exposure": gross_now,
                "n_positions": len(positions),
                "cum_fees": cum_fees,
                "cum_slippage": cum_slippage,
                "cum_funding": cum_funding,
                "max_mark_age_ms": max_age_now,
                "stale_mark": stale_now,
            }
            if t in user_marks_set:
                user_equity_marks.append(mark_row)
            if t in daily_utc_set:
                daily_equity_marks.append(mark_row)

        # 5. Process new entries at t (exits and funding <= t are already settled)
        if t < window_end_ms and t in entry_groups:
            group = entry_groups[t]
            if bankrupt:
                for _, row in group.iterrows():
                    skipped.append({
                        "symbol": str(row["symbol"]),
                        "reason": "blocked_bankrupt",
                        "model_available_ms": int(row["model_available_ms"]),
                        "entry_ms": t,
                        "direction": row["direction"],
                    })
                continue

            raw_equity_t, current_gross, _, _ = compute_portfolio_mtm(t)
            equity_t = max(0.0, raw_equity_t)
            requests: list[dict] = []
            seen_batch: set[str] = set()

            for _, row in group.iterrows():
                sym = str(row["symbol"])
                direction: Direction = row["direction"]
                avail_ms = int(row["model_available_ms"])

                if sym in positions or sym in seen_batch:
                    skipped.append({
                        "symbol": sym, "reason": "blocked_already_open",
                        "model_available_ms": avail_ms, "entry_ms": t, "direction": direction,
                    })
                    continue

                market, skip_reason = _resolve_market(config.arm, direction)
                if skip_reason:
                    skipped.append({
                        "symbol": sym, "reason": skip_reason,
                        "model_available_ms": avail_ms, "entry_ms": t, "direction": direction,
                    })
                    continue

                bars = bars_5m.get((sym, market), _empty_bars_df())
                entry_open_raw = _bar_scalar(bars, t, "open") if (not bars.empty and t in bars.index) else np.nan
                if not _valid_price(entry_open_raw):
                    skipped.append({
                        "symbol": sym, "reason": "missed_missing_entry",
                        "model_available_ms": avail_ms, "entry_ms": t, "direction": direction,
                    })
                    continue

                seen_batch.add(sym)
                requests.append({
                    "symbol": sym,
                    "direction": direction,
                    "market": market,
                    "entry_open": float(entry_open_raw),
                    "model_available_ms": avail_ms,
                    "target_notional": max(0.0, config.per_asset_cap * equity_t),
                })

            if requests:
                available_for_new = max(0.0, config.max_gross_leverage * equity_t - current_gross)
                total_req_notional = sum(r["target_notional"] for r in requests)
                total_req_cash = sum(r["target_notional"] * (1.0 + fee_rates[r["market"]]) for r in requests)

                if total_req_notional <= 0.0 or total_req_cash <= 0.0:
                    scale = 0.0
                else:
                    scale = min(1.0, available_for_new / total_req_notional, max(0.0, cash) / total_req_cash)

                for req in requests:
                    sym = req["symbol"]
                    notional = req["target_notional"] * scale
                    if notional <= 1e-9:
                        skipped.append({
                            "symbol": sym, "reason": "insufficient_capital",
                            "model_available_ms": req["model_available_ms"],
                            "entry_ms": t, "direction": req["direction"],
                        })
                        continue

                    sign = 1 if req["direction"] == "long" else -1
                    fee_rate = fee_rates[req["market"]]
                    entry_px = req["entry_open"] * (1.0 + sign * slip)
                    qty = notional / entry_px
                    entry_fee = notional * fee_rate
                    entry_slip = sign * qty * (entry_px - req["entry_open"])

                    cash -= notional + entry_fee
                    cum_fees += entry_fee
                    cum_slippage += entry_slip

                    target_exit_ms = t + config.hold_ms
                    positions[sym] = {
                        "side": req["direction"],
                        "market": req["market"],
                        "qty": qty,
                        "entry_open": req["entry_open"],
                        "entry_px": entry_px,
                        "entry_ms": t,
                        "target_exit_ms": target_exit_ms,
                        "actual_exit_ms": target_exit_ms,
                        "exit_status": "closed",
                        "collateral": notional,
                        "entry_fee": entry_fee,
                        "entry_slippage": entry_slip,
                        "accrued_funding": 0.0,
                        "n_funding": 0,
                        "missing_funding_slots": 0,
                        "missing_funding_marks": 0,
                        "last_funding_ms": t,
                        "model_available_ms": req["model_available_ms"],
                    }
                    if target_exit_ms <= window_end_ms:
                        push_time(target_exit_ms)

    raw_terminal_equity, _, _, _ = compute_portfolio_mtm(window_end_ms)
    terminal_equity = max(0.0, raw_terminal_equity)
    trades_df = pd.DataFrame(trades, columns=_TRADE_COLS) if trades else pd.DataFrame(columns=_TRADE_COLS)
    skipped_df = pd.DataFrame(skipped, columns=_SKIPPED_COLS) if skipped else pd.DataFrame(columns=_SKIPPED_COLS)

    equity_marked_df = (
        pd.DataFrame(user_equity_marks).set_index("timestamp_ms")[_EQUITY_COLS]
        if user_equity_marks
        else _empty_equity_df()
    )
    equity_daily_df = (
        pd.DataFrame(daily_equity_marks).set_index("timestamp_ms")[_EQUITY_COLS]
        if daily_equity_marks
        else _empty_equity_df()
    )

    ref_marks = user_equity_marks if user_equity_marks else daily_equity_marks
    max_gross = float(max((m["gross_exposure"] for m in ref_marks), default=0.0))
    avg_gross = float(np.mean([m["gross_exposure"] for m in ref_marks])) if ref_marks else 0.0
    turnover = float(trades_df["notional"].sum() / config.initial_capital) if not trades_df.empty else 0.0
    stale_mark_count = int(sum(1 for m in ref_marks if m["stale_mark"]))
    max_mark_age_ms = int(max((m["max_mark_age_ms"] for m in ref_marks), default=0))

    summary = {
        "initial_capital": float(config.initial_capital),
        "terminal_equity": float(terminal_equity),
        "total_return": float(terminal_equity / config.initial_capital - 1.0),
        "total_fees_usd": float(cum_fees),
        "total_slippage_usd": float(cum_slippage),
        "total_funding_usd": float(cum_funding),
        "total_missing_funding_slots": int(total_missing_funding_slots),
        "total_missing_funding_marks": int(total_missing_funding_marks),
        "stale_mark_count": stale_mark_count,
        "max_mark_age_ms": max_mark_age_ms,
        "bankrupt": bool(bankrupt),
        "n_trades": int(len(trades_df)),
        "n_skipped": int(len(skipped_df)),
        "n_open_at_end": int(len(positions)),
        "max_gross_exposure": max_gross,
        "avg_gross_exposure": avg_gross,
        "turnover": turnover,
    }
    return {
        "trades": trades_df,
        "skipped": skipped_df,
        "equity_marked": equity_marked_df,
        "equity_daily_utc": equity_daily_df,
        "summary": summary,
    }


def simulate_passive_btc_eth(
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    initial_capital: float,
    mark_timestamps_ms: list[int] | None,
    window_start_ms: int,
    window_end_ms: int,
    *,
    fee_bps: float = 5.0,
    slippage_bps: float = 5.0,
    charge_terminal_liquidation: bool = True,
    strict_start: bool = False,
) -> dict:
    """50/50 passive BTC/ETH spot buy-and-hold benchmark on identical capital & timestamps."""
    if not _is_finite_real(initial_capital) or initial_capital <= 0.0:
        raise ValueError("initial_capital must be finite and positive")
    if not _is_finite_real(fee_bps) or fee_bps < 0.0:
        raise ValueError("fee_bps must be finite and >= 0")
    if not _is_finite_real(slippage_bps) or slippage_bps < 0.0:
        raise ValueError("slippage_bps must be finite and >= 0")
    if window_end_ms < window_start_ms:
        raise ValueError("window_end_ms must be >= window_start_ms")

    fee_rate = float(fee_bps) / 10_000.0
    slip = float(slippage_bps) / 10_000.0
    half_capital = float(initial_capital) / 2.0

    legs: dict[str, dict] = {}
    entry_delay_ms: dict[str, int] = {}
    cash = float(initial_capital)
    cum_fees = 0.0
    cum_slippage = 0.0

    for sym in SYMBOLS:
        bars = bars_5m.get((sym, "spot"), _empty_bars_df())
        if not bars.empty and not bars.index.is_monotonic_increasing:
            bars = bars.sort_index()
        candidates = bars[(bars.index >= window_start_ms) & (bars.index <= window_end_ms)]
        if candidates.empty:
            raise ValueError(f"Missing spot bars for passive benchmark ({sym})")
        entry_ms = int(candidates.index[0])
        delay_ms = int(entry_ms - window_start_ms)
        entry_delay_ms[sym] = delay_ms
        if strict_start and delay_ms > STEP_MS:
            raise ValueError(f"Passive benchmark entry delayed by {delay_ms}ms > {STEP_MS}ms for {sym}")
        entry_open = float(candidates.iloc[0]["open"])
        if not _valid_price(entry_open):
            raise ValueError(f"Invalid entry price for passive benchmark ({sym})")
        entry_px = entry_open * (1.0 + slip)
        qty = half_capital / (entry_px * (1.0 + fee_rate))
        notional = qty * entry_px
        entry_fee = notional * fee_rate
        entry_slip = qty * (entry_px - entry_open)
        cash -= notional + entry_fee
        cum_fees += entry_fee
        cum_slippage += entry_slip
        legs[sym] = {
            "bars": bars,
            "entry_ms": entry_ms,
            "entry_open": entry_open,
            "entry_px": entry_px,
            "qty": qty,
            "notional": notional,
            "entry_fee": entry_fee,
            "entry_slip": entry_slip,
        }

    daily_utc_set = _daily_utc_marks(window_start_ms, window_end_ms)
    if mark_timestamps_ms is not None:
        user_marks_set = {int(m) for m in mark_timestamps_ms if window_start_ms <= int(m) <= window_end_ms}
    else:
        user_marks_set = set(daily_utc_set) | {window_end_ms}

    all_marks = sorted(user_marks_set | daily_utc_set | {window_end_ms})
    user_equity_marks: list[dict] = []
    daily_equity_marks: list[dict] = []
    trades: list[dict] = []
    liquidated = False
    stale_terminal_mark = False

    def mark_leg_info(leg: dict, m_ms: int) -> tuple[float, int, bool]:
        latest = _latest_completed_bar(leg["bars"], m_ms)
        if latest is None:
            age = max(0, int(m_ms - leg["entry_ms"]))
            return leg["entry_open"], age, True
        mark_px, bar_end_ms = latest
        age = max(0, int(m_ms - bar_end_ms))
        return mark_px, age, age > STALE_MARK_AGE_MS

    for m in all_marks:
        if m == window_end_ms and charge_terminal_liquidation and not liquidated:
            for sym in SYMBOLS:
                leg = legs.pop(sym)
                latest_term = _latest_completed_bar(leg["bars"], window_end_ms)
                if latest_term is None:
                    exit_close = leg["entry_open"]
                    stale_terminal_mark = True
                else:
                    exit_close, bar_end_ms = latest_term
                    if (window_end_ms - bar_end_ms) > STALE_MARK_AGE_MS:
                        stale_terminal_mark = True
                exit_px = exit_close * (1.0 - slip)
                qty = leg["qty"]
                exit_fee = qty * exit_px * fee_rate
                exit_slip = qty * (exit_close - exit_px)
                cash += qty * exit_px - exit_fee
                cum_fees += exit_fee
                cum_slippage += exit_slip
                gross_pnl = qty * (exit_close - leg["entry_open"])
                total_fee = leg["entry_fee"] + exit_fee
                total_slip = leg["entry_slip"] + exit_slip
                trades.append({
                    "symbol": sym,
                    "side": "long",
                    "market": "spot",
                    "entry_ms": leg["entry_ms"],
                    "exit_ms": window_end_ms,
                    "entry_open": leg["entry_open"],
                    "entry_px": leg["entry_px"],
                    "exit_open": exit_close,
                    "exit_px": exit_px,
                    "qty": qty,
                    "notional": leg["notional"],
                    "gross_pnl": gross_pnl,
                    "fee_usd": total_fee,
                    "slippage_usd": total_slip,
                    "funding_usd": 0.0,
                    "net_pnl": gross_pnl - total_fee - total_slip,
                    "status": "passive_terminal_liquidation",
                    "missing_funding_slots": 0,
                    "missing_funding_marks": 0,
                    "has_missing_funding": False,
                })
            liquidated = True

        mtm_total = 0.0
        gross_exposure = 0.0
        n_open = 0
        max_mark_age = 0
        any_stale = False
        for leg in legs.values():
            if m >= leg["entry_ms"]:
                mark_px, age, is_stale = mark_leg_info(leg, m)
                leg_val = leg["qty"] * mark_px
                mtm_total += leg_val
                gross_exposure += leg_val
                n_open += 1
                if age > max_mark_age:
                    max_mark_age = age
                if is_stale:
                    any_stale = True
            else:
                mtm_total += leg["notional"] + leg["entry_fee"]

        equity = cash + mtm_total
        mark_row = {
            "timestamp_ms": m,
            "equity": equity,
            "cash": cash,
            "gross_exposure": gross_exposure,
            "n_positions": n_open,
            "cum_fees": cum_fees,
            "cum_slippage": cum_slippage,
            "cum_funding": 0.0,
            "max_mark_age_ms": int(max_mark_age),
            "stale_mark": bool(any_stale),
        }
        if m in user_marks_set:
            user_equity_marks.append(mark_row)
        if m in daily_utc_set:
            daily_equity_marks.append(mark_row)

    if not charge_terminal_liquidation:
        for sym in SYMBOLS:
            leg = legs[sym]
            trades.append({
                "symbol": sym,
                "side": "long",
                "market": "spot",
                "entry_ms": leg["entry_ms"],
                "exit_ms": np.nan,
                "entry_open": leg["entry_open"],
                "entry_px": leg["entry_px"],
                "exit_open": np.nan,
                "exit_px": np.nan,
                "qty": leg["qty"],
                "notional": leg["notional"],
                "gross_pnl": np.nan,
                "fee_usd": leg["entry_fee"],
                "slippage_usd": leg["entry_slip"],
                "funding_usd": 0.0,
                "net_pnl": np.nan,
                "status": "passive_open",
                "missing_funding_slots": 0,
                "missing_funding_marks": 0,
                "has_missing_funding": False,
            })

    terminal_mtm = 0.0
    for leg in legs.values():
        px, _, is_stale = mark_leg_info(leg, window_end_ms)
        if is_stale:
            stale_terminal_mark = True
        terminal_mtm += leg["qty"] * px
    terminal_equity = cash + terminal_mtm

    trades_df = pd.DataFrame(trades, columns=_TRADE_COLS)
    equity_marked_df = (
        pd.DataFrame(user_equity_marks).set_index("timestamp_ms")[_EQUITY_COLS]
        if user_equity_marks
        else _empty_equity_df()
    )
    equity_daily_df = (
        pd.DataFrame(daily_equity_marks).set_index("timestamp_ms")[_EQUITY_COLS]
        if daily_equity_marks
        else _empty_equity_df()
    )
    ref_marks = user_equity_marks if user_equity_marks else daily_equity_marks

    return {
        "trades": trades_df,
        "skipped": pd.DataFrame(columns=_SKIPPED_COLS),
        "equity_marked": equity_marked_df,
        "equity_daily_utc": equity_daily_df,
        "summary": {
            "initial_capital": float(initial_capital),
            "terminal_equity": float(terminal_equity),
            "total_return": float(terminal_equity / initial_capital - 1.0),
            "total_fees_usd": float(cum_fees),
            "total_slippage_usd": float(cum_slippage),
            "total_funding_usd": 0.0,
            "n_trades": int(len(trades_df)) if charge_terminal_liquidation else 0,
            "n_skipped": 0,
            "n_open_at_end": int(len(legs)),
            "max_gross_exposure": float(max((m["gross_exposure"] for m in ref_marks), default=0.0)),
            "avg_gross_exposure": float(np.mean([m["gross_exposure"] for m in ref_marks])) if ref_marks else 0.0,
            "turnover": float(trades_df["notional"].sum() / initial_capital) if not trades_df.empty else 0.0,
            "stale_mark_count": int(sum(1 for m in ref_marks if m["stale_mark"])),
            "max_mark_age_ms": int(max((m["max_mark_age_ms"] for m in ref_marks), default=0)),
            "entry_delay_ms": entry_delay_ms,
            "stale_terminal_mark": bool(stale_terminal_mark),
        },
    }
