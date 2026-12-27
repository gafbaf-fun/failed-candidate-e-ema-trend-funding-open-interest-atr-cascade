"""Candidate E causal HTF portfolio execution simulator and random controls.

Implements the frozen Candidate E v1.1 specification
(docs/candidate_e_htf_overlay_registry.md) with 1:1 ledger, cost, funding, and
marking parity with Candidate D (d_sim.py).

Non-negotiable invariants:
- Strict causal ordering: entry_ms >= end_ms + 300_000 (hard ValueError).
- Strict holdout firewall: window_end_ms < 2024-01-01 00:00:00 UTC by default.
- Zero look-ahead intrabar 5m event scanning with adverse stop-first ambiguity.
- Exact realized signed Binance 8h funding via d_sim.funding_cashflows with
  verified spot 5m fallback marks only when perp marks are absent (<= 10m age).
- Strict overlay schema validation and fail-closed Overlay A availability.
- Soft-stop re-entry anti-churn guard (base_dir reset OR >= 24h + extreme break).
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Literal

import numpy as np
import pandas as pd

from . import d_sim
from .d_sim import (
    DAY_MS,
    EIGHT_HOURS_MS,
    FUNDING_MAX_MARK_AGE_MS,
    HALF_HOUR_MS,
    STALE_MARK_AGE_MS,
    STEP_MS,
    _EQUITY_COLS,
    _SKIPPED_COLS,
    _TRADE_COLS,
    _bar_scalar,
    _daily_utc_marks,
    _empty_bars_df,
    _empty_equity_df,
    _empty_funding_df,
    _find_exit_bar,
    _is_finite_real,
    _is_int,
    _latest_completed_bar,
    _latest_completed_close,
    _position_mtm,
    _resolve_market,
    _valid_price,
    funding_cashflows,
    simulate_passive_btc_eth,
)

__all__ = [
    "COOLDOWN_MS",
    "EPolicyConfig",
    "HOLDOUT_START_MS",
    "TWELVE_H_MS",
    "funding_cashflows",
    "simulate_candidate_e",
    "simulate_matched_random_htf",
    "simulate_overlay_c_random_placebo",
    "simulate_passive_btc_eth",
]

TWELVE_H_MS = 12 * 3_600_000
COOLDOWN_MS = 24 * 3_600_000
HOLDOUT_START_MS = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp() * 1000)

OverlayA = Literal["none", "haircut", "gate"]
OverlayB = Literal["none", "lock_k20", "lock_k25", "staged_k20"]
OverlayC = Literal["none", "tighten_twoplus", "exit_twoplus", "exit_flowcross"]
OverlayD = Literal["none", "tp20_nobe", "tp20_be", "tp15_nobe", "tp15_be", "runner30"]

_VALID_ARMS = frozenset({"spot_long_perp_short", "long_spot"})
_VALID_OVA = frozenset({"none", "haircut", "gate"})
_VALID_OVB = frozenset({"none", "lock_k20", "lock_k25", "staged_k20"})
_VALID_OVC = frozenset({"none", "tighten_twoplus", "exit_twoplus", "exit_flowcross"})
_VALID_OVD = frozenset({"none", "tp20_nobe", "tp20_be", "tp15_nobe", "tp15_be", "runner30"})

_E_TRADE_COLS = [
    *_TRADE_COLS,
    "exit_reason",
    "sleeve",
    "tranche_id",
    "campaign_id",
    "n_spot_fallback_funding_marks",
]
_AUDIT_COLS = [
    "timestamp_ms", "symbol", "stage", "side", "market",
    "reason", "qty", "price", "notional",
]
_OVC_COLS = [
    "open_ms", "end_ms", "direction", "votes", "two_plus",
    "flow_group", "positioning", "cross", "is_two_plus", "is_flow_cross",
]
_TP_MULT_MAP: dict[str, tuple[float, bool]] = {
    "tp20_nobe": (2.0, False),
    "tp20_be": (2.0, True),
    "tp15_nobe": (1.5, False),
    "tp15_be": (1.5, True),
}
_HARD_STOP_EXITS = frozenset({"hard_stop", "runner30_be_stop"})
_BE_STOP_EXITS = frozenset({"be_stop", "be_stop_same_bar_ambiguous"})
_SOFT_STOP_EXITS = frozenset({"soft_stop"})
_PARTIAL_EXITS = frozenset({
    "tp1_partial",
    "overlay_c_partial_1",
    "runner30_transfer_close",
})


@dataclass(frozen=True)
class EPolicyConfig:
    """Frozen configuration for a Candidate E HTF + overlay policy."""

    name: str
    arm: d_sim.Arm = "spot_long_perp_short"
    overlay_a: OverlayA = "none"
    overlay_b: OverlayB = "none"
    overlay_c: OverlayC = "none"
    overlay_d: OverlayD = "none"
    initial_capital: float = 100_000.0
    per_asset_cap: float = 0.50
    max_gross_leverage: float = 1.00
    sigma_target: float = 0.35
    risk_cap_1r: float = 0.025
    fee_bps: float = 5.0
    slippage_bps: float = 5.0
    extra_delay_ms: int = 0
    charge_terminal_liquidation: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if self.arm not in _VALID_ARMS:
            raise ValueError(f"invalid arm: {self.arm!r}; expected one of {sorted(_VALID_ARMS)}")
        if self.overlay_a not in _VALID_OVA:
            raise ValueError(f"invalid overlay_a: {self.overlay_a!r}")
        if self.overlay_b not in _VALID_OVB:
            raise ValueError(f"invalid overlay_b: {self.overlay_b!r}")
        if self.overlay_c not in _VALID_OVC:
            raise ValueError(f"invalid overlay_c: {self.overlay_c!r}")
        if self.overlay_d not in _VALID_OVD:
            raise ValueError(f"invalid overlay_d: {self.overlay_d!r}")
        if not _is_finite_real(self.initial_capital) or self.initial_capital <= 0.0:
            raise ValueError("initial_capital must be finite and positive")
        if not _is_finite_real(self.per_asset_cap) or not (0.0 < self.per_asset_cap <= 1.0):
            raise ValueError("per_asset_cap must be finite and in (0, 1]")
        if not _is_finite_real(self.max_gross_leverage) or not (0.0 < self.max_gross_leverage <= 1.0):
            raise ValueError("max_gross_leverage must be finite and in (0, 1]")
        if not _is_finite_real(self.sigma_target) or self.sigma_target <= 0.0:
            raise ValueError("sigma_target must be finite and positive")
        if not _is_finite_real(self.risk_cap_1r) or not (0.0 < self.risk_cap_1r <= 1.0):
            raise ValueError("risk_cap_1r must be finite and in (0, 1]")
        if not _is_finite_real(self.fee_bps) or self.fee_bps < 0.0:
            raise ValueError("fee_bps must be finite and >= 0")
        if not _is_finite_real(self.slippage_bps) or self.slippage_bps < 0.0:
            raise ValueError("slippage_bps must be finite and >= 0")
        if not _is_int(self.extra_delay_ms) or self.extra_delay_ms < 0 or self.extra_delay_ms % STEP_MS != 0:
            raise ValueError("extra_delay_ms must be a non-negative multiple of 300_000")
        if not isinstance(self.charge_terminal_liquidation, bool):
            raise ValueError("charge_terminal_liquidation must be a bool")


def _opposite(side: str) -> str:
    return "short" if side == "long" else "long"


def _side_sign(side: str) -> int:
    return 1 if side == "long" else -1


def _safe_float(val: object) -> float | None:
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _safe_bool(val: object) -> bool:
    if val is None:
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (float, np.floating)) and math.isnan(val):
        return False
    return bool(val)


def _prep_bars(bars_5m: dict[tuple[str, str], pd.DataFrame]) -> dict[tuple[str, str], pd.DataFrame]:
    prepped: dict[tuple[str, str], pd.DataFrame] = {}
    for key, df in bars_5m.items():
        if df is None or df.empty:
            prepped[key] = _empty_bars_df()
        else:
            out = df if df.index.is_monotonic_increasing else df.sort_index()
            if out.index.has_duplicates:
                out = out[~out.index.duplicated(keep="first")]
            prepped[key] = out
    return prepped


def _extract_bar_arrays(
    bars_map: dict[tuple[str, str], pd.DataFrame],
) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    arrays: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for key, df in bars_map.items():
        if df.empty:
            empty_i = np.empty(0, dtype=np.int64)
            empty_f = np.empty(0, dtype=np.float64)
            arrays[key] = {
                "event_ms": empty_i,
                "end_ms": empty_i,
                "open": empty_f,
                "high": empty_f,
                "low": empty_f,
                "close": empty_f,
            }
        else:
            event_ms = df.index.to_numpy(dtype=np.int64)
            end_ms = df["end_ms"].to_numpy(dtype=np.int64) if "end_ms" in df.columns else event_ms + STEP_MS
            arrays[key] = {
                "event_ms": event_ms,
                "end_ms": end_ms,
                "open": df["open"].to_numpy(dtype=np.float64),
                "high": df["high"].to_numpy(dtype=np.float64),
                "low": df["low"].to_numpy(dtype=np.float64),
                "close": df["close"].to_numpy(dtype=np.float64),
            }
    return arrays


def _settle_funding_with_spot_fallback(
    symbol: str,
    direction: int,
    qty: float,
    start_ms: int,
    end_ms: int,
    bars_perp: pd.DataFrame,
    bars_spot: pd.DataFrame,
    funding_df: pd.DataFrame,
    *,
    max_mark_age_ms: int = FUNDING_MAX_MARK_AGE_MS,
) -> tuple[float, int, int, int, int]:
    """Settle realized Binance 8h funding using perp marks, falling back to spot 5m marks on excluded perp days.

    Returns (total_funding, n_settlements, missing_marks, missing_funding_slots, n_spot_fallback_marks).
    """
    if end_ms <= start_ms:
        return 0.0, 0, 0, 0, 0

    tot_f, n_set, miss_m, miss_s = funding_cashflows(
        symbol, direction, qty, start_ms, end_ms, bars_perp, funding_df,
        max_mark_age_ms=max_mark_age_ms,
    )
    if miss_m == 0:
        return float(tot_f), int(n_set), 0, int(miss_s), 0

    # Rare path: at least one 8h slot lacked a valid perp 5m mark, so settle slot by slot and retry those on spot.
    total_funding = 0.0
    n_settlements = missing_marks = missing_funding_slots = n_spot_fallback = 0
    first_slot = ((int(start_ms) // EIGHT_HOURS_MS) + 1) * EIGHT_HOURS_MS
    for slot_ms in range(first_slot, int(end_ms) + 1, EIGHT_HOURS_MS):
        cash_f, n_set, miss_m, miss_s = funding_cashflows(
            symbol, direction, qty, slot_ms - 1, slot_ms, bars_perp, funding_df, max_mark_age_ms=max_mark_age_ms,
        )
        if miss_m:
            cash_f, n_set, miss_m, _ = funding_cashflows(
                symbol, direction, qty, slot_ms - 1, slot_ms, bars_spot, funding_df, max_mark_age_ms=max_mark_age_ms,
            )
            n_spot_fallback += n_set
        total_funding += cash_f
        n_settlements += n_set
        missing_marks += miss_m
        missing_funding_slots += miss_s

    return total_funding, n_settlements, missing_marks, missing_funding_slots, n_spot_fallback


class _Ledger:
    """Cash, costs, funding and closed trades, shared by the policy simulator and the random control."""

    def __init__(
        self,
        config: EPolicyConfig,
        bars_map: dict[tuple[str, str], pd.DataFrame],
        funding: dict[str, pd.DataFrame],
        log_audit: Callable[..., None] | None = None,
    ) -> None:
        self.fee_rate = float(config.fee_bps) / 10_000.0
        self.slip = float(config.slippage_bps) / 10_000.0
        self.bars_map = bars_map
        self.funding_map = {
            sym: (df if (df is not None and not df.empty) else _empty_funding_df())
            for sym, df in (funding or {}).items()
        }
        self.log_audit = log_audit
        self.cash = float(config.initial_capital)
        self.cum_fees = 0.0
        self.cum_slippage = 0.0
        self.cum_funding = 0.0
        self.missing_funding_slots = 0
        self.missing_funding_marks = 0
        self.spot_fallback_funding_marks = 0
        self.trades: list[dict] = []

    def mark_info(self, pos: dict, m_ms: int) -> tuple[float, int, bool]:
        latest = _latest_completed_bar(self.bars_map.get((pos["symbol"], pos["market"]), _empty_bars_df()), m_ms)
        if latest is None:
            return pos["entry_open"], max(0, int(m_ms - pos["entry_ms"])), True
        mark_px, bar_end_ms = latest
        age = max(0, int(m_ms - bar_end_ms))
        return mark_px, age, age > STALE_MARK_AGE_MS

    def mtm(self, open_positions: list[dict], m_ms: int) -> tuple[float, float, int, bool]:
        """Return (equity, gross exposure, oldest mark age, any stale mark)."""
        mtm_value = 0.0
        gross_exposure = 0.0
        max_age = 0
        any_stale = False
        for pos in open_positions:
            mark, age, is_stale = self.mark_info(pos, m_ms)
            mtm_value += _position_mtm(pos, mark)
            gross_exposure += pos["qty"] * mark
            max_age = max(max_age, age)
            any_stale = any_stale or is_stale
        return self.cash + mtm_value, gross_exposure, max_age, any_stale

    def mark_row(self, open_positions: list[dict], m_ms: int) -> dict:
        equity, gross, max_age, stale = self.mtm(open_positions, m_ms)
        return {
            "timestamp_ms": m_ms,
            "equity": max(0.0, equity),
            "cash": self.cash,
            "gross_exposure": gross,
            "n_positions": len(open_positions),
            "cum_fees": self.cum_fees,
            "cum_slippage": self.cum_slippage,
            "cum_funding": self.cum_funding,
            "max_mark_age_ms": max_age,
            "stale_mark": stale,
        }

    def settle_funding(self, pos: dict, m_ms: int) -> None:
        if pos["market"] != "perp" or m_ms <= pos["last_funding_ms"]:
            return
        sym = pos["symbol"]
        delta_f, _, delta_miss_marks, delta_miss_slots, delta_spot_fb = _settle_funding_with_spot_fallback(
            sym, _side_sign(pos["side"]), pos["qty"], pos["last_funding_ms"], m_ms,
            self.bars_map.get((sym, "perp"), _empty_bars_df()),
            self.bars_map.get((sym, "spot"), _empty_bars_df()),
            self.funding_map.get(sym, _empty_funding_df()),
        )
        self.cash += delta_f
        self.cum_funding += delta_f
        pos["accrued_funding"] += delta_f
        pos["missing_funding_marks"] += delta_miss_marks
        pos["missing_funding_slots"] += delta_miss_slots
        pos["n_spot_fallback_funding_marks"] += delta_spot_fb
        self.missing_funding_slots += delta_miss_slots
        self.missing_funding_marks += delta_miss_marks
        self.spot_fallback_funding_marks += delta_spot_fb
        pos["last_funding_ms"] = m_ms

    def close(
        self,
        pos: dict,
        frac: float,
        exit_ms: int,
        exit_base_price: float,
        status: str,
        exit_reason: str,
    ) -> None:
        frac = float(min(1.0, max(0.0, frac)))
        if frac <= 0.0:
            return
        self.settle_funding(pos, exit_ms)

        sign = _side_sign(pos["side"])
        close_qty = pos["qty"] * frac
        close_collat = pos["collateral"] * frac
        close_entry_fee = pos["entry_fee"] * frac
        close_entry_slip = pos["entry_slippage"] * frac
        accrued_f_chunk = pos["accrued_funding"] * frac

        exit_px = exit_base_price * (1.0 - sign * self.slip)
        exit_fee = close_qty * exit_px * self.fee_rate
        exit_slip = sign * close_qty * (exit_base_price - exit_px)
        realized_price_pnl = sign * close_qty * (exit_px - pos["entry_px"])

        self.cash += close_collat + realized_price_pnl - exit_fee
        self.cum_fees += exit_fee
        self.cum_slippage += exit_slip

        gross_pnl = sign * close_qty * (exit_base_price - pos["entry_open"])
        total_fee = close_entry_fee + exit_fee
        total_slip = close_entry_slip + exit_slip
        net_pnl = gross_pnl - total_fee - total_slip + accrued_f_chunk

        is_full = frac >= 1.0 - 1e-12
        miss_slots = int(pos["missing_funding_slots"]) if is_full else 0
        miss_marks = int(pos["missing_funding_marks"]) if is_full else 0
        spot_fb = int(pos["n_spot_fallback_funding_marks"]) if is_full else 0
        has_miss = bool(pos["missing_funding_slots"] > 0 or pos["missing_funding_marks"] > 0)

        self.trades.append({
            "symbol": pos["symbol"],
            "side": pos["side"],
            "market": pos["market"],
            "entry_ms": pos["entry_ms"],
            "exit_ms": exit_ms,
            "entry_open": pos["entry_open"],
            "entry_px": pos["entry_px"],
            "exit_open": exit_base_price,
            "exit_px": exit_px,
            "qty": close_qty,
            "notional": close_qty * pos["entry_px"],
            "gross_pnl": gross_pnl,
            "fee_usd": total_fee,
            "slippage_usd": total_slip,
            "funding_usd": accrued_f_chunk,
            "net_pnl": net_pnl,
            "status": status,
            "missing_funding_slots": miss_slots,
            "missing_funding_marks": miss_marks,
            "has_missing_funding": has_miss,
            "exit_reason": exit_reason,
            "sleeve": pos["sleeve"],
            "tranche_id": int(pos["tranche_id"]),
            "campaign_id": int(pos["campaign_id"]),
            "n_spot_fallback_funding_marks": spot_fb,
        })
        if self.log_audit is not None:
            self.log_audit(
                exit_ms, pos["symbol"], "FILL", _opposite(pos["side"]), pos["market"],
                exit_reason, close_qty, exit_px, close_qty * exit_px,
            )

        if not is_full:
            pos["qty"] -= close_qty
            pos["collateral"] -= close_collat
            pos["entry_fee"] -= close_entry_fee
            pos["entry_slippage"] -= close_entry_slip
            pos["accrued_funding"] -= accrued_f_chunk
        else:
            pos["qty"] = 0.0
            pos["collateral"] = 0.0
            pos["entry_fee"] = 0.0
            pos["entry_slippage"] = 0.0
            pos["accrued_funding"] = 0.0

def _required_htf_columns(config: EPolicyConfig) -> set[str]:
    req = {"end_ms", "model_available_ms"}
    if config.overlay_a != "none":
        req |= {"ovA_available", "ovA_crowded_unflushed_long", "ovA_crowded_unflushed_short"}
    if config.overlay_b in ("lock_k20", "lock_k25"):
        suffix = "k20" if config.overlay_b == "lock_k20" else "k25"
        req |= {f"ovB_state_{suffix}", f"ovB_long_blocked_{suffix}"}
    elif config.overlay_b == "staged_k20":
        req |= {
            "ovB_state_k20",
            "ovB_long_blocked_k20",
            "ovB_range_low_k20",
            "ovB_stage1_trigger_k20",
            "ovB_stage2_trigger_k20",
            "ovB_stage3_trigger_k20",
        }
    if config.overlay_d == "runner30":
        req |= {"ovD_bull_flip_2bar"}
    return req


def _build_ovc_lookup(
    overlay_c_triggers: dict[str, pd.DataFrame] | None,
    config: EPolicyConfig,
    window_start_ms: int,
    window_end_ms: int,
) -> dict[str, tuple[np.ndarray, list[dict]]]:
    """Build causally validated sorted Overlay C trigger lists per symbol."""
    out: dict[str, tuple[np.ndarray, list[dict]]] = {}
    if config.overlay_c == "none" or not overlay_c_triggers:
        return out

    flag_col = "is_flow_cross" if config.overlay_c == "exit_flowcross" else "is_two_plus"
    for sym, raw_df in overlay_c_triggers.items():
        if raw_df is None or raw_df.empty:
            continue
        df = raw_df.copy()
        avail_arr = (
            df["model_available_ms"].to_numpy(dtype=np.int64)
            if "model_available_ms" in df.columns
            else df.index.to_numpy(dtype=np.int64)
        )
        if "end_ms" in df.columns:
            end_arr = df["end_ms"].to_numpy(dtype=np.int64)
            if np.any(avail_arr < end_arr + STEP_MS):
                raise ValueError(f"causal violation in overlay_c_triggers for {sym}: model_available_ms < end_ms + 300_000")
        exec_arr = avail_arr + config.extra_delay_ms

        records: list[dict] = []
        flag_vals = df[flag_col].to_numpy() if flag_col in df.columns else np.zeros(len(df), dtype=bool)
        dir_vals = df["direction"].to_numpy()
        for i in range(len(df)):
            if not _safe_bool(flag_vals[i]):
                continue
            direction = str(dir_vals[i])
            if direction not in ("long", "short"):
                continue
            t_exec = int(exec_arr[i])
            if not (window_start_ms <= t_exec < window_end_ms):
                continue
            records.append({
                "exec_ms": t_exec,
                "direction": direction,
            })
        if records:
            records.sort(key=lambda r: r["exec_ms"])
            ts_arr = np.array([r["exec_ms"] for r in records], dtype=np.int64)
            out[sym] = (ts_arr, records)
    return out


def _resolve_window(
    start_ms: int | None, end_ms: int | None, starts: list[int], ends: list[int], allow_eval: bool,
) -> tuple[int, int]:
    """Default the window to the given times and enforce the holdout firewall."""
    start_ms = int(min(starts, default=0) if start_ms is None else start_ms)
    end_ms = int(max(ends, default=start_ms) if end_ms is None else end_ms)
    if end_ms < start_ms:
        raise ValueError("window_end_ms must be >= window_start_ms")
    if not allow_eval and end_ms >= HOLDOUT_START_MS:
        raise ValueError(
            f"holdout firewall violation: window_end_ms={end_ms} >= 2024-01-01T00:00:00Z ({HOLDOUT_START_MS})"
        )
    return start_ms, end_ms


def _build_result(
    ledger: _Ledger,
    config: EPolicyConfig,
    open_positions: list[dict],
    window_end_ms: int,
    user_equity_marks: list[dict],
    daily_equity_marks: list[dict],
    skipped: list[dict],
    *,
    audit_log: list[dict],
    bankrupt: bool,
    overlay_activations: int,
    n_base_campaigns: int,
) -> dict:
    raw_terminal_equity, _, _, _ = ledger.mtm(open_positions, window_end_ms)
    terminal_equity = max(0.0, raw_terminal_equity)
    trades_df = pd.DataFrame(ledger.trades, columns=_E_TRADE_COLS)
    skipped_df = pd.DataFrame(skipped, columns=_SKIPPED_COLS)
    audit_df = pd.DataFrame(audit_log, columns=_AUDIT_COLS)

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

    n_partial_exits = int(trades_df["exit_reason"].isin(_PARTIAL_EXITS).sum()) if not trades_df.empty else 0
    n_hard_stops = int(trades_df["exit_reason"].isin(_HARD_STOP_EXITS).sum()) if not trades_df.empty else 0
    n_be_stops = int(trades_df["exit_reason"].isin(_BE_STOP_EXITS).sum()) if not trades_df.empty else 0
    n_soft_stops = int(trades_df["exit_reason"].isin(_SOFT_STOP_EXITS).sum()) if not trades_df.empty else 0

    summary = {
        "initial_capital": float(config.initial_capital),
        "terminal_equity": float(terminal_equity),
        "total_return": float(terminal_equity / config.initial_capital - 1.0),
        "total_fees_usd": float(ledger.cum_fees),
        "total_slippage_usd": float(ledger.cum_slippage),
        "total_funding_usd": float(ledger.cum_funding),
        "total_missing_funding_slots": int(ledger.missing_funding_slots),
        "total_missing_funding_marks": int(ledger.missing_funding_marks),
        "n_spot_fallback_funding_marks": int(ledger.spot_fallback_funding_marks),
        "stale_mark_count": stale_mark_count,
        "max_mark_age_ms": max_mark_age_ms,
        "bankrupt": bool(bankrupt),
        "n_trades": int(len(trades_df)),
        "n_skipped": int(len(skipped_df)),
        "n_open_at_end": len(open_positions),
        "max_gross_exposure": max_gross,
        "avg_gross_exposure": avg_gross,
        "turnover": turnover,
        "overlay_activations": int(overlay_activations),
        "n_base_campaigns": int(n_base_campaigns),
        "n_partial_exits": int(n_partial_exits),
        "n_hard_stops": int(n_hard_stops),
        "n_be_stops": int(n_be_stops),
        "n_soft_stops": int(n_soft_stops),
        "n_causal_violations": 0,
    }
    return {
        "trades": trades_df,
        "skipped": skipped_df,
        "audit_log": audit_df,
        "equity_marked": equity_marked_df,
        "equity_daily_utc": equity_daily_df,
        "summary": summary,
    }

def _calc_target_notional(
    equity_t: float,
    close: float,
    sigma_hat: float,
    r1_dist: float,
    config: EPolicyConfig,
) -> float:
    if equity_t <= 0.0 or close <= 0.0 or sigma_hat <= 0.0 or r1_dist <= 0.0:
        return 0.0
    w_vol = config.per_asset_cap * float(np.clip(config.sigma_target / sigma_hat, 0.25, 1.00))
    w_risk = config.risk_cap_1r / (r1_dist / close)
    return float(equity_t * min(config.per_asset_cap, w_vol, w_risk))


def simulate_candidate_e(
    htf_frames: dict[str, pd.DataFrame],
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
    config: EPolicyConfig,
    *,
    overlay_c_triggers: dict[str, pd.DataFrame] | None = None,
    mark_timestamps_ms: list[int] | None = None,
    window_start_ms: int | None = None,
    window_end_ms: int | None = None,
    allow_eval: bool = False,
) -> dict:
    """Shared-capital causal HTF + Tier-2 overlay execution simulator."""
    bars_map = _prep_bars(bars_5m)
    bar_arrays = _extract_bar_arrays(bars_map)

    required_cols = _required_htf_columns(config)
    raw_decisions: list[tuple[int, str, dict]] = []
    for sym in sorted(htf_frames.keys()):
        hdf = htf_frames[sym]
        if hdf is None or hdf.empty:
            continue
        missing = required_cols - set(hdf.columns)
        if missing:
            raise ValueError(f"htf_frames[{sym!r}] missing required columns for {config.name!r}: {sorted(missing)}")
        for open_ms_raw, row in hdf.iterrows():
            end_ms = int(row["end_ms"])
            avail_ms = int(row["model_available_ms"])
            if avail_ms < end_ms + STEP_MS:
                raise ValueError(
                    f"causal violation for {sym}: model_available_ms={avail_ms} < end_ms+300_000 ({end_ms + STEP_MS})"
                )
            exec_t = avail_ms + config.extra_delay_ms
            rec = row.to_dict()
            rec["open_ms"] = int(open_ms_raw)
            rec["end_ms"] = end_ms
            rec["model_available_ms"] = avail_ms
            rec["exec_ms"] = exec_t
            raw_decisions.append((exec_t, sym, rec))

    mark_list = sorted({int(m) for m in mark_timestamps_ms}) if mark_timestamps_ms is not None else None
    exec_times = [d[0] for d in raw_decisions]
    window_start_ms, window_end_ms = _resolve_window(
        window_start_ms,
        window_end_ms,
        exec_times + (mark_list or [])[:1],
        [e + DAY_MS for e in exec_times] + (mark_list or [])[-1:],
        allow_eval,
    )

    decisions_by_t: dict[int, list[tuple[str, dict]]] = {}
    for exec_t, sym, rec in raw_decisions:
        if window_start_ms <= exec_t <= window_end_ms:
            decisions_by_t.setdefault(exec_t, []).append((sym, rec))
    for ts in decisions_by_t:
        decisions_by_t[ts].sort(key=lambda pair: pair[0])

    ovc_lookup = _build_ovc_lookup(overlay_c_triggers, config, window_start_ms, window_end_ms)

    daily_utc_set = _daily_utc_marks(window_start_ms, window_end_ms)
    if mark_list is not None:
        user_marks_set = {m for m in mark_list if window_start_ms <= m <= window_end_ms}
    else:
        user_marks_set = set(daily_utc_set) | {window_end_ms}

    base_positions: dict[str, list[dict]] = {}
    hedge_positions: dict[str, dict] = {}
    cooldown_until: dict[tuple[str, str], int] = {}
    soft_stop_lock: dict[tuple[str, str], dict] = {}
    ovc_reset_lock: set[tuple[str, str]] = set()
    pending_delayed_exits: list[tuple[int, str, str, int, str, float]] = []

    # Overlay activation de-duplication state (M5)
    ova_gate_streak: dict[tuple[str, str], bool] = {}
    ovb_lock_episode_counted: dict[str, bool] = {}

    skipped: list[dict] = []
    audit_log: list[dict] = []
    user_equity_marks: list[dict] = []
    daily_equity_marks: list[dict] = []

    bankrupt = False
    overlay_activations = 0
    n_base_campaigns = 0
    next_tranche_id = 1
    next_campaign_id = 1
    last_ovc_processed_ms: dict[str, int] = {}

    def log_audit(
        ts: int,
        sym: str,
        stage: str,
        side: str,
        market: str,
        reason: str,
        qty: float = 0.0,
        price: float = 0.0,
        notional: float = 0.0,
    ) -> None:
        audit_log.append({
            "timestamp_ms": int(ts),
            "symbol": sym,
            "stage": stage,
            "side": side,
            "market": market,
            "reason": reason,
            "qty": float(qty),
            "price": float(price),
            "notional": float(notional),
        })

    ledger = _Ledger(config, bars_map, funding, log_audit)
    c_rt = 2.0 * (ledger.fee_rate + ledger.slip)

    def record_skip(sym: str, reason: str, avail_ms: int, entry_ms: int, side: str, market: str = "") -> None:
        skipped.append({
            "symbol": sym,
            "reason": reason,
            "model_available_ms": int(avail_ms),
            "entry_ms": int(entry_ms),
            "direction": side,
        })
        log_audit(entry_ms, sym, "SKIPPED", side, market, reason)

    def _record_soft_stop_lock(sym: str, side: str, exit_ms: int, pos: dict) -> None:
        extreme = float(pos["peak_close"] if side == "long" else pos["trough_close"])
        prev = soft_stop_lock.get((sym, side))
        if prev is not None and int(prev["exit_ms"]) == int(exit_ms):
            if side == "long":
                extreme = max(extreme, float(prev["extreme"]))
            else:
                extreme = min(extreme, float(prev["extreme"]))
        soft_stop_lock[(sym, side)] = {
            "exit_ms": int(exit_ms),
            "extreme": extreme,
            "needs_reset": True,
        }

    def all_open_tranches() -> list[dict]:
        out: list[dict] = []
        for sym in sorted(base_positions):
            out.extend(base_positions[sym])
        for sym in sorted(hedge_positions):
            out.append(hedge_positions[sym])
        return out

    def remove_base_tranche(sym: str, tranche_id: int) -> None:
        lst = base_positions.get(sym)
        if not lst:
            return
        removed = next((p for p in lst if p["tranche_id"] == tranche_id), None)
        remaining = [p for p in lst if p["tranche_id"] != tranche_id]
        # C1/H1 v1.3: closing the last remaining base tranche of a campaign that had a C1 partial
        # sets ovc_reset_lock[(sym, side)] to prevent 1.25 ATR stop-and-reenter churn.
        if removed is not None and removed["sleeve"] == "base" and removed["ovc_partial_count"] >= 1:
            same_camp_remaining = [p for p in remaining if p["campaign_id"] == removed["campaign_id"]]
            if not same_camp_remaining:
                ovc_reset_lock.add((sym, removed["side"]))
        if remaining:
            base_positions[sym] = remaining
        else:
            base_positions.pop(sym, None)

    def check_bankruptcy(m_ms: int) -> None:
        nonlocal bankrupt
        if bankrupt:
            return
        equity_check, _, _, _ = ledger.mtm(all_open_tranches(), m_ms)
        if equity_check <= 0.0:
            bankrupt = True
            for sym in sorted(list(base_positions.keys())):
                for pos in list(base_positions.pop(sym, [])):
                    mark_px, _, _ = ledger.mark_info(pos, m_ms)
                    ledger.close(pos, 1.0, m_ms, mark_px, "bankrupt_liquidation", "bankrupt_liquidation")
            for sym in sorted(list(hedge_positions.keys())):
                pos = hedge_positions.pop(sym)
                mark_px, _, _ = ledger.mark_info(pos, m_ms)
                ledger.close(pos, 1.0, m_ms, mark_px, "bankrupt_liquidation", "bankrupt_liquidation")

    def open_tranche(
        sym: str,
        side: str,
        market: d_sim.Market,
        entry_ms: int,
        entry_open: float,
        notional: float,
        avail_ms: int,
        atr_14: float,
        r1_dist: float,
        *,
        campaign_id: int,
        stage: int = 0,
        soft_stop_override: float | None = None,
        hard_stop_override: float | None = None,
        is_stage_in_range: bool = False,
    ) -> dict:
        nonlocal next_tranche_id
        sign = _side_sign(side)
        entry_px = entry_open * (1.0 + sign * ledger.slip)
        qty = notional / entry_px
        entry_fee = notional * ledger.fee_rate
        entry_slip = sign * qty * (entry_px - entry_open)

        ledger.cash -= notional + entry_fee
        ledger.cum_fees += entry_fee
        ledger.cum_slippage += entry_slip

        r_pct = r1_dist / entry_open
        soft_stop = (
            float(soft_stop_override)
            if soft_stop_override is not None and math.isfinite(soft_stop_override)
            else entry_open - sign * 2.5 * atr_14
        )
        hard_stop = (
            float(hard_stop_override)
            if hard_stop_override is not None and math.isfinite(hard_stop_override)
            else entry_open - sign * 4.0 * atr_14
        )

        tp1_px: float | None = None
        if config.overlay_d in _TP_MULT_MAP:
            r_tp, _ = _TP_MULT_MAP[config.overlay_d]
            tp1_px = entry_open * (1.0 + sign * r_tp * r_pct)

        tranche_id = next_tranche_id
        next_tranche_id += 1
        pos = {
            "tranche_id": tranche_id,
            "campaign_id": int(campaign_id),
            "sleeve": "base",
            "stage": int(stage),
            "symbol": sym,
            "side": side,
            "market": market,
            "qty": qty,
            "collateral": notional,
            "entry_fee": entry_fee,
            "entry_slippage": entry_slip,
            "accrued_funding": 0.0,
            "missing_funding_slots": 0,
            "missing_funding_marks": 0,
            "n_spot_fallback_funding_marks": 0,
            "entry_open": entry_open,
            "entry_px": entry_px,
            "entry_ms": int(entry_ms),
            "last_funding_ms": int(entry_ms),
            "model_available_ms": int(avail_ms),
            "r1_dist": float(r1_dist),
            "r_pct": float(r_pct),
            "peak_close": float(entry_open),
            "trough_close": float(entry_open),
            "soft_stop": soft_stop,
            "hard_stop": hard_stop,
            "trail_mult": 2.5,
            "be_active": False,
            "be_px": None,
            "tp1_px": tp1_px,
            "tp1_filled": False,
            "max_unrealized_r": 0.0,
            "ovc_partial_count": 0,
            "ovc_last_partial_ms": None,
            "is_stage_in_range": bool(is_stage_in_range),
        }
        base_positions.setdefault(sym, []).append(pos)
        log_audit(entry_ms, sym, "ORDER", side, market, f"stage_{stage}" if stage else "base_entry", qty, entry_open, notional)
        log_audit(entry_ms, sym, "FILL", side, market, f"stage_{stage}" if stage else "base_entry", qty, entry_px, notional)
        return pos

    def _queue_or_close_at_ms(
        sym: str,
        pos: dict,
        target_ms: int,
        exit_reason: str,
    ) -> bool:
        """Close at exact 5m open at target_ms, or defer up to 24h if missing. Returns True if closed immediately."""
        bars = bars_map.get((sym, pos["market"]), _empty_bars_df())
        bar_open = _bar_scalar(bars, target_ms, "open") if (not bars.empty and target_ms in bars.index) else np.nan
        if _valid_price(bar_open):
            if exit_reason == "runner30_transfer_close":
                _transfer_to_hedge(sym, pos, target_ms, float(bar_open))
                return True
            ledger.close(pos, 1.0, target_ms, float(bar_open), "closed", exit_reason)
            if exit_reason == "soft_stop" and pos["sleeve"] == "base":
                _record_soft_stop_lock(sym, pos["side"], target_ms, pos)
            return True
        if target_ms < window_end_ms:
            max_wait = max(0, min(DAY_MS, window_end_ms - target_ms))
            delayed_ms, delayed_open, _ = _find_exit_bar(bars, target_ms, max_wait_ms=max_wait)
            if delayed_ms is not None and delayed_open is not None and delayed_ms <= window_end_ms:
                pending_delayed_exits.append((
                    int(delayed_ms), sym, pos["sleeve"], int(pos["tranche_id"]),
                    exit_reason, float(delayed_open),
                ))
                push_time(int(delayed_ms))
        return False

    def _transfer_to_hedge(sym: str, pos: dict, exit_ms: int, exit_base_price: float) -> None:
        nonlocal overlay_activations
        ledger.close(pos, 0.70, exit_ms, exit_base_price, "closed", "runner30_transfer_close")
        pos["sleeve"] = "hedge"
        pos["hard_stop"] = pos["entry_open"] * (1.0 - c_rt)
        pos["be_active"] = False
        pos["be_px"] = None
        hedge_positions[sym] = pos
        overlay_activations += 1
        log_audit(
            exit_ms, sym, "INTENT", pos["side"], pos["market"],
            "runner30_transfer_to_hedge", pos["qty"], pos["hard_stop"], pos["qty"] * exit_base_price,
        )

    def _apply_c1_partial_lifo(
        sym: str,
        exec_ms: int,
        exec_open: float,
        exec_status: str,
    ) -> bool:
        tranches = base_positions.get(sym)
        if not tranches:
            return False
        pos_side = tranches[0]["side"]
        sign = _side_sign(pos_side)
        # LIFO / most-vulnerable-first: (unrealized_R ascending, entry_ms descending)
        ordered = sorted(
            tranches,
            key=lambda p: (
                sign * (exec_open - p["entry_open"]) / p["r1_dist"],
                -p["entry_ms"],
            ),
        )
        total_qty = sum(p["qty"] for p in tranches)
        qty_to_close = 0.50 * total_qty
        closed_any = False
        for p in ordered:
            if qty_to_close <= 1e-12:
                break
            if p["qty"] <= qty_to_close + 1e-12:
                qty_to_close -= p["qty"]
                ledger.close(p, 1.0, exec_ms, exec_open, exec_status, "overlay_c_partial_1")
                remove_base_tranche(sym, p["tranche_id"])
                closed_any = True
            else:
                frac = qty_to_close / p["qty"]
                qty_to_close = 0.0
                ledger.close(p, frac, exec_ms, exec_open, exec_status, "overlay_c_partial_1")
                closed_any = True
        for p in base_positions.get(sym, []):
            p["trail_mult"] = 1.25
            p["ovc_partial_count"] = 1
            p["ovc_last_partial_ms"] = exec_ms
        return closed_any

    def _handle_ovc_trigger(sym: str, trig: dict) -> None:
        nonlocal overlay_activations
        trig_ms = int(trig["exec_ms"])
        last_ms = last_ovc_processed_ms.get(sym, -1)
        if trig_ms <= last_ms:
            return
        last_ovc_processed_ms[sym] = trig_ms

        tranches = base_positions.get(sym)
        if not tranches:
            return
        pos_side = tranches[0]["side"]
        if trig["direction"] != _opposite(pos_side):
            return
        campaign_entry_ms = min(p["entry_ms"] for p in tranches)
        if trig_ms < campaign_entry_ms + TWELVE_H_MS:
            return

        if config.overlay_c == "tighten_twoplus":
            partial_count = max(p["ovc_partial_count"] for p in tranches)
            if partial_count == 1:
                last_partial_ms = max(
                    (p["ovc_last_partial_ms"] for p in tranches if p["ovc_last_partial_ms"] is not None),
                    default=None,
                )
                if last_partial_ms is None or trig_ms < last_partial_ms + COOLDOWN_MS:
                    return
            elif partial_count >= 2:
                return

        market = tranches[0]["market"]
        bars = bars_map.get((sym, market), _empty_bars_df())
        trig_open_raw = _bar_scalar(bars, trig_ms, "open") if (not bars.empty and trig_ms in bars.index) else np.nan
        exec_ms = trig_ms
        exec_status = "closed"
        if _valid_price(trig_open_raw):
            exec_open = float(trig_open_raw)
        else:
            max_wait = max(0, min(DAY_MS, window_end_ms - trig_ms))
            delayed_ms, delayed_open, _ = _find_exit_bar(bars, trig_ms, max_wait_ms=max_wait)
            if delayed_ms is None or delayed_open is None or delayed_ms > window_end_ms:
                return
            exec_ms = int(delayed_ms)
            exec_open = float(delayed_open)
            exec_status = "delayed_exit_missing_data"
            if exec_ms > trig_ms:
                delay_reason = (
                    "overlay_c_exit"
                    if config.overlay_c != "tighten_twoplus"
                    else (
                        "overlay_c_partial_1"
                        if max(p["ovc_partial_count"] for p in tranches) == 0
                        else "overlay_c_partial_2"
                    )
                )
                for p in list(tranches):
                    pending_delayed_exits.append((
                        exec_ms, sym, "base", int(p["tranche_id"]),
                        delay_reason, exec_open,
                    ))
                push_time(exec_ms)
                return

        if config.overlay_c == "tighten_twoplus":
            partial_count = max(p["ovc_partial_count"] for p in tranches)
            if partial_count == 0:
                if _apply_c1_partial_lifo(sym, exec_ms, exec_open, exec_status):
                    overlay_activations += 1
            elif partial_count == 1:
                for p in list(base_positions.pop(sym, [])):
                    ledger.close(p, 1.0, exec_ms, exec_open, exec_status, "overlay_c_partial_2")
                # C1/H1 v1.2: regime-reset lock replaces short cooldown (zero added entry turnover)
                ovc_reset_lock.add((sym, pos_side))
                overlay_activations += 1
        elif config.overlay_c in ("exit_twoplus", "exit_flowcross"):
            for p in list(base_positions.pop(sym, [])):
                ledger.close(p, 1.0, exec_ms, exec_open, exec_status, "overlay_c_exit")
            # C1/H1 v1.2: regime-reset lock blocks re-entry until base_dir resets
            ovc_reset_lock.add((sym, pos_side))
            overlay_activations += 1

    def scan_intrabar_interval(prev_t: int, curr_t: int) -> None:
        """Chronologically scan verified 5m bars in [prev_t, curr_t) and Overlay C triggers in (prev_t, curr_t]."""
        nonlocal overlay_activations
        if curr_t <= prev_t:
            return
        active_syms = sorted(set(base_positions.keys()) | set(hedge_positions.keys()))
        if not active_syms:
            return

        for sym in active_syms:
            active_markets: set[d_sim.Market] = set()
            for p in base_positions.get(sym, []):
                active_markets.add(p["market"])
            if sym in hedge_positions:
                active_markets.add(hedge_positions[sym]["market"])

            events: list[tuple[int, int, str, object]] = []
            for mkt in sorted(active_markets):
                arr = bar_arrays.get((sym, mkt))
                if arr is None or arr["event_ms"].size == 0:
                    continue
                ev_ms = arr["event_ms"]
                end_ms = arr["end_ms"]
                lo = int(np.searchsorted(ev_ms, prev_t, side="left"))
                hi = int(np.searchsorted(ev_ms, curr_t, side="left"))
                for idx in range(lo, hi):
                    b_end = int(end_ms[idx])
                    if b_end <= curr_t:
                        events.append((b_end, 0, mkt, idx))

            if config.overlay_c != "none" and sym in ovc_lookup and sym in base_positions:
                ts_arr, recs = ovc_lookup[sym]
                lo_c = int(np.searchsorted(ts_arr, prev_t, side="right"))
                hi_c = int(np.searchsorted(ts_arr, curr_t, side="right"))
                for idx_c in range(lo_c, hi_c):
                    events.append((recs[idx_c]["exec_ms"], 1, "ovc", recs[idx_c]))

            if not events:
                continue
            events.sort(key=lambda e: (e[0], e[1]))

            for ev_end_ms, prio, kind, payload in events:
                if prio == 1:
                    _handle_ovc_trigger(sym, payload)  # type: ignore[arg-type]
                    continue

                mkt = kind  # type: ignore[assignment]
                idx = int(payload)  # type: ignore[arg-type]
                arr = bar_arrays[(sym, mkt)]
                b_open = float(arr["open"][idx])
                b_high = float(arr["high"][idx])
                b_low = float(arr["low"][idx])
                b_start = int(arr["event_ms"][idx])
                if not (math.isfinite(b_high) and math.isfinite(b_low)):
                    continue

                # 1. Check base tranches on (sym, mkt) — hard stop > BE stop > strict TP1 (+ L2 same-bar BE ambiguity)
                for p in list(base_positions.get(sym, [])):
                    if p["market"] != mkt or b_start < p["entry_ms"]:
                        continue
                    sign = _side_sign(p["side"])
                    side = p["side"]

                    # Hard disaster stop
                    hard_hit = (b_low <= p["hard_stop"]) if sign == 1 else (b_high >= p["hard_stop"])
                    if hard_hit:
                        stop_fill = (
                            (min(b_open, p["hard_stop"]) if sign == 1 else max(b_open, p["hard_stop"]))
                            if math.isfinite(b_open)
                            else p["hard_stop"]
                        )
                        ledger.close(p, 1.0, ev_end_ms, stop_fill, "closed", "hard_stop")
                        remove_base_tranche(sym, p["tranche_id"])
                        cooldown_until[(sym, side)] = ev_end_ms + COOLDOWN_MS
                        continue

                    # BE stop (Overlay D2/D4 after TP1 fills)
                    if p["be_active"] and p["be_px"] is not None:
                        be_px = float(p["be_px"])
                        be_hit = (b_low <= be_px) if sign == 1 else (b_high >= be_px)
                        if be_hit:
                            be_fill = (
                                (min(b_open, be_px) if sign == 1 else max(b_open, be_px))
                                if math.isfinite(b_open)
                                else be_px
                            )
                            ledger.close(p, 1.0, ev_end_ms, be_fill, "closed", "be_stop")
                            remove_base_tranche(sym, p["tranche_id"])
                            overlay_activations += 1
                            continue

                    # Strict fill-through TP1 (Overlay D1-D4, once per tranche)
                    if not p["tp1_filled"] and p["tp1_px"] is not None and config.overlay_d in _TP_MULT_MAP:
                        tp1_px = float(p["tp1_px"])
                        tp_hit = (b_high > tp1_px) if sign == 1 else (b_low < tp1_px)
                        if tp_hit:
                            r_tp, use_be = _TP_MULT_MAP[config.overlay_d]
                            f_net = float(np.clip((1.0 + c_rt / p["r_pct"]) / (1.0 + r_tp), 0.20, 0.60))
                            ledger.close(p, f_net, ev_end_ms, tp1_px, "closed", "tp1_partial")
                            p["tp1_filled"] = True
                            overlay_activations += 1
                            if use_be:
                                be_px = p["entry_open"] * (1.0 + sign * c_rt)
                                p["be_active"] = True
                                p["be_px"] = be_px
                                # L2: conservative adverse same-bar BE ambiguity check
                                same_bar_be = (b_low <= be_px) if sign == 1 else (b_high >= be_px)
                                if same_bar_be:
                                    ledger.close(p, 1.0, ev_end_ms, be_px, "closed", "be_stop_same_bar_ambiguous")
                                    remove_base_tranche(sym, p["tranche_id"])
                                    overlay_activations += 1

                # 2. Check hedge runner on (sym, mkt) — BE hard stop
                hpos = hedge_positions.get(sym)
                if hpos is not None and hpos["market"] == mkt and b_start >= hpos["entry_ms"]:
                    sign_h = _side_sign(hpos["side"])
                    h_hit = (b_low <= hpos["hard_stop"]) if sign_h == 1 else (b_high >= hpos["hard_stop"])
                    if h_hit:
                        stop_fill = (
                            (min(b_open, hpos["hard_stop"]) if sign_h == 1 else max(b_open, hpos["hard_stop"]))
                            if math.isfinite(b_open)
                            else hpos["hard_stop"]
                        )
                        hedge_positions.pop(sym, None)
                        ledger.close(hpos, 1.0, ev_end_ms, stop_fill, "closed", "runner30_be_stop")

    heap: list[int] = sorted(
        {window_start_ms, window_end_ms}
        | set(decisions_by_t.keys())
        | user_marks_set
        | daily_utc_set
    )
    scheduled_set = set(heap)

    def push_time(ts: int) -> None:
        if window_start_ms <= ts <= window_end_ms and ts not in scheduled_set:
            scheduled_set.add(ts)
            heapq.heappush(heap, ts)

    def process_delayed_exits(t: int) -> None:
        nonlocal overlay_activations
        if not pending_delayed_exits:
            return
        remaining: list[tuple[int, str, str, int, str, float]] = []
        due: list[tuple[int, str, str, int, str, float]] = []
        for item in pending_delayed_exits:
            if item[0] <= t:
                due.append(item)
            else:
                remaining.append(item)
        pending_delayed_exits[:] = remaining

        # Group delayed C1 partial_1 exits by (sym, exec_ms) so LIFO applies across all open tranches (L4)
        c1_batches: dict[tuple[str, int], float] = {}
        ovc_partial2_counted: set[tuple[str, int]] = set()
        ovc_exit_counted: set[tuple[str, int]] = set()
        non_c1_due: list[tuple[int, str, str, int, str, float]] = []

        for item in due:
            exec_ms, sym, sleeve, tid, exit_reason, exit_open = item
            if sleeve == "base" and exit_reason == "overlay_c_partial_1":
                c1_batches[(sym, exec_ms)] = exit_open
            else:
                non_c1_due.append(item)

        for (sym, exec_ms), exit_open in sorted(c1_batches.items()):
            if _apply_c1_partial_lifo(sym, exec_ms, exit_open, "delayed_exit_missing_data"):
                overlay_activations += 1

        for exec_ms, sym, sleeve, tid, exit_reason, exit_open in non_c1_due:
            if sleeve == "hedge":
                hp = hedge_positions.get(sym)
                if hp is not None and hp["tranche_id"] == tid:
                    hedge_positions.pop(sym, None)
                    ledger.close(hp, 1.0, exec_ms, exit_open, "delayed_exit_missing_data", exit_reason)
            else:
                lst = base_positions.get(sym, [])
                match = next((p for p in lst if p["tranche_id"] == tid), None)
                if match is not None:
                    if exit_reason == "runner30_transfer_close" and sym not in hedge_positions:
                        _transfer_to_hedge(sym, match, exec_ms, exit_open)
                        remove_base_tranche(sym, tid)
                    else:
                        side = match["side"]
                        ledger.close(match, 1.0, exec_ms, exit_open, "delayed_exit_missing_data", exit_reason)
                        remove_base_tranche(sym, tid)
                        if exit_reason == "soft_stop":
                            _record_soft_stop_lock(sym, side, exec_ms, match)
                        elif exit_reason == "overlay_c_exit":
                            # C1/H1 v1.2: delayed C2/C3 exit sets regime-reset lock
                            ovc_reset_lock.add((sym, side))
                            if (sym, exec_ms) not in ovc_exit_counted:
                                ovc_exit_counted.add((sym, exec_ms))
                                overlay_activations += 1
                        elif exit_reason == "overlay_c_partial_2":
                            # C1/H1 v1.2: delayed C1 second partial sets regime-reset lock
                            ovc_reset_lock.add((sym, side))
                            if (sym, exec_ms) not in ovc_partial2_counted:
                                ovc_partial2_counted.add((sym, exec_ms))
                                overlay_activations += 1

    prev_t = window_start_ms
    while heap:
        t = heapq.heappop(heap)

        # 0. Chronological intrabar 5m scan & Overlay C triggers in (prev_t, t]
        if t > prev_t:
            scan_intrabar_interval(prev_t, t)
            prev_t = t

        # 0b. Execute any delayed exits scheduled at t
        process_delayed_exits(t)

        # 1. 12H bar-close exits, lock resets, and hedge exits at t
        if t in decisions_by_t and not bankrupt:
            for sym, row in decisions_by_t[t]:
                bar_valid = _safe_bool(row.get("bar_valid", False))
                close = _safe_float(row.get("close"))
                atr_14 = _safe_float(row.get("atr_14"))
                base_dir = str(row.get("base_dir", "unavailable"))
                if not bar_valid or close is None or close <= 0.0 or atr_14 is None or atr_14 <= 0.0:
                    continue

                # H3 clears soft-stop lock on base_dir != l_side;
                # C1/H1 v1.3 clears Overlay C regime-reset lock ONLY on true opposite flip (base_dir == _opposite(l_side)).
                for l_side in ("long", "short"):
                    if (sym, l_side) in soft_stop_lock and base_dir != l_side:
                        soft_stop_lock.pop((sym, l_side), None)
                    if (sym, l_side) in ovc_reset_lock and base_dir == _opposite(l_side):
                        ovc_reset_lock.discard((sym, l_side))

                # M5: reset Overlay A gate streak when base_dir leaves side or crowding clears
                if config.overlay_a != "none":
                    ova_avail_bar = _safe_bool(row["ovA_available"])
                    for a_side in ("long", "short"):
                        if base_dir != a_side:
                            ova_gate_streak[(sym, a_side)] = False
                        elif ova_avail_bar and not _safe_bool(row[f"ovA_crowded_unflushed_{a_side}"]):
                            ova_gate_streak[(sym, a_side)] = False

                # M5: reset Overlay B lock episode counter once state leaves CASCADE
                if config.overlay_b != "none":
                    suffix_b = "k25" if config.overlay_b == "lock_k25" else "k20"
                    if str(row[f"ovB_state_{suffix_b}"]) != "CASCADE":
                        ovb_lock_episode_counted[sym] = False

                # 1a. Check open base positions (H4 stage1 short cover, soft trail, trend flip, staged cascade revert)
                tranches = base_positions.get(sym)
                if tranches:
                    ovb_state = str(row["ovB_state_k20"]) if config.overlay_b == "staged_k20" else "NORMAL"
                    stage1_now = _safe_bool(row["ovB_stage1_trigger_k20"]) if config.overlay_b == "staged_k20" else False
                    if config.overlay_b == "staged_k20" and ovb_state == "NORMAL":
                        for p in tranches:
                            p["is_stage_in_range"] = False

                    for p in list(tranches):
                        sign = _side_sign(p["side"])
                        ur = sign * (close - p["entry_open"]) / p["r1_dist"]
                        if ur > p["max_unrealized_r"]:
                            p["max_unrealized_r"] = ur

                        if sign == 1:
                            if close > p["peak_close"]:
                                p["peak_close"] = close
                            p["soft_stop"] = max(p["soft_stop"], p["peak_close"] - p["trail_mult"] * atr_14)
                            soft_breached = close < p["soft_stop"]
                            trend_flipped = base_dir == "short"
                        else:
                            if close < p["trough_close"]:
                                p["trough_close"] = close
                            p["soft_stop"] = min(p["soft_stop"], p["trough_close"] + p["trail_mult"] * atr_14)
                            soft_breached = close > p["soft_stop"]
                            trend_flipped = base_dir == "long"

                        # H4: B2 Stage 1 covers an open SLPS base short first so Stage 1 long can open after settlement
                        stage1_short_cover = (
                            config.overlay_b == "staged_k20"
                            and stage1_now
                            and p["side"] == "short"
                            and config.arm == "spot_long_perp_short"
                        )

                        if p["is_stage_in_range"]:
                            should_close = soft_breached
                            exit_reason = "soft_stop"
                        elif stage1_short_cover:
                            should_close = True
                            exit_reason = "ovB_stage1_short_cover"
                        else:
                            should_close = soft_breached or trend_flipped
                            exit_reason = "soft_stop" if soft_breached else "trend_flip"

                        if not should_close:
                            continue

                        can_transfer_hedge = (
                            config.overlay_d == "runner30"
                            and p["side"] == "short"
                            and p["market"] == "perp"
                            and p["max_unrealized_r"] >= 2.0
                            and sym not in hedge_positions
                        )
                        if can_transfer_hedge:
                            exit_reason = "runner30_transfer_close"

                        closed_now = _queue_or_close_at_ms(sym, p, t, exit_reason)
                        if closed_now:
                            remove_base_tranche(sym, p["tranche_id"])

                # 1b. Check Overlay D5 hedge runner exit
                hpos = hedge_positions.get(sym)
                if hpos is not None and _safe_bool(row["ovD_bull_flip_2bar"]):
                    closed_now = _queue_or_close_at_ms(sym, hpos, t, "runner30_bull_flip")
                    if closed_now:
                        hedge_positions.pop(sym, None)

        # 2. Settle funding for all open perp tranches up to t
        for pos in all_open_tranches():
            ledger.settle_funding(pos, t)

        check_bankruptcy(t)

        # 3. Terminal liquidation at window_end_ms
        if t == window_end_ms and config.charge_terminal_liquidation:
            for sym in sorted(list(base_positions.keys())):
                for p in list(base_positions.pop(sym, [])):
                    bars = bars_map.get((sym, p["market"]), _empty_bars_df())
                    term_close = _latest_completed_close(bars, window_end_ms)
                    if term_close is None:
                        record_skip(sym, "terminal_no_bars", p["model_available_ms"], p["entry_ms"], p["side"], p["market"])
                        continue
                    ledger.close(p, 1.0, window_end_ms, term_close, "terminal_liquidation", "terminal_liquidation")
            for sym in sorted(list(hedge_positions.keys())):
                hp = hedge_positions.pop(sym)
                bars = bars_map.get((sym, hp["market"]), _empty_bars_df())
                term_close = _latest_completed_close(bars, window_end_ms)
                if term_close is None:
                    record_skip(sym, "terminal_no_bars", hp["model_available_ms"], hp["entry_ms"], hp["side"], hp["market"])
                    continue
                ledger.close(hp, 1.0, window_end_ms, term_close, "terminal_liquidation", "terminal_liquidation")
            check_bankruptcy(t)

        # 4. Causal marks at user_marks and daily_utc_marks
        if t in user_marks_set or t in daily_utc_set:
            mark_row = ledger.mark_row(all_open_tranches(), t)
            if t in user_marks_set:
                user_equity_marks.append(mark_row)
            if t in daily_utc_set:
                daily_equity_marks.append(mark_row)

        # 5. Process new entries at t (after exits and funding settled)
        if t < window_end_ms and t in decisions_by_t and not bankrupt:
            raw_eq_t, current_gross, _, _ = ledger.mtm(all_open_tranches(), t)
            equity_t = max(0.0, raw_eq_t)
            requests: list[dict] = []

            for sym, row in decisions_by_t[t]:
                avail_ms = int(row["model_available_ms"])
                bar_valid = _safe_bool(row.get("bar_valid", False))
                is_warmup = _safe_bool(row.get("is_warmup", False))
                if not bar_valid or is_warmup:
                    continue
                cost_hurdle_ok = _safe_bool(row.get("cost_hurdle_ok", False))
                base_dir = str(row.get("base_dir", "unavailable"))
                close = _safe_float(row.get("close"))
                atr_14 = _safe_float(row.get("atr_14"))
                sigma_hat = _safe_float(row.get("sigma_hat"))
                r1_dist = _safe_float(row.get("r1_dist"))

                open_tranches = base_positions.get(sym, [])
                has_open = len(open_tranches) > 0

                side: str | None = None
                stage = 0
                fraction_of_base = 1.0
                soft_stop_override: float | None = None
                hard_stop_override: float | None = None
                is_stage_in_range = False
                is_staged_action = False
                is_add_to_campaign = False
                remaining_budget_cap: float | None = None
                blocked_by_ovb_lock = False

                if config.overlay_b == "staged_k20":
                    ovb_state = str(row["ovB_state_k20"])
                    range_low = _safe_float(row["ovB_range_low_k20"])
                    stage1 = _safe_bool(row["ovB_stage1_trigger_k20"])
                    stage2 = _safe_bool(row["ovB_stage2_trigger_k20"])
                    stage3 = _safe_bool(row["ovB_stage3_trigger_k20"])
                    open_stages = {p["stage"] for p in open_tranches if p["side"] == "long"}
                    open_collat = sum(p["collateral"] for p in open_tranches if p["side"] == "long")

                    # L6: Stage 3 takes precedence over Stage 2 if both fire on the same bar
                    if stage3 and base_dir == "long":
                        if has_open and open_tranches[0]["side"] == "long" and (3 not in open_stages):
                            for p in open_tranches:
                                p["is_stage_in_range"] = False
                            side = "long"
                            stage = 3
                            fraction_of_base = 1.0
                            is_staged_action = True
                            is_add_to_campaign = True
                            remaining_budget_cap = open_collat
                        elif not has_open:
                            side = "long"
                            stage = 0
                            fraction_of_base = 1.0
                        else:
                            log_audit(t, sym, "SIGNAL", "long", "", "stage_3")
                            record_skip(sym, "blocked_already_open", avail_ms, t, "long")
                            continue
                    elif stage1:
                        if has_open:
                            # H4: log explicit skip when stage1 fires while a base long (or unclosed short) is open
                            log_audit(t, sym, "SIGNAL", "long", "", "stage_1")
                            record_skip(sym, "blocked_already_open", avail_ms, t, "long")
                            continue
                        side = "long"
                        stage = 1
                        fraction_of_base = 1.0 / 3.0
                        is_stage_in_range = True
                        is_staged_action = True
                        if range_low is not None and atr_14 is not None and atr_14 > 0.0:
                            soft_stop_override = range_low - 0.5 * atr_14
                            hard_stop_override = range_low - 1.5 * atr_14
                    elif stage2 and has_open and (1 in open_stages) and (2 not in open_stages) and (3 not in open_stages):
                        side = "long"
                        stage = 2
                        fraction_of_base = 1.0 / 3.0
                        is_stage_in_range = True
                        is_staged_action = True
                        is_add_to_campaign = True
                        remaining_budget_cap = open_collat
                        if range_low is not None and atr_14 is not None and atr_14 > 0.0:
                            soft_stop_override = range_low - 0.5 * atr_14
                            hard_stop_override = range_low - 1.5 * atr_14
                    elif not has_open and base_dir == "long" and ovb_state == "CASCADE":
                        side = "long"
                        blocked_by_ovb_lock = True
                    elif not has_open and base_dir in ("long", "short"):
                        if base_dir == "long" and ovb_state == "RANGE_FORMING":
                            continue
                        side = base_dir
                elif config.overlay_b in ("lock_k20", "lock_k25"):
                    if has_open:
                        continue
                    if base_dir not in ("long", "short"):
                        continue
                    suffix = "k20" if config.overlay_b == "lock_k20" else "k25"
                    side = base_dir
                    if base_dir == "long" and _safe_bool(row[f"ovB_long_blocked_{suffix}"]):
                        blocked_by_ovb_lock = True
                else:
                    if has_open:
                        continue
                    if base_dir not in ("long", "short"):
                        continue
                    side = base_dir

                if side is None:
                    continue

                log_audit(t, sym, "SIGNAL", side, "", f"stage_{stage}" if stage else f"base_dir_{side}")

                if not cost_hurdle_ok:
                    record_skip(sym, "cost_hurdle", avail_ms, t, side)
                    continue

                if close is None or close <= 0.0 or atr_14 is None or atr_14 <= 0.0 or sigma_hat is None or sigma_hat <= 0.0 or r1_dist is None or r1_dist <= 0.0:
                    record_skip(sym, "invalid_indicators", avail_ms, t, side)
                    continue

                market, skip_reason = _resolve_market(config.arm, side)
                if skip_reason:
                    record_skip(sym, skip_reason, avail_ms, t, side, market)
                    continue

                if not is_add_to_campaign and t < cooldown_until.get((sym, side), -1):
                    record_skip(sym, "blocked_cooldown", avail_ms, t, side, market)
                    continue

                # C1/H1 v1.2: Overlay C regime-reset lock blocks same-side re-entry until base_dir resets
                if not is_add_to_campaign and (sym, side) in ovc_reset_lock:
                    record_skip(sym, "blocked_ovc_regime_reset", avail_ms, t, side, market)
                    continue

                # H3: soft-stop re-entry anti-churn guard
                clears_soft_lock = False
                if not is_add_to_campaign and (sym, side) in soft_stop_lock:
                    lock = soft_stop_lock[(sym, side)]
                    elapsed_ok = t >= int(lock["exit_ms"]) + COOLDOWN_MS
                    extreme_ok = (close > float(lock["extreme"])) if side == "long" else (close < float(lock["extreme"]))
                    if not (elapsed_ok and extreme_ok):
                        record_skip(sym, "blocked_soft_stop_reentry", avail_ms, t, side, market)
                        continue
                    clears_soft_lock = True

                # M5: Overlay B lock counts once per distinct CASCADE episode when an eligible long signal is blocked
                if blocked_by_ovb_lock:
                    record_skip(sym, "blocked_overlay", avail_ms, t, side, market)
                    if not ovb_lock_episode_counted.get(sym, False):
                        overlay_activations += 1
                        ovb_lock_episode_counted[sym] = True
                    continue

                n_base = _calc_target_notional(equity_t, close, sigma_hat, r1_dist, config)
                if is_add_to_campaign:
                    already = remaining_budget_cap if remaining_budget_cap is not None else 0.0
                    room = max(0.0, n_base - already)
                    target_notional = min((1.0 / 3.0) * n_base, room) if stage == 2 else room
                else:
                    target_notional = n_base * fraction_of_base

                # Medium #2 (v1.2): strict per-asset cap including BOTH base_positions[sym] and hedge_positions[sym]
                existing_sym_gross = 0.0
                for p_ex in base_positions.get(sym, []):
                    mk_px, _, _ = ledger.mark_info(p_ex, t)
                    existing_sym_gross += p_ex["qty"] * mk_px
                hp_ex = hedge_positions.get(sym)
                if hp_ex is not None:
                    mk_px, _, _ = ledger.mark_info(hp_ex, t)
                    existing_sym_gross += hp_ex["qty"] * mk_px
                max_allowed_sym = max(0.0, config.per_asset_cap * equity_t - existing_sym_gross)
                if max_allowed_sym <= 1e-9:
                    record_skip(sym, "per_asset_cap", avail_ms, t, side, market)
                    continue
                target_notional = min(target_notional, max_allowed_sym)

                # M6: fail-closed Overlay A handling + M5 streak-deduplicated activation counting
                ova_haircut_applied = False
                if config.overlay_a != "none":
                    ova_avail = _safe_bool(row["ovA_available"])
                    if not ova_avail or _safe_bool(row[f"ovA_crowded_unflushed_{side}"]):
                        if config.overlay_a == "gate":
                            reason = "blocked_overlay" if ova_avail else "blocked_overlay_unavailable"
                            record_skip(sym, reason, avail_ms, t, side, market)
                            if not ova_gate_streak.get((sym, side), False):
                                overlay_activations += 1
                                ova_gate_streak[(sym, side)] = True
                            continue
                        target_notional *= 0.50
                        ova_haircut_applied = True

                if target_notional <= 1e-9:
                    record_skip(sym, "insufficient_capital", avail_ms, t, side, market)
                    continue

                bars = bars_map.get((sym, market), _empty_bars_df())
                entry_open_raw = _bar_scalar(bars, t, "open") if (not bars.empty and t in bars.index) else np.nan
                if not _valid_price(entry_open_raw):
                    record_skip(sym, "missed_missing_entry", avail_ms, t, side, market)
                    continue

                log_audit(t, sym, "INTENT", side, market, f"stage_{stage}" if stage else "base_entry", 0.0, float(entry_open_raw), target_notional)
                requests.append({
                    "symbol": sym,
                    "side": side,
                    "market": market,
                    "entry_open": float(entry_open_raw),
                    "model_available_ms": avail_ms,
                    "atr_14": atr_14,
                    "r1_dist": r1_dist,
                    "target_notional": target_notional,
                    "stage": stage,
                    "soft_stop_override": soft_stop_override,
                    "hard_stop_override": hard_stop_override,
                    "is_stage_in_range": is_stage_in_range,
                    "is_staged_action": is_staged_action,
                    "is_add_to_campaign": is_add_to_campaign,
                    "ova_haircut_applied": ova_haircut_applied,
                    "clears_soft_lock": clears_soft_lock,
                    "campaign_id": open_tranches[0]["campaign_id"] if is_add_to_campaign and open_tranches else None,
                })

            if requests:
                available_for_new = max(0.0, config.max_gross_leverage * equity_t - current_gross)
                total_req_notional = sum(r["target_notional"] for r in requests)
                total_req_cash = sum(r["target_notional"] * (1.0 + ledger.fee_rate) for r in requests)
                if total_req_notional <= 0.0 or total_req_cash <= 0.0:
                    scale = 0.0
                else:
                    scale = min(1.0, available_for_new / total_req_notional, max(0.0, ledger.cash) / total_req_cash)

                for req in requests:
                    sym = req["symbol"]
                    notional = req["target_notional"] * scale
                    if notional <= 1e-9:
                        record_skip(sym, "insufficient_capital", req["model_available_ms"], t, req["side"], req["market"])
                        continue
                    if req["is_add_to_campaign"] and req["campaign_id"] is not None:
                        camp_id = int(req["campaign_id"])
                    else:
                        camp_id = next_campaign_id
                        next_campaign_id += 1
                        n_base_campaigns += 1
                    open_tranche(
                        sym, req["side"], req["market"], t, req["entry_open"], notional,
                        req["model_available_ms"], req["atr_14"], req["r1_dist"],
                        campaign_id=camp_id,
                        stage=req["stage"],
                        soft_stop_override=req["soft_stop_override"],
                        hard_stop_override=req["hard_stop_override"],
                        is_stage_in_range=req["is_stage_in_range"],
                    )
                    if req["clears_soft_lock"]:
                        soft_stop_lock.pop((sym, req["side"]), None)
                    ova_gate_streak[(sym, req["side"])] = False
                    if req["ova_haircut_applied"]:
                        overlay_activations += 1
                    if req["is_staged_action"]:
                        overlay_activations += 1

    return _build_result(
        ledger, config, all_open_tranches(), window_end_ms, user_equity_marks, daily_equity_marks, skipped,
        audit_log=audit_log, bankrupt=bankrupt, overlay_activations=overlay_activations, n_base_campaigns=n_base_campaigns,
    )


def _causal_vol_terciles(htf_df: pd.DataFrame) -> pd.Series:
    """Assign each row a strictly causal volatility tercile (0, 1, 2) using prior valid sigma_hat values."""
    terciles: list[int | None] = []
    seen: list[float] = []
    for _, row in htf_df.sort_index().iterrows():
        sig = _safe_float(row.get("sigma_hat"))
        valid = _safe_bool(row.get("bar_valid", False)) and sig is not None and sig > 0.0
        if not valid:
            terciles.append(None)
            continue
        assert sig is not None
        if len(seen) < 3:
            terciles.append(1)
        else:
            q33, q67 = np.percentile(seen, [33.333, 66.667])
            if sig <= q33:
                terciles.append(0)
            elif sig <= q67:
                terciles.append(1)
            else:
                terciles.append(2)
        seen.append(sig)
    return pd.Series(terciles, index=htf_df.sort_index().index, dtype="object")


def _extract_base_campaigns(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df is None or trades_df.empty:
        return pd.DataFrame(columns=["campaign_id", "symbol", "side", "entry_ms", "exit_ms", "duration_ms"])
    df = trades_df[trades_df["sleeve"] == "base"]
    if df.empty:
        return pd.DataFrame(columns=["campaign_id", "symbol", "side", "entry_ms", "exit_ms", "duration_ms"])
    grouped = df.groupby("campaign_id", as_index=False).agg(
        symbol=("symbol", "first"),
        side=("side", "first"),
        entry_ms=("entry_ms", "min"),
        exit_ms=("exit_ms", "max"),
    )
    grouped["entry_ms"] = grouped["entry_ms"].astype("int64")
    grouped["exit_ms"] = grouped["exit_ms"].astype("int64")
    grouped["duration_ms"] = np.maximum(STEP_MS, grouped["exit_ms"] - grouped["entry_ms"])
    return grouped.sort_values(["entry_ms", "symbol"]).reset_index(drop=True)


def simulate_matched_random_htf(
    htf_frames: dict[str, pd.DataFrame],
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
    base_trades_df: pd.DataFrame,
    *,
    arm: d_sim.Arm = "spot_long_perp_short",
    seed: int = 42,
    mark_timestamps_ms: list[int] | None = None,
    window_start_ms: int | None = None,
    window_end_ms: int | None = None,
    fee_bps: float = 5.0,
    slippage_bps: float = 5.0,
    initial_capital: float = 100_000.0,
    per_asset_cap: float = 0.50,
    max_gross_leverage: float = 1.00,
    sigma_target: float = 0.35,
    risk_cap_1r: float = 0.025,
    extra_delay_ms: int = 0,
    charge_terminal_liquidation: bool = True,
    allow_eval: bool = False,
) -> dict:
    """Matched random HTF timing null control."""
    config = EPolicyConfig(
        name="matched_random_htf",
        arm=arm,
        initial_capital=initial_capital,
        per_asset_cap=per_asset_cap,
        max_gross_leverage=max_gross_leverage,
        sigma_target=sigma_target,
        risk_cap_1r=risk_cap_1r,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        extra_delay_ms=extra_delay_ms,
        charge_terminal_liquidation=charge_terminal_liquidation,
    )
    bars_map = _prep_bars(bars_5m)
    campaigns = _extract_base_campaigns(base_trades_df)

    mark_list = sorted({int(m) for m in mark_timestamps_ms}) if mark_timestamps_ms is not None else None
    window_start_ms, window_end_ms = _resolve_window(
        window_start_ms,
        window_end_ms,
        ([] if campaigns.empty else [int(campaigns["entry_ms"].min())]) + (mark_list or [])[:1],
        ([] if campaigns.empty else [int(campaigns["exit_ms"].max())]) + (mark_list or [])[-1:],
        allow_eval,
    )

    tercile_by_sym_exec: dict[str, dict[int, int]] = {}
    pool_by_sym: dict[str, list[dict]] = {}
    for sym in sorted(htf_frames.keys()):
        hdf = htf_frames[sym]
        if hdf is None or hdf.empty:
            continue
        t_series = _causal_vol_terciles(hdf)
        t_map: dict[int, int] = {}
        cands: list[dict] = []
        for open_ms_raw, row in hdf.sort_index().iterrows():
            end_ms = int(row["end_ms"])
            avail_ms = int(row["model_available_ms"])
            exec_t = avail_ms + extra_delay_ms
            if exec_t < end_ms + STEP_MS:
                raise ValueError(f"causal violation in htf_frames[{sym!r}]: exec_ms < end_ms + 300_000")
            terc = t_series.loc[open_ms_raw]
            if terc is not None:
                t_map[exec_t] = int(terc)
            if _safe_bool(row.get("is_warmup", False)) or not _safe_bool(row.get("bar_valid", False)):
                continue
            if not (window_start_ms <= exec_t < window_end_ms):
                continue
            close = _safe_float(row.get("close"))
            sigma_hat = _safe_float(row.get("sigma_hat"))
            r1_dist = _safe_float(row.get("r1_dist"))
            if close is None or close <= 0.0 or sigma_hat is None or sigma_hat <= 0.0 or r1_dist is None or r1_dist <= 0.0:
                continue
            cands.append({
                "exec_ms": exec_t,
                "model_available_ms": avail_ms,
                "close": close,
                "sigma_hat": sigma_hat,
                "r1_dist": r1_dist,
                "cost_hurdle_ok": _safe_bool(row.get("cost_hurdle_ok", True)),
                "tercile": int(terc) if terc is not None else 1,
            })
        tercile_by_sym_exec[sym] = t_map
        pool_by_sym[sym] = cands

    rng = np.random.default_rng(seed)
    used_intervals: dict[str, list[tuple[int, int]]] = {sym: [] for sym in htf_frames}
    drawn_entries: list[dict] = []

    def _overlaps(sym: str, s_ms: int, e_ms: int) -> bool:
        for us, ue in used_intervals.get(sym, []):
            if s_ms < ue and e_ms > us:
                return True
        return False

    # Medium #1 (v1.2): longest-hold-first packing per symbol avoids short holds fragmenting long holds
    target_per_sym: dict[str, int] = {}
    drawn_per_sym: dict[str, int] = {}
    campaigns_sorted = campaigns.sort_values(
        ["symbol", "duration_ms", "entry_ms"], ascending=[True, False, True],
    ).reset_index(drop=True)

    for _, crow in campaigns_sorted.iterrows():
        sym = str(crow["symbol"])
        side = str(crow["side"])
        dur_ms = int(crow["duration_ms"])
        orig_entry = int(crow["entry_ms"])
        market, skip_reason = _resolve_market(arm, side)
        if skip_reason:
            continue
        target_per_sym[sym] = target_per_sym.get(sym, 0) + 1
        bars = bars_map.get((sym, market), _empty_bars_df())
        cands = pool_by_sym.get(sym, [])
        if not cands:
            continue
        target_terc = tercile_by_sym_exec.get(sym, {}).get(orig_entry, 1)

        def _eligible(require_terc: bool, require_hurdle: bool) -> list[dict]:
            out = []
            for c in cands:
                ex = c["exec_ms"]
                if require_terc and c["tercile"] != target_terc:
                    continue
                if require_hurdle and not c["cost_hurdle_ok"]:
                    continue
                if bars.empty or ex not in bars.index or not _valid_price(_bar_scalar(bars, ex, "open")):
                    continue
                if _overlaps(sym, ex, min(window_end_ms, ex + dur_ms)):
                    continue
                out.append(c)
            return out

        eligible = _eligible(True, True) or _eligible(True, False) or _eligible(False, True) or _eligible(False, False)
        if not eligible:
            continue

        pick = eligible[int(rng.integers(0, len(eligible)))]
        s_ms = int(pick["exec_ms"])
        e_ms = min(window_end_ms, s_ms + dur_ms)
        used_intervals.setdefault(sym, []).append((s_ms, e_ms))
        drawn_per_sym[sym] = drawn_per_sym.get(sym, 0) + 1
        drawn_entries.append({
            "symbol": sym,
            "side": side,
            "market": market,
            "entry_ms": s_ms,
            "target_exit_ms": e_ms,
            "model_available_ms": int(pick["model_available_ms"]),
            "close": float(pick["close"]),
            "sigma_hat": float(pick["sigma_hat"]),
            "r1_dist": float(pick["r1_dist"]),
        })

    total_target_c = int(sum(target_per_sym.values()))
    random_match_diagnostics = {
        "target_campaigns": total_target_c,
        "drawn_campaigns": int(len(drawn_entries)),
        "drawn_ratio": float(len(drawn_entries) / total_target_c) if total_target_c > 0 else 1.0,
        "per_symbol": {
            sym: {
                "target": int(target_per_sym[sym]),
                "drawn": int(drawn_per_sym.get(sym, 0)),
                "ratio": float(drawn_per_sym.get(sym, 0) / target_per_sym[sym]) if target_per_sym[sym] > 0 else 1.0,
            }
            for sym in sorted(target_per_sym)
        },
    }

    entries_by_t: dict[int, list[dict]] = {}
    for d in drawn_entries:
        entries_by_t.setdefault(d["entry_ms"], []).append(d)
    for ts in entries_by_t:
        entries_by_t[ts].sort(key=lambda r: r["symbol"])

    daily_utc_set = _daily_utc_marks(window_start_ms, window_end_ms)
    user_marks_set = (
        {m for m in mark_list if window_start_ms <= m <= window_end_ms}
        if mark_list is not None
        else (set(daily_utc_set) | {window_end_ms})
    )
    ledger = _Ledger(config, bars_map, funding)
    positions: dict[str, dict] = {}
    skipped: list[dict] = []
    user_equity_marks: list[dict] = []
    daily_equity_marks: list[dict] = []
    bankrupt = False
    next_tid = 1

    heap = sorted(
        {window_start_ms, window_end_ms}
        | set(entries_by_t.keys())
        | {d["target_exit_ms"] for d in drawn_entries}
        | user_marks_set
        | daily_utc_set
    )
    scheduled = set(heap)

    def push(ts: int) -> None:
        if window_start_ms <= ts <= window_end_ms and ts not in scheduled:
            scheduled.add(ts)
            heapq.heappush(heap, ts)

    while heap:
        t = heapq.heappop(heap)
        for sym in sorted(list(positions.keys())):
            pos = positions[sym]
            if pos["actual_exit_ms"] > t:
                continue
            bars = bars_map.get((sym, pos["market"]), _empty_bars_df())
            bar_open = _bar_scalar(bars, t, "open") if (not bars.empty and t in bars.index) else np.nan
            if _valid_price(bar_open):
                positions.pop(sym)
                ledger.close(pos, 1.0, t, float(bar_open), pos["exit_status"], "matched_random_exit")
            elif t < window_end_ms:
                max_wait = max(0, min(DAY_MS, window_end_ms - t))
                d_ms, _, _ = _find_exit_bar(bars, t, max_wait_ms=max_wait)
                if d_ms is not None and d_ms <= window_end_ms:
                    pos["actual_exit_ms"] = int(d_ms)
                    pos["exit_status"] = "delayed_exit_missing_data"
                    push(int(d_ms))
                else:
                    pos["actual_exit_ms"] = window_end_ms + 1

        for sym in sorted(positions):
            ledger.settle_funding(positions[sym], t)

        if not bankrupt:
            eq_chk, _, _, _ = ledger.mtm(list(positions.values()), t)
            if eq_chk <= 0.0:
                bankrupt = True
                for sym in sorted(list(positions.keys())):
                    pos = positions.pop(sym)
                    px, _, _ = ledger.mark_info(pos, t)
                    ledger.close(pos, 1.0, t, px, "bankrupt_liquidation", "bankrupt_liquidation")

        if t == window_end_ms and charge_terminal_liquidation:
            for sym in sorted(list(positions.keys())):
                pos = positions.pop(sym)
                tc = _latest_completed_close(bars_map.get((sym, pos["market"]), _empty_bars_df()), window_end_ms)
                if tc is None:
                    skipped.append({
                        "symbol": sym, "reason": "terminal_no_bars",
                        "model_available_ms": pos["model_available_ms"],
                        "entry_ms": pos["entry_ms"], "direction": pos["side"],
                    })
                    continue
                ledger.close(pos, 1.0, window_end_ms, tc, "terminal_liquidation", "terminal_liquidation")

        if t in user_marks_set or t in daily_utc_set:
            mark_row = ledger.mark_row(list(positions.values()), t)
            if t in user_marks_set:
                user_equity_marks.append(mark_row)
            if t in daily_utc_set:
                daily_equity_marks.append(mark_row)

        if t < window_end_ms and t in entries_by_t and not bankrupt:
            raw_eq_t, current_gross, _, _ = ledger.mtm(list(positions.values()), t)
            eq_t = max(0.0, raw_eq_t)
            reqs = []
            for d in entries_by_t[t]:
                sym = d["symbol"]
                if sym in positions:
                    continue
                bars = bars_map.get((sym, d["market"]), _empty_bars_df())
                e_open = _bar_scalar(bars, t, "open") if (not bars.empty and t in bars.index) else np.nan
                if not _valid_price(e_open):
                    continue
                tn = _calc_target_notional(eq_t, d["close"], d["sigma_hat"], d["r1_dist"], config)
                if tn > 1e-9:
                    reqs.append((d, float(e_open), tn))
            if reqs:
                avail = max(0.0, max_gross_leverage * eq_t - current_gross)
                tot_n = sum(r[2] for r in reqs)
                tot_c = sum(r[2] * (1.0 + ledger.fee_rate) for r in reqs)
                scale = min(1.0, avail / tot_n, max(0.0, ledger.cash) / tot_c) if tot_n > 0 and tot_c > 0 else 0.0
                for d, e_open, tn in reqs:
                    notional = tn * scale
                    if notional <= 1e-9:
                        continue
                    sign = _side_sign(d["side"])
                    entry_px = e_open * (1.0 + sign * ledger.slip)
                    qty = notional / entry_px
                    entry_fee = notional * ledger.fee_rate
                    entry_slip = sign * qty * (entry_px - e_open)
                    ledger.cash -= notional + entry_fee
                    ledger.cum_fees += entry_fee
                    ledger.cum_slippage += entry_slip
                    positions[d["symbol"]] = {
                        "tranche_id": next_tid,
                        "campaign_id": next_tid,
                        "sleeve": "base",
                        "symbol": d["symbol"],
                        "side": d["side"],
                        "market": d["market"],
                        "qty": qty,
                        "entry_open": e_open,
                        "entry_px": entry_px,
                        "entry_ms": t,
                        "actual_exit_ms": d["target_exit_ms"],
                        "exit_status": "closed",
                        "collateral": notional,
                        "entry_fee": entry_fee,
                        "entry_slippage": entry_slip,
                        "accrued_funding": 0.0,
                        "missing_funding_slots": 0,
                        "missing_funding_marks": 0,
                        "n_spot_fallback_funding_marks": 0,
                        "last_funding_ms": t,
                        "model_available_ms": d["model_available_ms"],
                    }
                    next_tid += 1

    result = _build_result(
        ledger, config, list(positions.values()), window_end_ms, user_equity_marks, daily_equity_marks, skipped,
        audit_log=[], bankrupt=bankrupt, overlay_activations=0, n_base_campaigns=len(drawn_entries),
    )
    result["summary"]["random_match_diagnostics"] = random_match_diagnostics
    return result


def _count_ovc_triggers_by_sym_side(
    trades_df: pd.DataFrame,
    mode: str,
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int]]:
    """Count distinct campaign-level Overlay C first-triggers (and second-triggers for tighten) per (symbol, side)."""
    if trades_df is None or trades_df.empty or "exit_reason" not in trades_df.columns:
        return {}, {}
    id_col = "campaign_id" if "campaign_id" in trades_df.columns else ("tranche_id" if "tranche_id" in trades_df.columns else "exit_ms")

    def count(reason: str) -> dict[tuple[str, str], int]:
        hits = trades_df[trades_df["exit_reason"] == reason].drop_duplicates(subset=["symbol", "side", id_col])
        return {(str(sym), str(side)): int(n) for (sym, side), n in hits.groupby(["symbol", "side"]).size().items()}

    if mode == "tighten":
        return count("overlay_c_partial_1"), count("overlay_c_partial_2")
    return count("overlay_c_exit"), {}


def _grid_30m_avail_for_exec_window(
    exec_start: int,
    exec_end: int,
    extra_delay_ms: int,
) -> list[int]:
    """Return sorted 30m-grid model_available_ms slots whose exec_ms = avail + extra_delay_ms lies in [exec_start, exec_end)."""
    # Slots sit 5m past each half hour (open_ms + 30m + 5m).
    first = ((exec_start - extra_delay_ms - STEP_MS + HALF_HOUR_MS - 1) // HALF_HOUR_MS) * HALF_HOUR_MS + STEP_MS
    return list(range(first, exec_end - extra_delay_ms, HALF_HOUR_MS))


def _fmt_bucket_counts(counts: dict[tuple[str, str], int]) -> dict[str, int]:
    return {f"{s}:{d}": int(v) for (s, d), v in sorted(counts.items())}


def _build_placebo_trigger_frames(
    trig: dict[str, dict[int, str]],
) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for sym in sorted(trig.keys()):
        sym_map = trig[sym]
        if not sym_map:
            continue
        rows = []
        for avail_ms in sorted(sym_map.keys()):
            opp = sym_map[avail_ms]
            rows.append({
                "model_available_ms": int(avail_ms),
                "open_ms": int(avail_ms) - STEP_MS - HALF_HOUR_MS,
                "end_ms": int(avail_ms) - STEP_MS,
                "direction": opp,
                "votes": 2,
                "two_plus": True,
                "flow_group": opp,
                "positioning": "neutral",
                "cross": opp,
                "is_two_plus": True,
                "is_flow_cross": True,
            })
        df = pd.DataFrame(rows).set_index("model_available_ms")
        df.index = df.index.astype("int64")
        df.index.name = "model_available_ms"
        frames[sym] = df[_OVC_COLS]
    return frames


def simulate_overlay_c_random_placebo(
    htf_frames: dict[str, pd.DataFrame],
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
    base_config: EPolicyConfig,
    target_ovc_trades_df: pd.DataFrame,
    *,
    mode: Literal["tighten", "exit", "flowcross"] = "tighten",
    seed: int = 42,
    mark_timestamps_ms: list[int] | None = None,
    window_start_ms: int | None = None,
    window_end_ms: int | None = None,
    allow_eval: bool = False,
) -> dict:
    """Iterative self-consistent top-up random Overlay C placebo control (Registry v1.3 §4.3).

    Runs on the placebo's OWN trajectory respecting ``extra_delay_ms``, topping up
    random eligible 30m triggers on fresh / tightened campaigns until per-bucket
    matched activation counts reach the target (max 25 iterations), selecting the
    best iteration purely by ``(matched, -overshoot)`` without inspecting returns.
    """
    mode_map: dict[str, OverlayC] = {
        "tighten": "tighten_twoplus",
        "exit": "exit_twoplus",
        "flowcross": "exit_flowcross",
    }
    if mode not in mode_map:
        raise ValueError(f"invalid mode: {mode!r}; expected one of {sorted(mode_map)}")
    ovc_variant = mode_map[mode]

    k1_target, k2_target = _count_ovc_triggers_by_sym_side(target_ovc_trades_df, mode)
    all_keys = sorted(set(k1_target.keys()) | set(k2_target.keys()))
    target_counts = {k: k1_target.get(k, 0) + k2_target.get(k, 0) for k in all_keys}
    total_target = int(sum(target_counts.values()))

    placebo_cfg = replace(
        base_config,
        name=f"{base_config.name}__ovc_placebo_{mode}",
        overlay_c=ovc_variant,
    )

    trig: dict[str, dict[int, str]] = {}
    rng = np.random.default_rng(seed)
    nudged_campaigns: set[tuple[str, str, int]] = set()
    ovc_reasons = {"overlay_c_exit", "overlay_c_partial_1", "overlay_c_partial_2"}
    extra_delay = int(base_config.extra_delay_ms)

    best_score: tuple[int, int] | None = None
    best_res: dict | None = None
    best_a1: dict[tuple[str, str], int] = {}
    best_a2: dict[tuple[str, str], int] = {}
    best_iter = 0
    max_iters = 25

    def draw(pool: list[list[int]], need: int, sym: str, opp: str) -> int:
        """Add one random trigger slot from each of up to `need` campaigns and return how many were added."""
        take = min(need, len(pool))
        if take > 0:
            for idx in sorted(int(i) for i in rng.choice(len(pool), size=take, replace=False)):
                slots = pool[idx]
                trig.setdefault(sym, {})[int(slots[int(rng.integers(0, len(slots)))])] = opp
        return take

    for it in range(1, max_iters + 1):
        frames = _build_placebo_trigger_frames(trig)
        r = simulate_candidate_e(
            htf_frames, bars_5m, funding, placebo_cfg,
            overlay_c_triggers=frames,
            mark_timestamps_ms=mark_timestamps_ms,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            allow_eval=allow_eval,
        )
        a1, a2 = _count_ovc_triggers_by_sym_side(r["trades"], mode)
        matched = int(
            sum(min(a1.get(k, 0), v) for k, v in k1_target.items())
            + sum(min(a2.get(k, 0), v) for k, v in k2_target.items())
        )
        raw_achieved = int(sum(a1.values()) + sum(a2.values()))
        overshoot = max(0, raw_achieved - matched)
        score = (matched, -overshoot)

        if best_score is None or score > best_score:
            best_score = score
            best_res = r
            best_a1 = dict(a1)
            best_a2 = dict(a2)
            best_iter = it

        if matched >= total_target:
            break

        if window_end_ms is not None:
            w_end = int(window_end_ms)
        elif not r["equity_daily_utc"].empty:
            w_end = int(r["equity_daily_utc"].index.max())
        elif not r["trades"].empty:
            w_end = int(r["trades"]["exit_ms"].max())
        else:
            break

        tr_df = r["trades"]
        base_tr = tr_df[tr_df["sleeve"] == "base"] if (not tr_df.empty and "sleeve" in tr_df.columns) else tr_df
        if base_tr.empty:
            break

        fresh_long: dict[tuple[str, str], list[list[int]]] = {}
        fresh_short: dict[tuple[str, str], list[list[int]]] = {}
        second_pool: dict[tuple[str, str], list[list[int]]] = {}
        nudge_cands: dict[tuple[str, str], list[tuple[int, int, list[int]]]] = {}

        for (sym_raw, side_raw, cid_raw), cgrp in base_tr.groupby(["symbol", "side", "campaign_id"]):
            key = (str(sym_raw), str(side_raw))
            if key not in k1_target and key not in k2_target:
                continue
            reasons = set(cgrp["exit_reason"].astype(str))
            c_entry = int(cgrp["entry_ms"].min())
            c_exit = min(int(cgrp["exit_ms"].max()), w_end)
            if not (reasons & ovc_reasons):
                slots_all = _grid_30m_avail_for_exec_window(c_entry + TWELVE_H_MS, c_exit, extra_delay)
                if not slots_all:
                    continue
                slots_s2_ready = _grid_30m_avail_for_exec_window(c_entry + TWELVE_H_MS, c_exit - COOLDOWN_MS, extra_delay)
                if slots_s2_ready:
                    fresh_long.setdefault(key, []).append(slots_s2_ready)
                else:
                    fresh_short.setdefault(key, []).append(slots_all)
            elif mode == "tighten" and ("overlay_c_partial_1" in reasons) and ("overlay_c_partial_2" not in reasons):
                p1_rows = cgrp[cgrp["exit_reason"] == "overlay_c_partial_1"]
                rem_rows = cgrp[cgrp["exit_reason"] != "overlay_c_partial_1"]
                if p1_rows.empty or rem_rows.empty:
                    continue
                p1_exec = int(p1_rows["exit_ms"].min())
                final_exit = min(int(rem_rows["exit_ms"].max()), w_end)
                s2_slots = _grid_30m_avail_for_exec_window(p1_exec + COOLDOWN_MS, final_exit, extra_delay)
                if s2_slots:
                    second_pool.setdefault(key, []).append(s2_slots)
                else:
                    cid_key = (key[0], key[1], int(cid_raw))
                    if cid_key not in nudged_campaigns:
                        earlier = _grid_30m_avail_for_exec_window(c_entry + TWELVE_H_MS, final_exit - COOLDOWN_MS, extra_delay)
                        if earlier:
                            nudge_cands.setdefault(key, []).append((int(cid_raw), p1_exec, earlier))

        added = 0
        for key in all_keys:
            sym, side = key
            opp = _opposite(side)
            need1 = max(0, k1_target.get(key, 0) - a1.get(key, 0))
            need2 = max(0, k2_target.get(key, 0) - a2.get(key, 0)) if mode == "tighten" else 0

            if need1 > 0:
                pool_l = fresh_long.get(key, [])
                pool_s = fresh_short.get(key, [])
                if mode == "tighten" and need2 > 0:
                    taken = draw(pool_l, need1, sym, opp)
                    added += taken + draw(pool_s, need1 - taken, sym, opp)
                else:
                    added += draw(pool_l + pool_s, need1, sym, opp)

            if need2 > 0:
                added += draw(second_pool.get(key, []), need2, sym, opp)

        # Feasibility nudge ONLY when added == 0 and tighten mode still lacks >= 24H-separated partial_2 window
        if added == 0 and mode == "tighten":
            for key in all_keys:
                sym, side = key
                need2 = max(0, k2_target.get(key, 0) - a2.get(key, 0))
                if need2 <= 0:
                    continue
                cands = nudge_cands.get(key, [])
                if not cands:
                    continue
                sym_trigs = trig.get(sym, {})
                opp = _opposite(side)
                take_n = min(need2, len(cands))
                n_idxs = rng.choice(len(cands), size=take_n, replace=False)
                for ni in sorted(int(i) for i in n_idxs):
                    cid_i, p1_exec, earlier = cands[ni]
                    # Locate old trigger timestamp matching p1_exec (exact or nearest delayed bar <= DAY_MS prior)
                    old_key = None
                    expected_avail = p1_exec - extra_delay
                    if expected_avail in sym_trigs:
                        old_key = expected_avail
                    else:
                        nearby = [
                            ts_k for ts_k in sym_trigs
                            if ts_k <= expected_avail and (expected_avail - ts_k) <= DAY_MS and sym_trigs[ts_k] == opp
                        ]
                        if nearby:
                            old_key = max(nearby)
                    if old_key is not None:
                        del sym_trigs[old_key]
                    new_avail = int(earlier[int(rng.integers(0, len(earlier)))])
                    sym_trigs[new_avail] = opp
                    nudged_campaigns.add((sym, side, cid_i))
                    added += 1

        if added == 0:
            break

    assert best_res is not None and best_score is not None
    best_matched, best_overshoot = best_score[0], -best_score[1]
    all_a_keys = sorted(set(best_a1.keys()) | set(best_a2.keys()))
    achieved_counts = {k: best_a1.get(k, 0) + best_a2.get(k, 0) for k in all_a_keys}
    best_res["summary"]["placebo_match_diagnostics"] = {
        "target_counts": _fmt_bucket_counts(target_counts),
        "achieved_counts": _fmt_bucket_counts(achieved_counts),
        "target_counts_1": _fmt_bucket_counts(k1_target),
        "achieved_counts_1": _fmt_bucket_counts(best_a1),
        "target_counts_2": _fmt_bucket_counts(k2_target),
        "achieved_counts_2": _fmt_bucket_counts(best_a2),
        "total_target": total_target,
        "total_matched": best_matched,
        "total_achieved": best_matched + best_overshoot,
        "overshoot": best_overshoot,
        "achieved_ratio": float(best_matched / total_target) if total_target > 0 else 1.0,
        "iterations": int(best_iter),
    }
    return best_res
