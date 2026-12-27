"""Candidate D frozen development study orchestrator."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import tempfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import d_bars, d_sim, d_spy, d_stats, d_votes
from .d_archive import ROOT, digest, now_ms, sync_directory

DEV_EVAL_CUTOFF_DATE = date(2024, 1, 1)
WARMUP_SLOTS = 2880
INITIAL_CAPITAL = 100_000.0
FIVE_MIN_MS = 300_000
HALF_HOUR_MS = 1_800_000

ARMS: tuple[d_sim.Arm, ...] = ("long_spot", "spot_long_perp_short", "perp_both")
LEDGERS: tuple[str, ...] = ("single_only", "two_plus", "any_signal")
HORIZONS: tuple[tuple[str, int], ...] = (
    ("6h", 6 * 3_600_000),
    ("24h", 24 * 3_600_000),
    ("72h", 72 * 3_600_000),
)
EVENT_BUCKETS: tuple[str, ...] = ("single", "pair", "triple", "two_plus", "any_signal")
INDIVIDUAL_TAGS: tuple[str, ...] = ("flow", "absorption", "buildup", "release", "sequence", "cross")
GROUP_COMBOS: dict[str, tuple[str, ...]] = {
    "flow_group_only": ("flow_group",),
    "positioning_only": ("positioning",),
    "cross_only": ("cross",),
    "flow_group+positioning": ("flow_group", "positioning"),
    "flow_group+cross": ("flow_group", "cross"),
    "positioning+cross": ("positioning", "cross"),
    "triple": ("flow_group", "positioning", "cross"),
}
DROP_GROUPS: tuple[str, ...] = ("flow_group", "positioning", "cross")
CORE_DSR_POLICIES: tuple[str, ...] = (
    "single_only__long_spot",
    "two_plus__long_spot",
    "any_signal__long_spot",
    "single_only__spot_long_perp_short",
    "two_plus__spot_long_perp_short",
    "any_signal__spot_long_perp_short",
)


def _finite_or_none(val: object) -> float | None:
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        num = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        num = float(obj)
        return num if math.isfinite(num) else None
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    return obj


def _ledger_mask(events_df: pd.DataFrame, ledger: str) -> pd.Series:
    is_event = events_df["event"].astype(bool) & events_df["direction"].isin(["long", "short"])
    if ledger == "single_only":
        return is_event & (events_df["bucket"] == "single")
    if ledger == "two_plus":
        two_plus = (
            events_df["two_plus"].astype(bool)
            if "two_plus" in events_df.columns
            else (events_df["votes"].astype(int) >= 2)
        )
        return is_event & two_plus
    if ledger == "any_signal":
        return is_event & (events_df["votes"].astype(int) >= 1)
    raise ValueError(f"unknown ledger: {ledger!r}")


def _build_bars_30m_by_symbol(
    events_df: pd.DataFrame,
    bars_5m: dict[tuple[str, str], pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Causally aggregate 5m perp bars into 30m bars aligned to events_df timestamps."""
    symbols = sorted(events_df["symbol"].astype(str).unique())
    out: dict[str, pd.DataFrame] = {}

    for sym in symbols:
        sym_opens = sorted({int(x) for x in events_df.loc[events_df["symbol"] == sym, "open_ms"].tolist()})
        perp = bars_5m.get((sym, "perp"))
        slot_to_bars: dict[int, list[dict]] = {}

        if perp is not None and not perp.empty:
            idx_vals = perp.index.to_numpy(dtype=np.int64)
            end_vals = perp["end_ms"].to_numpy(dtype=np.int64)
            o_vals = perp["open"].to_numpy(dtype=np.float64)
            h_vals = perp["high"].to_numpy(dtype=np.float64)
            l_vals = perp["low"].to_numpy(dtype=np.float64)
            c_vals = perp["close"].to_numpy(dtype=np.float64)
            v_vals = perp["volume"].to_numpy(dtype=np.float64)
            tb_vals = perp["taker_buy"].to_numpy(dtype=np.float64)

            for i in range(len(idx_vals)):
                ev_i = int(idx_vals[i])
                slot = (ev_i // HALF_HOUR_MS) * HALF_HOUR_MS
                slot_to_bars.setdefault(slot, []).append({
                    "event_ms": ev_i,
                    "end_ms": int(end_vals[i]),
                    "open": float(o_vals[i]),
                    "high": float(h_vals[i]),
                    "low": float(l_vals[i]),
                    "close": float(c_vals[i]),
                    "volume": float(v_vals[i]),
                    "taker_buy": float(tb_vals[i]),
                })

        rows_30m: list[dict] = []
        for open_i in sym_opens:
            agg = d_bars.aggregate(slot_to_bars.get(open_i, []), open_i)
            if agg is not None:
                rows_30m.append({
                    "open_ms": open_i,
                    "end_ms": int(agg["end_ms"]),
                    "open": float(agg["open"]),
                    "high": float(agg["high"]),
                    "low": float(agg["low"]),
                    "close": float(agg["close"]),
                    "volume": float(agg["volume"]),
                    "taker_buy": float(agg["taker_buy"]),
                    "delta": float(agg["delta"]),
                })
            else:
                rows_30m.append({
                    "open_ms": open_i,
                    "end_ms": open_i + HALF_HOUR_MS,
                    "open": np.nan,
                    "high": np.nan,
                    "low": np.nan,
                    "close": np.nan,
                    "volume": np.nan,
                    "taker_buy": np.nan,
                    "delta": np.nan,
                })

        out[sym] = pd.DataFrame(rows_30m)
    return out


def _normalize_spy_active(
    spy_rows: list[dict],
    start: date,
    end: date,
    first_eligible_open_ms: int,
) -> tuple[list[dict], np.ndarray]:
    if not spy_rows:
        raise ValueError("spy_rows must be non-empty")
    if "event_ms" not in spy_rows[0] or "tr_index" not in spy_rows[0]:
        spy_norm = d_spy.build_spy_total_return(spy_rows)
    else:
        spy_norm = sorted(spy_rows, key=lambda r: int(r["event_ms"]))

    start_s = start.isoformat()
    end_s = end.isoformat()
    spy_active = [
        r for r in spy_norm
        if start_s <= str(r["date"]) <= end_s and int(r["event_ms"]) >= first_eligible_open_ms
    ]
    if len(spy_active) < 2:
        raise ValueError("need at least 2 active SPY sessions after warmup")

    tr0 = float(spy_active[0]["tr_index"])
    if not math.isfinite(tr0) or tr0 <= 0.0:
        raise ValueError("invalid initial SPY tr_index")
    spy_equity = np.array(
        [INITIAL_CAPITAL * (float(r["tr_index"]) / tr0) for r in spy_active],
        dtype=np.float64,
    )
    return spy_active, spy_equity


def _summarize_event_slice(df: pd.DataFrame) -> dict[str, Any]:
    n_total = int(len(df))
    if n_total == 0:
        return {
            "n_total": 0,
            "n_filled": 0,
            "n_missed": 0,
            "n_skipped": 0,
            "n_missing_funding": 0,
            "n_stale_funding_mark": 0,
            "n_unclosed_missing_exit": 0,
            "total_missing_funding_slots": 0,
            "total_missing_marks": 0,
            "mean_gross_ret": None,
            "mean_net_ret": None,
            "median_net_ret": None,
            "win_rate": None,
            "payoff_ratio": None,
            "mean_mae": None,
            "mean_mfe": None,
            "mean_fee_cost": None,
            "mean_slippage_cost": None,
            "mean_funding_ret": None,
        }

    is_skipped = df["status"] == "skipped_arm"
    is_filled = df["status"].isin(["ok", "delayed_exit_missing_data"]) & np.isfinite(df["net_ret"])
    n_filled = int(is_filled.sum())
    n_skipped = int(is_skipped.sum())
    n_missed = int(n_total - n_filled - n_skipped)
    n_missing_funding = int((df["status"] == "missing_funding").sum())
    n_stale_funding_mark = int((df["status"] == "stale_funding_mark").sum())
    n_unclosed_missing_exit = int((df["status"] == "unclosed_missing_exit").sum())
    total_missing_funding_slots = (
        int(pd.to_numeric(df["missing_funding_slots"], errors="coerce").fillna(0).sum())
        if "missing_funding_slots" in df.columns
        else 0
    )
    total_missing_marks = (
        int(pd.to_numeric(df["missing_marks"], errors="coerce").fillna(0).sum())
        if "missing_marks" in df.columns
        else 0
    )

    if n_filled == 0:
        return {
            "n_total": n_total,
            "n_filled": 0,
            "n_missed": n_missed,
            "n_skipped": n_skipped,
            "n_missing_funding": n_missing_funding,
            "n_stale_funding_mark": n_stale_funding_mark,
            "n_unclosed_missing_exit": n_unclosed_missing_exit,
            "total_missing_funding_slots": total_missing_funding_slots,
            "total_missing_marks": total_missing_marks,
            "mean_gross_ret": None,
            "mean_net_ret": None,
            "median_net_ret": None,
            "win_rate": None,
            "payoff_ratio": None,
            "mean_mae": None,
            "mean_mfe": None,
            "mean_fee_cost": None,
            "mean_slippage_cost": None,
            "mean_funding_ret": None,
        }

    filled = df[is_filled]
    net = filled["net_ret"].astype(float)
    wins = net[net > 0.0]
    losses = net[net < 0.0]
    payoff_ratio: float | None = None
    if len(wins) > 0 and len(losses) > 0:
        avg_loss = float(abs(losses.mean()))
        if avg_loss > 0.0:
            payoff_ratio = _finite_or_none(float(wins.mean()) / avg_loss)

    return {
        "n_total": n_total,
        "n_filled": n_filled,
        "n_missed": n_missed,
        "n_skipped": n_skipped,
        "n_missing_funding": n_missing_funding,
        "n_stale_funding_mark": n_stale_funding_mark,
        "n_unclosed_missing_exit": n_unclosed_missing_exit,
        "total_missing_funding_slots": total_missing_funding_slots,
        "total_missing_marks": total_missing_marks,
        "mean_gross_ret": _finite_or_none(filled["gross_ret"].mean()),
        "mean_net_ret": _finite_or_none(net.mean()),
        "median_net_ret": _finite_or_none(net.median()),
        "win_rate": _finite_or_none((net > 0.0).mean()),
        "payoff_ratio": payoff_ratio,
        "mean_mae": _finite_or_none(filled["mae"].mean()),
        "mean_mfe": _finite_or_none(filled["mfe"].mean()),
        "mean_fee_cost": _finite_or_none(filled["fee_cost"].mean()),
        "mean_slippage_cost": _finite_or_none(filled["slippage_cost"].mean()),
        "mean_funding_ret": _finite_or_none(filled["funding_ret"].mean()),
    }


def _combo_series(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(dtype="object", index=df.index)

    def _row_combo(row: pd.Series) -> str | None:
        direction = row.get("direction")
        if direction not in ("long", "short"):
            return None
        active = tuple(g for g in ("flow_group", "positioning", "cross") if row.get(g) == direction)
        for name, combo in GROUP_COMBOS.items():
            if active == combo:
                return name
        return None

    return df.apply(_row_combo, axis=1)


def _build_tag_events(events_df: pd.DataFrame, tag: str) -> pd.DataFrame:
    """Build single-tag causal state-transition events using d_votes.decide & transition."""
    if tag not in events_df.columns or events_df.empty:
        return pd.DataFrame(columns=events_df.columns)

    df = events_df.sort_values(["symbol", "open_ms"]).reset_index(drop=True)
    valid_vals = d_votes.VALID

    directions: list[str] = []
    votes_list: list[int] = []
    buckets: list[str] = []
    events_flag: list[bool] = []
    two_plus_flag: list[bool] = []

    prev_by_sym: dict[str, dict | None] = {}
    for sym, val_raw in zip(df["symbol"].astype(str), df[tag].astype(str), strict=True):
        val = val_raw if val_raw in valid_vals else "unavailable"
        dec = d_votes.decide(val, "neutral", "neutral", "neutral")
        is_ev = d_votes.transition(prev_by_sym.get(sym), dec)
        prev_by_sym[sym] = dec
        directions.append(str(dec["direction"]))
        votes_list.append(int(dec["votes"]))
        buckets.append(str(dec["bucket"]))
        events_flag.append(bool(is_ev))
        two_plus_flag.append(False)

    out = df.copy()
    out["direction"] = directions
    out["votes"] = votes_list
    out["bucket"] = buckets
    out["event"] = events_flag
    out["two_plus"] = two_plus_flag
    return out


def _run_event_study_section(
    events_df: pd.DataFrame,
    active_events_df: pd.DataFrame,
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
    window_start_ms: int,
    window_end_ms: int,
) -> dict[str, Any]:
    horizons_ms = tuple(h for _, h in HORIZONS)
    tag_active_frames: dict[str, pd.DataFrame] = {}
    for tag in INDIVIDUAL_TAGS:
        tag_df = _build_tag_events(events_df, tag)
        if not tag_df.empty:
            tag_df = tag_df[
                (tag_df["model_available_ms"] >= window_start_ms)
                & (tag_df["model_available_ms"] <= window_end_ms)
                & tag_df["event"].astype(bool)
            ].copy()
        tag_active_frames[tag] = tag_df

    out: dict[str, Any] = {}
    for arm in ARMS:
        cfg = d_sim.SimConfig(arm=arm)
        ev_df = d_sim.evaluate_events(
            active_events_df, bars_5m, funding, cfg, horizons_ms=horizons_ms, only_triggers=True,
        )
        if not ev_df.empty:
            ev_df = ev_df.copy()
            ev_df["_combo"] = _combo_series(ev_df)

        tag_evals: dict[str, pd.DataFrame] = {
            tag: d_sim.evaluate_events(
                tdf, bars_5m, funding, cfg, horizons_ms=horizons_ms, only_triggers=True,
            )
            for tag, tdf in tag_active_frames.items()
        }

        arm_out: dict[str, Any] = {}
        for label, h_ms in HORIZONS:
            h_df = ev_df[ev_df["horizon_ms"] == h_ms] if not ev_df.empty else ev_df

            by_bucket: dict[str, Any] = {}
            for b in EVENT_BUCKETS:
                if h_df.empty:
                    sub = h_df
                elif b == "any_signal":
                    sub = h_df[h_df["bucket"].isin(["single", "pair", "triple"])]
                elif b == "two_plus":
                    sub = h_df[h_df["bucket"].isin(["pair", "triple"])]
                else:
                    sub = h_df[h_df["bucket"] == b]
                by_bucket[b] = _summarize_event_slice(sub)

            by_tag: dict[str, Any] = {}
            for tag in INDIVIDUAL_TAGS:
                t_eval = tag_evals[tag]
                t_h = t_eval[t_eval["horizon_ms"] == h_ms] if not t_eval.empty else t_eval
                by_tag[tag] = _summarize_event_slice(t_h)

            by_group_combo: dict[str, Any] = {}
            for combo_name in GROUP_COMBOS:
                sub = h_df[h_df["_combo"] == combo_name] if not h_df.empty else h_df
                by_group_combo[combo_name] = _summarize_event_slice(sub)

            arm_out[label] = {
                "by_bucket": by_bucket,
                "by_tag": by_tag,
                "by_group_combo": by_group_combo,
            }
        out[arm] = arm_out
    return out


def _run_delayed_confirmation_section(
    active_events_df: pd.DataFrame,
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in ("long_spot", "spot_long_perp_short"):
        cfg = d_sim.SimConfig(arm=arm, hold_ms=24 * 3_600_000)
        dc = d_sim.evaluate_delayed_confirmation(
            active_events_df, bars_5m, funding, cfg, max_wait_bars=4,
        )
        n_singles = int(len(dc))
        if n_singles == 0:
            out[arm] = {
                "n_singles": 0,
                "n_confirmed": 0,
                "confirm_rate": None,
                "mean_imm_net_ret": None,
                "mean_wait_net_ret": None,
                "mean_wait_policy_net_ret": None,
                "mean_wait_conditional_net_ret": None,
                "mean_diff_wait_minus_imm": None,
                "mean_diff_policy_wait_minus_imm": None,
                "mean_diff_cond_wait_minus_imm": None,
                "mean_wait_bars_when_confirmed": None,
            }
            continue

        confirmed_mask = dc["confirmed"].astype(bool)
        n_confirmed = int(confirmed_mask.sum())
        imm_finite = dc.loc[np.isfinite(dc["imm_net_ret"]), "imm_net_ret"]
        exec_mask = dc["imm_status"] != "skipped_arm"
        wait_policy_finite = dc.loc[exec_mask & np.isfinite(dc["wait_policy_net_ret"]), "wait_policy_net_ret"]
        wait_cond_finite = dc.loc[exec_mask & np.isfinite(dc["wait_conditional_net_ret"]), "wait_conditional_net_ret"]
        diff_policy_finite = dc.loc[exec_mask & np.isfinite(dc["diff_policy_wait_minus_imm"]), "diff_policy_wait_minus_imm"]
        diff_cond_finite = dc.loc[exec_mask & np.isfinite(dc["diff_cond_wait_minus_imm"]), "diff_cond_wait_minus_imm"]
        wait_bars_conf = pd.to_numeric(dc.loc[confirmed_mask, "wait_bars"], errors="coerce").dropna()

        mean_wait_policy = _finite_or_none(wait_policy_finite.mean()) if not wait_policy_finite.empty else None
        mean_wait_cond = _finite_or_none(wait_cond_finite.mean()) if not wait_cond_finite.empty else None
        mean_diff_policy = _finite_or_none(diff_policy_finite.mean()) if not diff_policy_finite.empty else None
        mean_diff_cond = _finite_or_none(diff_cond_finite.mean()) if not diff_cond_finite.empty else None

        out[arm] = {
            "n_singles": n_singles,
            "n_confirmed": n_confirmed,
            "confirm_rate": _finite_or_none(n_confirmed / n_singles),
            "mean_imm_net_ret": _finite_or_none(imm_finite.mean()) if not imm_finite.empty else None,
            "mean_wait_net_ret": mean_wait_policy,
            "mean_wait_policy_net_ret": mean_wait_policy,
            "mean_wait_conditional_net_ret": mean_wait_cond,
            "mean_diff_wait_minus_imm": mean_diff_policy,
            "mean_diff_policy_wait_minus_imm": mean_diff_policy,
            "mean_diff_cond_wait_minus_imm": mean_diff_cond,
            "mean_wait_bars_when_confirmed": (
                _finite_or_none(wait_bars_conf.mean()) if not wait_bars_conf.empty else None
            ),
        }
    return out


def _run_symmetric_barrier_section(
    active_events_df: pd.DataFrame,
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    bucket_lookup = active_events_df[["symbol", "open_ms", "bucket"]].drop_duplicates(
        subset=["symbol", "open_ms"], keep="first"
    )
    out: dict[str, Any] = {}
    for arm in ("spot_long_perp_short", "long_spot"):
        cfg = d_sim.SimConfig(arm=arm, hold_ms=24 * 3_600_000)
        bar_df = d_sim.evaluate_symmetric_barrier(
            active_events_df, bars_5m, funding, cfg, barrier_pct=0.015, max_hold_ms=24 * 3_600_000,
        )
        if not bar_df.empty:
            bar_df = bar_df.merge(bucket_lookup, on=["symbol", "open_ms"], how="left")

        arm_buckets: dict[str, Any] = {}
        for b in ("single", "two_plus", "any_signal"):
            if bar_df.empty:
                sub = bar_df
            elif b == "any_signal":
                sub = bar_df[bar_df["bucket"].isin(["single", "pair", "triple"])]
            elif b == "two_plus":
                sub = bar_df[bar_df["bucket"].isin(["pair", "triple"])]
            else:
                sub = bar_df[bar_df["bucket"] == "single"]

            n_total = int(len(sub))
            if n_total == 0:
                arm_buckets[b] = {
                    "n_total": 0,
                    "n_target": 0,
                    "n_stop": 0,
                    "n_ambiguous": 0,
                    "n_timeout": 0,
                    "n_missing_funding": 0,
                    "total_missing_bar_gaps": 0,
                    "win_rate_of_resolved": None,
                    "win_rate_of_filled": None,
                    "mean_net_ret": None,
                }
                continue

            n_target = int((sub["outcome"] == "target").sum())
            n_stop = int((sub["outcome"] == "stop").sum())
            n_ambiguous = int((sub["outcome"] == "ambiguous").sum())
            n_timeout = int((sub["outcome"] == "timeout").sum())
            n_missing_funding = int((sub["status"] == "missing_funding").sum())
            total_missing_bar_gaps = (
                int(pd.to_numeric(sub["missing_bar_gaps"], errors="coerce").fillna(0).sum())
                if "missing_bar_gaps" in sub.columns
                else 0
            )
            n_resolved = n_target + n_stop + n_ambiguous
            filled = sub[sub["status"].isin(["ok", "delayed_exit_missing_data"]) & np.isfinite(sub["net_ret"])]

            arm_buckets[b] = {
                "n_total": n_total,
                "n_target": n_target,
                "n_stop": n_stop,
                "n_ambiguous": n_ambiguous,
                "n_timeout": n_timeout,
                "n_missing_funding": n_missing_funding,
                "total_missing_bar_gaps": total_missing_bar_gaps,
                "win_rate_of_resolved": _finite_or_none(n_target / n_resolved) if n_resolved > 0 else None,
                "win_rate_of_filled": _finite_or_none((filled["net_ret"] > 0.0).mean()) if not filled.empty else None,
                "mean_net_ret": _finite_or_none(filled["net_ret"].mean()) if not filled.empty else None,
            }
        out[arm] = arm_buckets
    return out


def _short_leg_attribution(trades_df: pd.DataFrame) -> dict[str, Any]:
    if trades_df is None or trades_df.empty:
        return {
            "n_long_trades": 0,
            "long_net_pnl": 0.0,
            "n_short_trades": 0,
            "short_net_pnl": 0.0,
            "short_funding_usd": 0.0,
        }
    longs = trades_df[trades_df["side"] == "long"]
    shorts = trades_df[trades_df["side"] == "short"]
    return {
        "n_long_trades": int(len(longs)),
        "long_net_pnl": float(longs["net_pnl"].sum()) if not longs.empty else 0.0,
        "n_short_trades": int(len(shorts)),
        "short_net_pnl": float(shorts["net_pnl"].sum()) if not shorts.empty else 0.0,
        "short_funding_usd": float(shorts["funding_usd"].sum()) if not shorts.empty else 0.0,
    }


def _summarize_portfolio(
    sim_res: dict[str, Any],
    spy_equity: np.ndarray,
    mark_timestamps_ms: list[int],
    *,
    arm: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    eq_df = sim_res["equity_marked"]
    eq_arr = eq_df["equity"].to_numpy(dtype=np.float64)
    exp_arr = (eq_df["gross_exposure"] / eq_df["equity"]).to_numpy(dtype=np.float64)
    summary = sim_res["summary"]
    metrics = d_stats.portfolio_metrics(
        eq_arr,
        timestamps_ms=np.asarray(mark_timestamps_ms, dtype=np.int64),
        spy_equity=spy_equity,
        spy_timestamps_ms=mark_timestamps_ms,
        trades_df=sim_res["trades"],
        periods_per_year=252.0,
        exposure_series=exp_arr,
        total_fees_usd=summary["total_fees_usd"],
        total_slippage_usd=summary["total_slippage_usd"],
        total_funding_usd=summary["total_funding_usd"],
        turnover=summary["turnover"],
    )
    metrics["n_skipped"] = int(summary["n_skipped"])
    metrics["n_open_at_end"] = int(summary["n_open_at_end"])
    metrics["max_gross_exposure"] = float(summary["max_gross_exposure"])
    metrics["avg_gross_exposure"] = float(summary["avg_gross_exposure"])
    metrics["total_missing_funding_slots"] = int(summary.get("total_missing_funding_slots", 0))
    metrics["total_missing_funding_marks"] = int(summary.get("total_missing_funding_marks", 0))
    metrics["stale_mark_count"] = int(summary.get("stale_mark_count", 0))
    metrics["max_mark_age_ms"] = int(summary.get("max_mark_age_ms", 0))
    metrics["bankrupt"] = bool(summary.get("bankrupt", False))
    if "entry_delay_ms" in summary:
        metrics["entry_delay_ms"] = {str(k): int(v) for k, v in summary["entry_delay_ms"].items()}
    if "stale_terminal_mark" in summary:
        metrics["stale_terminal_mark"] = bool(summary["stale_terminal_mark"])
    if arm == "spot_long_perp_short":
        metrics["short_leg_attribution"] = _short_leg_attribution(sim_res["trades"])
    if extra:
        metrics.update(extra)
    return metrics


def _matched_random_targets(
    events_df: pd.DataFrame,
    target_mask: pd.Series,
    bars_30m_by_symbol: dict[str, pd.DataFrame],
    window_start_ms: int,
    window_end_ms: int,
    *,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run sample_matched_random_events restricted cleanly to [window_start_ms, window_end_ms)."""
    n_requested = int(target_mask.sum())
    if n_requested == 0:
        empty_df = d_stats.sample_matched_random_events(
            events_df,
            target_mask,
            bars_30m_by_symbol,
            min_gap_ms=24 * 3_600_000,
            allow_replacement=False,
            seed=seed,
        )
        return empty_df, {
            "n_targets_requested": 0,
            "n_targets_sampled": 0,
            "match_diagnostics": dict(empty_df.attrs.get("match_diagnostics", {})),
        }

    # Keep full bar history for vol tercile calculation, but block outside-window rows from the candidate pool.
    pool_df = events_df.copy()
    in_win = (pool_df["model_available_ms"] >= window_start_ms) & (pool_df["model_available_ms"] < window_end_ms)
    if "bucket" in pool_df.columns:
        pool_df.loc[~in_win, "bucket"] = "unavailable"
    else:
        pool_df.loc[~in_win, "direction"] = "unavailable"

    # Guard against target bars lacking causal_vol_tercile (e.g., short synthetic windows or outage bars).
    vol_frames = []
    for sym, bars in bars_30m_by_symbol.items():
        vf = d_stats._causal_vol_tercile_frame(bars)
        vf["symbol"] = str(sym)
        vol_frames.append(vf)
    vol_all = pd.concat(vol_frames, ignore_index=True)
    merged = pool_df[["symbol", "open_ms"]].merge(vol_all, on=["symbol", "open_ms"], how="left")
    vol_valid = pd.Series(
        merged["causal_vol_tercile"].fillna(-1).astype("int64").to_numpy() >= 0,
        index=pool_df.index,
    )
    eff_mask = target_mask & in_win & vol_valid
    n_sampled = int(eff_mask.sum())
    if n_sampled == 0:
        empty_df = d_stats.sample_matched_random_events(
            pool_df,
            eff_mask,
            bars_30m_by_symbol,
            min_gap_ms=24 * 3_600_000,
            allow_replacement=False,
            seed=seed,
        )
        return empty_df, {
            "n_targets_requested": n_requested,
            "n_targets_sampled": 0,
            "reason": "no_targets_with_valid_causal_vol_tercile",
            "match_diagnostics": dict(empty_df.attrs.get("match_diagnostics", {})),
        }

    sampled = d_stats.sample_matched_random_events(
        pool_df,
        eff_mask,
        bars_30m_by_symbol,
        min_gap_ms=24 * 3_600_000,
        allow_replacement=False,
        seed=seed,
    )
    match_diagnostics = dict(sampled.attrs.get("match_diagnostics", {}))
    return sampled, {
        "n_targets_requested": n_requested,
        "n_targets_sampled": int(len(sampled)),
        "match_diagnostics": match_diagnostics,
    }


def _bootstrap_comparison(
    equity_a: np.ndarray,
    equity_b: np.ndarray,
    *,
    n_trades_a: int,
    n_trades_b: int | None = None,
    block_len: int,
    n_boot: int,
    periods_per_year: float,
    seed: int,
) -> dict[str, Any]:
    if len(equity_a) < 3 or len(equity_b) < 3 or len(equity_a) != len(equity_b):
        return {
            "status": "inconclusive",
            "reason": "insufficient_observations",
            "ann_log_diff": None,
            "ann_log_diff_ci": [None, None],
            "total_log_diff": None,
            "total_log_diff_ci": [None, None],
            "wealth_ratio": None,
            "wealth_ratio_ci": [None, None],
            "total_return_gap_pp": None,
            "se_ann_log_diff": None,
            "p_value_two_sided": None,
            "p_value_greater": None,
            "n_obs": max(0, min(len(equity_a), len(equity_b)) - 1),
            "block_len": int(block_len),
            "n_boot": int(n_boot),
        }

    log_a = np.diff(np.log(equity_a))
    log_b = np.diff(np.log(equity_b))
    res = d_stats.paired_block_bootstrap(
        log_a, log_b, block_len=block_len, n_boot=n_boot, periods_per_year=periods_per_year, seed=seed,
    )
    if n_trades_a == 0 or (n_trades_b is not None and n_trades_b == 0):
        # Never claim statistical significance for a zero-trade policy.
        return {
            **res,
            "status": "inconclusive",
            "reason": "zero_trades",
            "ann_log_diff_ci": [None, None],
            "total_log_diff_ci": [None, None],
            "wealth_ratio_ci": [None, None],
            "se_ann_log_diff": None,
            "p_value_two_sided": None,
            "p_value_greater": None,
        }
    return res


def _is_non_degenerate_col(arr: np.ndarray, n_splits: int = 8) -> bool:
    if len(arr) < 2 or float(np.std(arr, ddof=1)) < 1e-12:
        return False
    if len(arr) >= n_splits * 5:
        block_size = len(arr) // n_splits
        trimmed = arr[: block_size * n_splits]
        if float(np.std(trimmed, ddof=1)) < 1e-12:
            return False
    return True


def run_study(
    events_df: pd.DataFrame,
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
    spy_rows: list[dict],
    *,
    start: date,
    end: date,
    bars_30m_by_symbol: dict[str, pd.DataFrame] | None = None,
    allow_eval: bool = False,
    seed: int = 42,
    n_boot: int = 5000,
    block_len: int = 10,
) -> dict:
    """Run Candidate D's frozen development study and return results + data frames."""
    if start > end:
        raise ValueError("start must be <= end")
    if not allow_eval and end >= DEV_EVAL_CUTOFF_DATE:
        raise ValueError("only development dates through 2023 permitted without allow_eval")
    if events_df is None or events_df.empty:
        raise ValueError("events_df must be non-empty")
    if n_boot < 1 or block_len < 1:
        raise ValueError("n_boot and block_len must be >= 1")

    ev = events_df.copy()
    if "two_plus" not in ev.columns:
        ev["two_plus"] = ev["votes"].astype(int) >= 2
    if "model_available_ms" not in ev.columns:
        ev["model_available_ms"] = ev["end_ms"].astype("int64") + FIVE_MIN_MS

    if bars_30m_by_symbol is None:
        bars_30m = _build_bars_30m_by_symbol(ev, bars_5m)
    else:
        bars_30m = bars_30m_by_symbol

    max_slots = int(ev.groupby("symbol")["open_ms"].nunique().max())
    if max_slots > WARMUP_SLOTS:
        first_eligible_open_ms = int(
            datetime.combine(start + timedelta(days=60), datetime.min.time(), UTC).timestamp()
        ) * 1000
    else:
        first_eligible_open_ms = int(ev["open_ms"].min())

    spy_active, spy_equity = _normalize_spy_active(spy_rows, start, end, first_eligible_open_ms)
    window_start_ms = int(spy_active[0]["event_ms"])
    window_end_ms = int(spy_active[-1]["event_ms"])
    mark_timestamps_ms = [int(r["event_ms"]) for r in spy_active]
    mark_dates = [str(r["date"]) for r in spy_active]

    active_time_mask = (ev["model_available_ms"] >= window_start_ms) & (ev["model_available_ms"] < window_end_ms)
    active_events_df = ev[(ev["model_available_ms"] >= window_start_ms) & (ev["model_available_ms"] <= window_end_ms)].copy()

    # 1. Decision accounting
    reason_counts_by_symbol: dict[str, dict[str, int]] = {}
    if "reason" in active_events_df.columns and not active_events_df.empty:
        for sym, grp in active_events_df.groupby("symbol", sort=True):
            reason_counts_by_symbol[str(sym)] = {
                str(k): int(v) for k, v in grp["reason"].value_counts(dropna=False).items()
            }
    episodes = d_stats.decluster_episodes(active_events_df, horizon_ms=24 * 3_600_000, min_episodes=100)
    decision_accounting = {
        "n_total_rows": int(len(ev)),
        "n_active_rows": int(len(active_events_df)),
        "reason_counts_by_symbol": reason_counts_by_symbol,
        "episodes": episodes,
    }

    # 2. Event study
    event_study = _run_event_study_section(
        ev, active_events_df, bars_5m, funding, window_start_ms, window_end_ms,
    )

    # 3. Delayed confirmation & symmetric barrier
    delayed_confirmation = _run_delayed_confirmation_section(active_events_df, bars_5m, funding)
    symmetric_barrier = _run_symmetric_barrier_section(active_events_df, bars_5m, funding)

    # 4. Portfolios & controls
    portfolios: dict[str, Any] = {}
    sim_results: dict[str, dict[str, Any]] = {}
    trial_columns: list[str] = []

    def run_sim(name: str, frame: pd.DataFrame, mask: pd.Series, cfg: d_sim.SimConfig, *, is_trial: bool, extra: dict | None = None) -> None:
        if not isinstance(mask, pd.Series) or not mask.index.equals(frame.index):
            raise ValueError(f"signal_mask for {name!r} must have exact index equality with events_df.index")
        res = d_sim.simulate_portfolio(
            frame,
            bars_5m,
            funding,
            cfg,
            signal_mask=mask,
            mark_timestamps_ms=mark_timestamps_ms,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
        )
        sim_results[name] = res
        portfolios[name] = _summarize_portfolio(res, spy_equity, mark_timestamps_ms, arm=cfg.arm, extra=extra)
        if is_trial:
            trial_columns.append(name)

    # 9 base policies
    for arm in ARMS:
        cfg = d_sim.SimConfig(initial_capital=INITIAL_CAPITAL, arm=arm)
        for ledger in LEDGERS:
            mask = _ledger_mask(ev, ledger) & active_time_mask
            run_sim(f"{ledger}__{arm}", ev, mask, cfg, is_trial=True)

    # 9 stress policies on spot_long_perp_short
    stress_specs = (
        ("friction_2x", {"fee_bps": 10.0, "slippage_bps": 10.0}),
        ("delay_5m", {"extra_delay_ms": 300_000}),
        ("delay_30m", {"extra_delay_ms": 1_800_000}),
    )
    for stress_name, kwargs in stress_specs:
        cfg = d_sim.SimConfig(initial_capital=INITIAL_CAPITAL, arm="spot_long_perp_short", **kwargs)
        for ledger in LEDGERS:
            mask = _ledger_mask(ev, ledger) & active_time_mask
            run_sim(f"{ledger}__spot_long_perp_short__{stress_name}", ev, mask, cfg, is_trial=True)

    # LOGO controls on spot_long_perp_short (any_signal and two_plus)
    slps_cfg = d_sim.SimConfig(initial_capital=INITIAL_CAPITAL, arm="spot_long_perp_short")
    for drop_grp in DROP_GROUPS:
        logo_df = d_stats.build_leave_one_group_out_events(ev, drop_grp)
        logo_active = (logo_df["model_available_ms"] >= window_start_ms) & (logo_df["model_available_ms"] < window_end_ms)
        for mask_name in ("any_signal", "two_plus"):
            logo_mask = _ledger_mask(logo_df, mask_name) & logo_active
            run_sim(f"logo_drop_{drop_grp}_slps__{mask_name}", logo_df, logo_mask, slps_cfg, is_trial=True)

    # Prespecified controls
    spy_metrics = d_stats.portfolio_metrics(
        spy_equity,
        timestamps_ms=np.asarray(mark_timestamps_ms, dtype=np.int64),
        spy_equity=spy_equity,
        spy_timestamps_ms=mark_timestamps_ms,
        periods_per_year=252.0,
        exposure_series=np.ones(len(spy_equity), dtype=np.float64),
    )
    portfolios["spy_buy_hold"] = spy_metrics

    passive_res = d_sim.simulate_passive_btc_eth(
        bars_5m, INITIAL_CAPITAL, mark_timestamps_ms, window_start_ms, window_end_ms,
        fee_bps=5.0, slippage_bps=5.0, charge_terminal_liquidation=True,
    )
    sim_results["passive_btc_eth"] = passive_res
    portfolios["passive_btc_eth"] = _summarize_portfolio(passive_res, spy_equity, mark_timestamps_ms)

    price_only_df = d_stats.build_price_only_events(bars_30m)
    if not price_only_df.empty:
        po_active = (
            (price_only_df["model_available_ms"] >= window_start_ms)
            & (price_only_df["model_available_ms"] < window_end_ms)
        )
        po_mask = price_only_df["event"].astype(bool) & price_only_df["direction"].isin(["long", "short"]) & po_active
    else:
        po_mask = pd.Series(False, index=price_only_df.index, dtype=bool)
    run_sim(
        "price_only_spot_long_perp_short",
        price_only_df,
        po_mask,
        d_sim.SimConfig(initial_capital=INITIAL_CAPITAL, arm="spot_long_perp_short"),
        is_trial=False,
    )
    run_sim(
        "price_only_long_spot",
        price_only_df,
        po_mask,
        d_sim.SimConfig(initial_capital=INITIAL_CAPITAL, arm="long_spot"),
        is_trial=False,
    )

    for rand_name, ledger in (("matched_random_single_slps", "single_only"), ("matched_random_two_plus_slps", "two_plus")):
        raw_target_mask = _ledger_mask(ev, ledger) & active_time_mask
        # Match to realized executed strategy trades (not blocked repeats) so exposure & trade count align.
        strat_trades = sim_results[f"{ledger}__spot_long_perp_short"]["trades"]
        if not strat_trades.empty:
            exec_keys = set(
                zip(
                    strat_trades["symbol"].astype(str),
                    strat_trades["entry_ms"].astype("int64"),
                    strict=True,
                )
            )
            realized_mask = pd.Series(
                [
                    (str(s), int(m)) in exec_keys
                    for s, m in zip(ev["symbol"], ev["model_available_ms"], strict=True)
                ],
                index=ev.index,
                dtype=bool,
            )
            target_mask = raw_target_mask & realized_mask
        else:
            target_mask = pd.Series(False, index=ev.index, dtype=bool)
        rand_df, rand_meta = _matched_random_targets(
            ev, target_mask, bars_30m, window_start_ms, window_end_ms, seed=seed,
        )
        rand_meta["n_raw_strategy_triggers"] = int(raw_target_mask.sum())
        rand_meta["n_realized_strategy_trades"] = int(len(strat_trades))
        rand_mask = (
            rand_df["event"].astype(bool) & rand_df["direction"].isin(["long", "short"])
            if not rand_df.empty
            else pd.Series(False, index=rand_df.index, dtype=bool)
        )
        run_sim(rand_name, rand_df, rand_mask, slps_cfg, is_trial=False, extra=rand_meta)

    # 5. Equity curves & returns matrix
    eq_data: dict[str, Any] = {"date": mark_dates, "spy_buy_hold": spy_equity}
    ret_data: dict[str, Any] = {"date": mark_dates[1:], "spy_buy_hold": spy_equity[1:] / spy_equity[:-1] - 1.0}
    for name, res in sim_results.items():
        eq_vals = res["equity_marked"]["equity"].to_numpy(dtype=np.float64)
        eq_data[name] = eq_vals
        ret_data[name] = eq_vals[1:] / eq_vals[:-1] - 1.0

    equity_curves_df = pd.DataFrame(eq_data, index=pd.Index(mark_timestamps_ms, dtype="int64", name="timestamp_ms"))
    returns_matrix_df = pd.DataFrame(ret_data, index=pd.Index(mark_timestamps_ms[1:], dtype="int64", name="timestamp_ms"))

    # 6. Comparisons & multiplicity
    vs_spy: dict[str, Any] = {}
    primary_vs_spy_names = [f"{ledger}__{arm}" for arm in ARMS for ledger in LEDGERS]
    control_vs_spy_names = [
        "passive_btc_eth",
        "price_only_spot_long_perp_short",
        "price_only_long_spot",
        "matched_random_single_slps",
        "matched_random_two_plus_slps",
        *[f"logo_drop_{g}_slps__{m}" for g in DROP_GROUPS for m in ("any_signal", "two_plus")],
    ]
    for pname in [*primary_vs_spy_names, *control_vs_spy_names]:
        eq_p = eq_data[pname]
        n_tr = int(portfolios[pname]["n_trades"])
        vs_spy[pname] = _bootstrap_comparison(
            eq_p, spy_equity, n_trades_a=n_tr, block_len=block_len, n_boot=n_boot,
            periods_per_year=252.0, seed=seed,
        )

    two_plus_vs_single_nyse: dict[str, Any] = {}
    two_plus_vs_single_daily_utc: dict[str, Any] = {}
    for arm in ARMS:
        tp_name = f"two_plus__{arm}"
        sg_name = f"single_only__{arm}"
        n_tp = int(portfolios[tp_name]["n_trades"])
        n_sg = int(portfolios[sg_name]["n_trades"])
        two_plus_vs_single_nyse[arm] = _bootstrap_comparison(
            eq_data[tp_name], eq_data[sg_name], n_trades_a=n_tp, n_trades_b=n_sg,
            block_len=block_len, n_boot=n_boot, periods_per_year=252.0, seed=seed,
        )

        tp_daily_df = sim_results[tp_name]["equity_daily_utc"]["equity"]
        sg_daily_df = sim_results[sg_name]["equity_daily_utc"]["equity"]
        common_idx = tp_daily_df.index.intersection(sg_daily_df.index)
        tp_daily = tp_daily_df.loc[common_idx].to_numpy(dtype=np.float64)
        sg_daily = sg_daily_df.loc[common_idx].to_numpy(dtype=np.float64)
        two_plus_vs_single_daily_utc[arm] = _bootstrap_comparison(
            tp_daily, sg_daily, n_trades_a=n_tp, n_trades_b=n_sg,
            block_len=block_len, n_boot=n_boot, periods_per_year=365.0, seed=seed,
        )

    def _adjust(pvals: dict[str, float | None]) -> dict[str, dict[str, float | None]]:
        return d_stats.adjust_pvalues(pvals, family_size=len(pvals))

    multiplicity = {
        "vs_spy_primary_two_sided": _adjust(
            {k: vs_spy[k]["p_value_two_sided"] for k in primary_vs_spy_names}
        ),
        "vs_spy_primary_greater": _adjust(
            {k: vs_spy[k]["p_value_greater"] for k in primary_vs_spy_names}
        ),
        "two_plus_vs_single_nyse_two_sided": _adjust(
            {arm: two_plus_vs_single_nyse[arm]["p_value_two_sided"] for arm in ARMS}
        ),
        "two_plus_vs_single_nyse_greater": _adjust(
            {arm: two_plus_vs_single_nyse[arm]["p_value_greater"] for arm in ARMS}
        ),
        "two_plus_vs_single_daily_utc_two_sided": _adjust(
            {arm: two_plus_vs_single_daily_utc[arm]["p_value_two_sided"] for arm in ARMS}
        ),
        "two_plus_vs_single_daily_utc_greater": _adjust(
            {arm: two_plus_vs_single_daily_utc[arm]["p_value_greater"] for arm in ARMS}
        ),
    }

    # 7. Overfitting gates: CSCV PBO & DSR
    n_trials = len(trial_columns)
    used_columns: list[str] = []
    dropped_zero_variance_columns: list[str] = []
    for col in trial_columns:
        arr = returns_matrix_df[col].to_numpy(dtype=np.float64)
        if _is_non_degenerate_col(arr, n_splits=8):
            used_columns.append(col)
        else:
            dropped_zero_variance_columns.append(col)

    if len(used_columns) >= 2:
        mat_nondeg = returns_matrix_df[used_columns].to_numpy(dtype=np.float64)
        cscv_sharpe = d_stats.compute_cscv_pbo(mat_nondeg, n_splits=8, objective="sharpe")
        cscv_log_growth = d_stats.compute_cscv_pbo(mat_nondeg, n_splits=8, objective="log_growth")
    else:
        reason = "fewer_than_2_non_degenerate_strategies"
        cscv_sharpe = {
            "status": "inconclusive",
            "reason": reason,
            "n_strategies": len(used_columns),
            "n_duplicate_cols_dropped": 0,
            "n_tail_rows_dropped": 0,
            "n_is_ties": 0,
        }
        cscv_log_growth = {
            "status": "inconclusive",
            "reason": reason,
            "n_strategies": len(used_columns),
            "n_duplicate_cols_dropped": 0,
            "n_tail_rows_dropped": 0,
            "n_is_ties": 0,
        }

    two_plus_used = [c for c in used_columns if "two_plus" in c]
    if len(two_plus_used) >= 2:
        mat_tp = returns_matrix_df[two_plus_used].to_numpy(dtype=np.float64)
        cscv_two_plus_sharpe = d_stats.compute_cscv_pbo(mat_tp, n_splits=8, objective="sharpe")
        cscv_two_plus_log_growth = d_stats.compute_cscv_pbo(mat_tp, n_splits=8, objective="log_growth")
    else:
        cscv_two_plus_sharpe = {
            "status": "inconclusive",
            "reason": "zero_variance_or_insufficient_two_plus_strategies",
            "n_strategies": len(two_plus_used),
            "n_duplicate_cols_dropped": 0,
            "n_tail_rows_dropped": 0,
            "n_is_ties": 0,
        }
        cscv_two_plus_log_growth = {
            "status": "inconclusive",
            "reason": "zero_variance_or_insufficient_two_plus_strategies",
            "n_strategies": len(two_plus_used),
            "n_duplicate_cols_dropped": 0,
            "n_tail_rows_dropped": 0,
            "n_is_ties": 0,
        }

    # Per-bar Sharpes across all M tested strategy trials for DSR dispersion
    trial_sharpes: list[float] = []
    for col in trial_columns:
        r = returns_matrix_df[col].to_numpy(dtype=np.float64)
        if len(r) >= 2:
            sd = float(np.std(r, ddof=1))
            trial_sharpes.append(float(np.mean(r) / sd) if sd >= 1e-12 else 0.0)
        else:
            trial_sharpes.append(0.0)

    dsr_out: dict[str, Any] = {}
    for pname in CORE_DSR_POLICIES:
        r = returns_matrix_df[pname].to_numpy(dtype=np.float64)
        dsr_out[pname] = d_stats.compute_dsr(
            r,
            trial_sharpes=trial_sharpes,
            trial_sharpes_annualized=False,
            n_trials=n_trials,
            periods_per_year=252.0,
            sensitivity_trials=100,
        )

    overfitting = {
        "n_trials": n_trials,
        "n_total_evaluated": int(len(portfolios)),
        "trial_columns": trial_columns,
        "excluded_control_columns": [k for k in portfolios if k not in trial_columns],
        "n_obs_nyse": int(len(returns_matrix_df)),
        "used_columns_cscv": used_columns,
        "dropped_zero_variance_columns": dropped_zero_variance_columns,
        "cscv_pbo": {
            "sharpe": cscv_sharpe,
            "log_growth": cscv_log_growth,
        },
        "cscv_pbo_two_plus": {
            "sharpe": cscv_two_plus_sharpe,
            "log_growth": cscv_two_plus_log_growth,
        },
        "trial_sharpes_per_bar": dict(zip(trial_columns, trial_sharpes, strict=True)),
        "dsr": dsr_out,
    }

    result = _json_safe({
        "window": {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "active_start_date": spy_active[0]["date"],
            "active_end_date": spy_active[-1]["date"],
            "first_eligible_open_ms": first_eligible_open_ms,
            "window_start_ms": window_start_ms,
            "window_end_ms": window_end_ms,
            "n_spy_sessions": len(spy_active),
        },
        "decision_accounting": decision_accounting,
        "event_study": event_study,
        "delayed_confirmation": delayed_confirmation,
        "symmetric_barrier": symmetric_barrier,
        "portfolios": portfolios,
        "comparisons": {
            "vs_spy": vs_spy,
            "two_plus_vs_single": two_plus_vs_single_nyse,
            "two_plus_vs_single_daily_utc": two_plus_vs_single_daily_utc,
            "multiplicity": multiplicity,
        },
        "overfitting": overfitting,
    })
    result["_frames"] = {
        "returns_matrix_df": returns_matrix_df,
        "equity_curves_df": equity_curves_df,
    }
    return result


def _code_hashes() -> dict[str, str]:
    pkg_dir = Path(__file__).resolve().parent
    files = [
        pkg_dir / "d_bars.py",
        pkg_dir / "d_events.py",
        pkg_dir / "d_funding.py",
        pkg_dir / "d_votes.py",
        pkg_dir / "d_spy.py",
        pkg_dir / "d_sim.py",
        pkg_dir / "d_stats.py",
        pkg_dir / "d_study.py",
        Path(__file__).resolve().parents[2] / "docs" / "candidate_d_dev_registry.md",
    ]
    return {p.name: digest(p.read_bytes()) for p in files}


def _load_event_run(run_dir: Path, allow_eval: bool) -> tuple[dict, pd.DataFrame]:
    """Return an event run's manifest and its checksum-verified events."""
    event_manifest = json.loads((run_dir / "manifest.json").read_text())

    if not allow_eval and date.fromisoformat(event_manifest["end"]) >= DEV_EVAL_CUTOFF_DATE:
        raise ValueError("only development dates through 2023 permitted without allow_eval")

    events_path = run_dir / "events.parquet"
    if "output_hash" not in event_manifest or not event_manifest["output_hash"]:
        raise ValueError(f"event manifest missing mandatory output_hash in {run_dir}")
    if digest(events_path.read_bytes()) != event_manifest["output_hash"]:
        raise ValueError(f"events.parquet checksum mismatch in {run_dir}")
    return event_manifest, pd.read_parquet(events_path)


def _publish_study(target: Path, study: dict, frames: dict[str, pd.DataFrame], manifest: dict) -> None:
    """Write a study's results, curves and manifest to a staging folder, then rename it to `target`."""
    if target.exists():
        if not target.is_dir() or any(target.iterdir()):
            raise FileExistsError(target)
        target.rmdir()
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp)
        results_path = stage / "study_results.json"
        returns_path = stage / "returns_matrix.csv"
        equity_path = stage / "equity_curves.csv"
        manifest_path = stage / "manifest.json"

        results_path.write_text(json.dumps(study, indent=2, sort_keys=True, allow_nan=False))
        frames["returns_matrix_df"].to_csv(returns_path, index=True)
        frames["equity_curves_df"].to_csv(equity_path, index=True)

        outputs_hashes = {
            "study_results.json": digest(results_path.read_bytes()),
            "returns_matrix.csv": digest(returns_path.read_bytes()),
            "equity_curves.csv": digest(equity_path.read_bytes()),
        }
        manifest = _json_safe({
            **manifest,
            "runtime": {
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "numpy": np.__version__,
            },
            "outputs": outputs_hashes,
        })
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))

        for path in stage.iterdir():
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
        sync_directory(stage)
        os.rename(stage, target)
        sync_directory(target.parent)


def run_and_save(
    root: Path,
    event_run_dir: Path,
    *,
    out_dir: Path | None = None,
    spy_cutoff_ms: int | None = None,
    allow_eval: bool = False,
    n_boot: int = 5000,
    block_len: int = 10,
    seed: int = 42,
) -> Path:
    """Load pinned inputs for an event run, execute run_study, and write outputs atomically."""
    root_path = Path(root)
    run_dir = Path(event_run_dir)
    event_manifest, events_df = _load_event_run(run_dir, allow_eval)
    start = date.fromisoformat(event_manifest["start"])
    end = date.fromisoformat(event_manifest["end"])
    archive_cutoff_ms = int(event_manifest["archive_cutoff_ms"])

    bars_5m, funding, market_meta = d_sim.load_market_data(
        root_path, start, end, archive_cutoff_ms, allow_eval=allow_eval,
    )
    spy_cutoff = now_ms() if spy_cutoff_ms is None else spy_cutoff_ms
    spy_rows, spy_prov = d_spy.load_spy(
        root_path, start, end, spy_cutoff, allow_eval=allow_eval,
    )

    study = run_study(
        events_df,
        bars_5m,
        funding,
        spy_rows,
        start=start,
        end=end,
        allow_eval=allow_eval,
        seed=seed,
        n_boot=n_boot,
        block_len=block_len,
    )
    frames = study.pop("_frames")
    target = Path(out_dir) if out_dir is not None else (root_path / "studies" / f"{start}-{end}-{now_ms()}")
    manifest = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "allow_eval": bool(allow_eval),
        "event_run_dir": str(run_dir),
        "event_run_output_hash": event_manifest.get("output_hash"),
        "archive_cutoff_ms": archive_cutoff_ms,
        "spy_cutoff_ms": spy_cutoff,
        "params": {"seed": seed, "n_boot": n_boot, "block_len": block_len},
        "files": _code_hashes(),
        "spy_provenance": spy_prov,
        "market_data_diagnostics": market_meta.get("diagnostics", {}),
        "market_data_sources_count": len(market_meta.get("sources", {})),
    }
    _publish_study(target, study, frames, manifest)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_run_dir", type=Path, help="Published event run directory")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--spy-cutoff", type=int, default=None)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--block-len", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-eval", action="store_true")
    args = parser.parse_args(argv)

    out = run_and_save(
        args.root,
        args.event_run_dir,
        out_dir=args.out_dir,
        spy_cutoff_ms=args.spy_cutoff,
        allow_eval=args.allow_eval,
        n_boot=args.n_boot,
        block_len=args.block_len,
        seed=args.seed,
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
