"""Candidate E frozen development study orchestrator, promotion gates, and report renderer."""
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

from . import d_sim, d_spy, d_stats, d_study, d_v2_study, e_bars, e_overlays, e_sim
from .d_archive import ROOT, digest, now_ms, sync_directory
from .e_sim import EPolicyConfig

__all__ = [
    "DEV_EVAL_CUTOFF_DATE",
    "INITIAL_CAPITAL",
    "WARMUP_BARS_12H",
    "PURGE_EMBARGO_DAYS",
    "PURGE_EMBARGO_MS",
    "E_POLICY_CONFIGS",
    "E_NON_STRESS_CONFIGS",
    "E_NON_STRESS_POLICIES",
    "E_TRIAL_POLICIES",
    "OVERLAY_C_POLICIES",
    "OVERLAY_C_PLACEBO_MAP",
    "CONTROL_POLICIES",
    "OVERLAY_C_PLACEBO_POLICIES",
    "DEFAULT_STUDIES_ROOT",
    "evaluate_promotion_gates",
    "render_dev_report",
    "run_e_study",
    "run_e_and_save",
    "main",
]

DEV_EVAL_CUTOFF_DATE = date(2024, 1, 1)
INITIAL_CAPITAL = 100_000.0
WARMUP_BARS_12H = 120
PURGE_EMBARGO_DAYS = 7
PURGE_EMBARGO_MS = PURGE_EMBARGO_DAYS * 86_400_000
DEFAULT_STUDIES_ROOT = Path(__file__).resolve().parents[2] / "data" / "candidate_e" / "studies_v1"

# Frozen 20-Policy Grid — verbatim from docs/candidate_e_htf_overlay_registry.md Section 5.2
# L1: policy #20 sets extra_delay_ms=3_300_000 so model_available_ms (end_ms + 300_000) + 3_300_000 == end_ms + 3_600_000.
E_POLICY_CONFIGS: tuple[EPolicyConfig, ...] = (
    # Block 1 · Overlay A (3)
    EPolicyConfig(name="e_ovA1_haircut__slps", arm="spot_long_perp_short", overlay_a="haircut"),
    EPolicyConfig(name="e_ovA2_gate__slps", arm="spot_long_perp_short", overlay_a="gate"),
    EPolicyConfig(name="e_ovA1_haircut__long_spot", arm="long_spot", overlay_a="haircut"),
    # Block 2 · Overlay B (4)
    EPolicyConfig(name="e_ovB1_lock_k20__slps", arm="spot_long_perp_short", overlay_b="lock_k20"),
    EPolicyConfig(name="e_ovB1_lock_k25__slps", arm="spot_long_perp_short", overlay_b="lock_k25"),
    EPolicyConfig(name="e_ovB2_staged_k20__slps", arm="spot_long_perp_short", overlay_b="staged_k20"),
    EPolicyConfig(name="e_ovB2_staged_k20__long_spot", arm="long_spot", overlay_b="staged_k20"),
    # Block 3 · Overlay C (4)
    EPolicyConfig(name="e_ovC1_tighten_twoplus__slps", arm="spot_long_perp_short", overlay_c="tighten_twoplus"),
    EPolicyConfig(name="e_ovC2_exit_twoplus__slps", arm="spot_long_perp_short", overlay_c="exit_twoplus"),
    EPolicyConfig(name="e_ovC3_exit_flowcross__slps", arm="spot_long_perp_short", overlay_c="exit_flowcross"),
    EPolicyConfig(name="e_ovC1_tighten_twoplus__long_spot", arm="long_spot", overlay_c="tighten_twoplus"),
    # Block 4 · Overlay D (5)
    EPolicyConfig(name="e_ovD1_tp20_nobe__slps", arm="spot_long_perp_short", overlay_d="tp20_nobe"),
    EPolicyConfig(name="e_ovD2_tp20_be__slps", arm="spot_long_perp_short", overlay_d="tp20_be"),
    EPolicyConfig(name="e_ovD3_tp15_nobe__slps", arm="spot_long_perp_short", overlay_d="tp15_nobe"),
    EPolicyConfig(name="e_ovD4_tp15_be__slps", arm="spot_long_perp_short", overlay_d="tp15_be"),
    EPolicyConfig(name="e_ovD5_runner30__slps", arm="spot_long_perp_short", overlay_d="runner30"),
    # Block 5 · Pre-Committed Orthogonal Combinations (2)
    EPolicyConfig(name="e_combo_AB__slps", arm="spot_long_perp_short", overlay_a="haircut", overlay_b="lock_k20"),
    EPolicyConfig(
        name="e_combo_ABC__slps",
        arm="spot_long_perp_short",
        overlay_a="haircut",
        overlay_b="lock_k20",
        overlay_c="tighten_twoplus",
    ),
    # Block 6 · Stress Tests on #18 (2)
    EPolicyConfig(
        name="e_combo_ABC__slps__friction_2x",
        arm="spot_long_perp_short",
        overlay_a="haircut",
        overlay_b="lock_k20",
        overlay_c="tighten_twoplus",
        fee_bps=10.0,
        slippage_bps=10.0,
    ),
    EPolicyConfig(
        name="e_combo_ABC__slps__delay_1h",
        arm="spot_long_perp_short",
        overlay_a="haircut",
        overlay_b="lock_k20",
        overlay_c="tighten_twoplus",
        extra_delay_ms=3_300_000,
    ),
)

E_NON_STRESS_CONFIGS: tuple[EPolicyConfig, ...] = E_POLICY_CONFIGS[:18]
E_NON_STRESS_POLICIES: tuple[str, ...] = tuple(c.name for c in E_NON_STRESS_CONFIGS)
E_TRIAL_POLICIES: tuple[str, ...] = tuple(c.name for c in E_POLICY_CONFIGS)
E_CONFIG_BY_NAME: dict[str, EPolicyConfig] = {c.name: c for c in E_POLICY_CONFIGS}

# H2: 5 exact like-for-like Overlay C placebos matched by (arm, A/B stack, mode)
OVERLAY_C_PLACEBO_MAP: dict[str, str] = {
    "e_ovC1_tighten_twoplus__slps": "overlay_c_placebo_C1__slps",
    "e_ovC2_exit_twoplus__slps": "overlay_c_placebo_C2__slps",
    "e_ovC3_exit_flowcross__slps": "overlay_c_placebo_C3__slps",
    "e_ovC1_tighten_twoplus__long_spot": "overlay_c_placebo_C1__long_spot",
    "e_combo_ABC__slps": "overlay_c_placebo_ABC__slps",
}
OVERLAY_C_POLICIES: tuple[str, ...] = tuple(OVERLAY_C_PLACEBO_MAP.keys())
OVERLAY_C_PLACEBO_POLICIES: tuple[str, ...] = tuple(OVERLAY_C_PLACEBO_MAP.values())
_STRESS_PAIRED_POLICY = "e_combo_ABC__slps"
_COMBO_AB_POLICY = "e_combo_AB__slps"

CONTROL_POLICIES: tuple[str, ...] = (
    "spy_buy_hold",
    "passive_btc_eth",
    "htf_trend_only__slps",
    "htf_trend_only__long_spot",
    "matched_random_htf__slps",
    "matched_random_htf__long_spot",
    *OVERLAY_C_PLACEBO_POLICIES,
)
_CANONICAL_FOLDS: tuple[tuple[str, str | None, str | None], ...] = (
    ("F1", None, "2022-07-29"),
    ("F2", "2022-08-01", "2023-01-31"),
    ("F3", "2023-02-01", "2023-07-31"),
    ("F4", "2023-08-01", "2023-12-29"),
)


def _yearly_max_drawdowns(equity_arr: np.ndarray, timestamps_ms: np.ndarray) -> dict[str, float]:
    """Compute within-year max drawdown for each calendar year represented in the curve."""
    if len(equity_arr) < 2 or len(equity_arr) != len(timestamps_ms):
        return {}
    years = pd.to_datetime(timestamps_ms, unit="ms", utc=True).year
    out: dict[str, float] = {}
    for yr in sorted({int(y) for y in years}):
        mask = years == yr
        idxs = np.flatnonzero(mask)
        if idxs[0] > 0:
            idxs = np.concatenate(([idxs[0] - 1], idxs))
        sub = equity_arr[idxs]
        if len(sub) < 2 or np.any(sub <= 0.0):
            continue
        peaks = np.maximum.accumulate(sub)
        out[str(yr)] = float(np.min(sub / peaks - 1.0))
    return out


def _campaign_concentration(trades_df: pd.DataFrame | None) -> dict[str, Any]:
    """Compute campaign-level concentration so partials never dilute a single winning campaign."""
    if trades_df is None or trades_df.empty or "net_pnl" not in trades_df.columns:
        return {
            "n_campaigns_closed": 0,
            "top1_campaign_share": None,
            "top5_campaign_share": None,
        }
    key_col = "campaign_id" if "campaign_id" in trades_df.columns else ("tranche_id" if "tranche_id" in trades_df.columns else None)
    if key_col is not None:
        camp_pnl = (
            trades_df.assign(_net=pd.to_numeric(trades_df["net_pnl"], errors="coerce").fillna(0.0))
            .groupby(key_col, dropna=False)["_net"]
            .sum()
            .astype(float)
        )
    else:
        camp_pnl = pd.to_numeric(trades_df["net_pnl"], errors="coerce").dropna().astype(float)

    n_campaigns_closed = int(len(camp_pnl))
    wins = camp_pnl[camp_pnl > 0.0].sort_values(ascending=False)
    positive_total = float(wins.sum())
    if positive_total <= 0.0:
        return {
            "n_campaigns_closed": n_campaigns_closed,
            "top1_campaign_share": None,
            "top5_campaign_share": None,
        }
    return {
        "n_campaigns_closed": n_campaigns_closed,
        "top1_campaign_share": float(wins.head(1).sum() / positive_total),
        "top5_campaign_share": float(wins.head(5).sum() / positive_total),
    }


def _summarize_e_portfolio(
    sim_res: dict[str, Any],
    spy_equity: np.ndarray,
    mark_timestamps_ms: list[int],
    *,
    arm: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metrics = d_study._summarize_portfolio(
        sim_res, spy_equity, mark_timestamps_ms, arm=arm, extra=extra,
    )
    summary = sim_res["summary"]
    trades_df: pd.DataFrame = sim_res["trades"]
    eq_arr = sim_res["equity_marked"]["equity"].to_numpy(dtype=np.float64)
    ts_arr = np.asarray(mark_timestamps_ms, dtype=np.int64)

    cagr = metrics.get("cagr")
    max_dd = metrics.get("max_drawdown")
    if (
        cagr is not None
        and max_dd is not None
        and math.isfinite(float(cagr))
        and math.isfinite(float(max_dd))
        and float(max_dd) < 0.0
    ):
        calmar: float | None = float(cagr) / abs(float(max_dd))
    else:
        calmar = None

    gross_pnl = (
        float(trades_df["gross_pnl"].sum())
        if (trades_df is not None and not trades_df.empty and "gross_pnl" in trades_df.columns)
        else 0.0
    )
    net_pnl = (
        float(trades_df["net_pnl"].sum())
        if (trades_df is not None and not trades_df.empty and "net_pnl" in trades_df.columns)
        else 0.0
    )
    total_friction = float(summary.get("total_fees_usd", 0.0)) + float(summary.get("total_slippage_usd", 0.0))
    fee_plus_slip_share = (total_friction / gross_pnl) if gross_pnl > 0.0 else None

    camp_conc = _campaign_concentration(trades_df)
    metrics["calmar"] = calmar
    metrics["overlay_activations"] = int(summary.get("overlay_activations", 0))
    metrics["n_base_campaigns"] = int(summary.get("n_base_campaigns", 0))
    metrics["n_partial_exits"] = int(summary.get("n_partial_exits", 0))
    metrics["n_hard_stops"] = int(summary.get("n_hard_stops", 0))
    metrics["n_be_stops"] = int(summary.get("n_be_stops", 0))
    metrics["n_soft_stops"] = int(summary.get("n_soft_stops", 0))
    metrics["total_missing_funding_slots"] = int(summary.get("total_missing_funding_slots", 0))
    metrics["total_missing_funding_marks"] = int(summary.get("total_missing_funding_marks", 0))
    metrics["n_spot_fallback_funding_marks"] = int(summary.get("n_spot_fallback_funding_marks", 0))
    metrics["n_causal_violations"] = int(summary.get("n_causal_violations", 0))
    metrics["stale_mark_count"] = int(summary.get("stale_mark_count", 0))
    metrics["gross_pnl_usd"] = gross_pnl
    metrics["net_pnl_usd"] = net_pnl
    metrics["fee_plus_slip_share_of_gross"] = fee_plus_slip_share
    metrics["yearly_max_drawdown"] = _yearly_max_drawdowns(eq_arr, ts_arr)
    metrics.update(camp_conc)
    if "placebo_match_diagnostics" in summary:
        metrics["placebo_match_diagnostics"] = summary["placebo_match_diagnostics"]
    if "random_match_diagnostics" in summary:
        metrics["random_match_diagnostics"] = summary["random_match_diagnostics"]
    return metrics


def _annualized_sharpe(rets: np.ndarray, periods_per_year: float = 252.0) -> float | None:
    if len(rets) < 2:
        return None
    arr = np.asarray(rets, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return None
    sd = float(np.std(arr, ddof=1))
    if sd < 1e-12:
        return None
    return float(np.mean(arr) / sd * math.sqrt(periods_per_year))


def _normalize_prior_d_returns_df(
    prior_d_returns_df: pd.DataFrame,
    expected_index: pd.Index,
) -> pd.DataFrame:
    if not isinstance(prior_d_returns_df, pd.DataFrame):
        raise TypeError("prior_d_returns_df must be a pandas DataFrame")

    df = prior_d_returns_df.copy()
    if "timestamp_ms" in df.columns and df.index.name != "timestamp_ms":
        df = df.set_index("timestamp_ms")
    try:
        df.index = df.index.astype("int64")
    except (TypeError, ValueError) as exc:
        raise ValueError("prior_d_returns_df index must be convertible to int64 timestamp_ms") from exc

    if not df.index.equals(expected_index):
        raise ValueError("prior_d_returns_df timestamp_ms index must identically match Candidate E returns_matrix_df")
    if "date" in df.columns:
        df = df.drop(columns=["date"])
    if len(df.columns) != 48:
        raise ValueError(
            f"prior_d_returns_df must contain exactly 48 prior D v1+v2 columns, got {len(df.columns)}"
        )

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
        if not np.all(np.isfinite(df[col].to_numpy(dtype=np.float64))):
            raise ValueError(f"prior_d_returns_df column {col!r} contains non-finite values")
    return df


def _run_purged_walk_forward(
    returns_matrix_df: pd.DataFrame,
    candidate_policies: tuple[str, ...],
    *,
    base_control: str = "htf_trend_only__slps",
    spy_control: str = "spy_buy_hold",
    purge_embargo_ms: int = PURGE_EMBARGO_MS,
) -> dict[str, Any]:
    """4-fold chronological purged walk-forward selection audit with 7-day purge/embargo gap.

    Computes both the global concatenated selected-winner OOS Sharpe and each individual
    candidate policy's own concatenated F2–F4 OOS Sharpe (required by Gate 7).
    """
    n_obs = len(returns_matrix_df)
    if n_obs < 8:
        return {
            "status": "inconclusive",
            "reason": "insufficient_observations_for_4_folds",
            "fold_mode": "none",
            "purge_embargo_days": PURGE_EMBARGO_DAYS,
            "folds": [],
            "oos_sharpe": None,
            "per_policy_f2_f4_oos_sharpe": {p: None for p in candidate_policies},
            "per_policy_f2_f4_oos_return": {p: None for p in candidate_policies},
            "oos_total_return": None,
            "oos_max_drawdown": None,
            "oos_base_slps_total_return": None,
            "oos_spy_total_return": None,
            "oos_excess_vs_base_slps_pp": None,
            "oos_excess_vs_spy_pp": None,
            "oos_timestamps_ms": [],
            "oos_equity_curve": [],
        }

    ts_arr = returns_matrix_df.index.to_numpy(dtype=np.int64)
    dt_dates = pd.to_datetime(ts_arr, unit="ms", utc=True).strftime("%Y-%m-%d").to_numpy()
    first_d = date.fromisoformat(str(dt_dates[0]))
    last_d = date.fromisoformat(str(dt_dates[-1]))

    use_canonical = first_d <= date(2022, 2, 15) and last_d >= date(2023, 12, 1)
    fold_indices: list[tuple[str, np.ndarray]] = []
    if use_canonical:
        fold_mode = "canonical_2022_2023"
        for label, lo_s, hi_s in _CANONICAL_FOLDS:
            mask = np.ones(n_obs, dtype=bool)
            if lo_s is not None:
                mask &= dt_dates >= lo_s
            if hi_s is not None:
                mask &= dt_dates <= hi_s
            idxs = np.flatnonzero(mask)
            if len(idxs) > 0:
                fold_indices.append((label, idxs))
    else:
        fold_mode = "proportional_4_fold"
        chunks = np.array_split(np.arange(n_obs, dtype=np.int64), 4)
        for i, idxs in enumerate(chunks, start=1):
            if len(idxs) > 0:
                fold_indices.append((f"F{i}", idxs))

    if len(fold_indices) < 2:
        return {
            "status": "inconclusive",
            "reason": "fewer_than_2_nonempty_folds",
            "fold_mode": fold_mode,
            "purge_embargo_days": PURGE_EMBARGO_DAYS,
            "folds": [],
            "oos_sharpe": None,
            "per_policy_f2_f4_oos_sharpe": {p: None for p in candidate_policies},
            "per_policy_f2_f4_oos_return": {p: None for p in candidate_policies},
            "oos_total_return": None,
            "oos_max_drawdown": None,
            "oos_base_slps_total_return": None,
            "oos_spy_total_return": None,
            "oos_excess_vs_base_slps_pp": None,
            "oos_excess_vs_spy_pp": None,
            "oos_timestamps_ms": [],
            "oos_equity_curve": [],
        }

    folds_out: list[dict[str, Any]] = []
    oos_rets_all: list[float] = []
    oos_base_all: list[float] = []
    oos_spy_all: list[float] = []
    oos_ts_all: list[int] = []
    valid_oos_idx_parts: list[np.ndarray] = []
    min_purge_gap_days: float | None = None

    for k in range(1, len(fold_indices)):
        fold_name, oos_idx = fold_indices[k]
        oos_start_ms = int(ts_arr[oos_idx[0]])
        prior_end_idx = int(oos_idx[0])
        train_candidates = np.arange(0, prior_end_idx, dtype=np.int64)
        cutoff_ms = oos_start_ms - int(purge_embargo_ms)
        train_idx = train_candidates[ts_arr[train_candidates] <= cutoff_ms]

        if len(train_idx) < 2:
            folds_out.append({
                "fold": fold_name,
                "status": "skipped_insufficient_purged_train",
                "n_train_obs": int(len(train_idx)),
                "n_oos_obs": int(len(oos_idx)),
                "oos_start_date": str(dt_dates[oos_idx[0]]),
                "oos_end_date": str(dt_dates[oos_idx[-1]]),
            })
            continue

        train_end_ms = int(ts_arr[train_idx[-1]])
        purge_gap_days = float((oos_start_ms - train_end_ms) / 86_400_000.0)
        if min_purge_gap_days is None or purge_gap_days < min_purge_gap_days:
            min_purge_gap_days = purge_gap_days

        best_policy = candidate_policies[0]
        best_score = -math.inf
        for pname in candidate_policies:
            tr_r = returns_matrix_df[pname].to_numpy(dtype=np.float64)[train_idx]
            sr = _annualized_sharpe(tr_r, periods_per_year=252.0)
            score = sr if sr is not None else -math.inf
            if score > best_score:
                best_score = score
                best_policy = pname

        is_sharpe = best_score if math.isfinite(best_score) else None
        oos_r = returns_matrix_df[best_policy].to_numpy(dtype=np.float64)[oos_idx]
        oos_base = returns_matrix_df[base_control].to_numpy(dtype=np.float64)[oos_idx]
        oos_spy = returns_matrix_df[spy_control].to_numpy(dtype=np.float64)[oos_idx]

        oos_rets_all.extend(oos_r.tolist())
        oos_base_all.extend(oos_base.tolist())
        oos_spy_all.extend(oos_spy.tolist())
        oos_ts_all.extend(int(x) for x in ts_arr[oos_idx])
        valid_oos_idx_parts.append(oos_idx)

        folds_out.append({
            "fold": fold_name,
            "status": "ok",
            "train_start_date": str(dt_dates[train_idx[0]]),
            "train_end_date": str(dt_dates[train_idx[-1]]),
            "train_end_ms": train_end_ms,
            "oos_start_date": str(dt_dates[oos_idx[0]]),
            "oos_end_date": str(dt_dates[oos_idx[-1]]),
            "oos_start_ms": oos_start_ms,
            "purge_gap_days": purge_gap_days,
            "n_train_obs": int(len(train_idx)),
            "n_oos_obs": int(len(oos_idx)),
            "selected_policy": best_policy,
            "is_sharpe": is_sharpe,
            "oos_sharpe": _annualized_sharpe(oos_r, periods_per_year=252.0),
            "oos_total_return": float(np.prod(1.0 + oos_r) - 1.0),
            "oos_base_slps_return": float(np.prod(1.0 + oos_base) - 1.0),
            "oos_spy_return": float(np.prod(1.0 + oos_spy) - 1.0),
        })

    if not oos_rets_all:
        return {
            "status": "inconclusive",
            "reason": "no_valid_purged_folds",
            "fold_mode": fold_mode,
            "purge_embargo_days": PURGE_EMBARGO_DAYS,
            "min_purge_gap_days": min_purge_gap_days,
            "folds": folds_out,
            "oos_sharpe": None,
            "per_policy_f2_f4_oos_sharpe": {p: None for p in candidate_policies},
            "per_policy_f2_f4_oos_return": {p: None for p in candidate_policies},
            "oos_total_return": None,
            "oos_max_drawdown": None,
            "oos_base_slps_total_return": None,
            "oos_spy_total_return": None,
            "oos_excess_vs_base_slps_pp": None,
            "oos_excess_vs_spy_pp": None,
            "oos_timestamps_ms": [],
            "oos_equity_curve": [],
        }

    concat_oos_idx = np.concatenate(valid_oos_idx_parts)
    per_policy_sharpe: dict[str, float | None] = {}
    per_policy_return: dict[str, float | None] = {}
    for pname in candidate_policies:
        pr = returns_matrix_df[pname].to_numpy(dtype=np.float64)[concat_oos_idx]
        per_policy_sharpe[pname] = _annualized_sharpe(pr, periods_per_year=252.0)
        per_policy_return[pname] = float(np.prod(1.0 + pr) - 1.0) if len(pr) else None

    oos_arr = np.asarray(oos_rets_all, dtype=np.float64)
    base_arr = np.asarray(oos_base_all, dtype=np.float64)
    spy_arr = np.asarray(oos_spy_all, dtype=np.float64)
    eq_curve = INITIAL_CAPITAL * np.cumprod(1.0 + oos_arr)
    peaks = np.maximum.accumulate(np.concatenate(([INITIAL_CAPITAL], eq_curve)))[1:]
    oos_max_dd = float(np.min(eq_curve / peaks - 1.0))
    oos_tot_ret = float(eq_curve[-1] / INITIAL_CAPITAL - 1.0)
    oos_base_ret = float(np.prod(1.0 + base_arr) - 1.0)
    oos_spy_ret = float(np.prod(1.0 + spy_arr) - 1.0)

    return {
        "status": "ok",
        "fold_mode": fold_mode,
        "purge_embargo_days": PURGE_EMBARGO_DAYS,
        "min_purge_gap_days": min_purge_gap_days,
        "n_oos_obs": int(len(oos_arr)),
        "folds": folds_out,
        "oos_sharpe": _annualized_sharpe(oos_arr, periods_per_year=252.0),
        "per_policy_f2_f4_oos_sharpe": per_policy_sharpe,
        "per_policy_f2_f4_oos_return": per_policy_return,
        "oos_total_return": oos_tot_ret,
        "oos_max_drawdown": oos_max_dd,
        "oos_base_slps_total_return": oos_base_ret,
        "oos_spy_total_return": oos_spy_ret,
        "oos_excess_vs_base_slps_pp": float((oos_tot_ret - oos_base_ret) * 100.0),
        "oos_excess_vs_spy_pp": float((oos_tot_ret - oos_spy_ret) * 100.0),
        "oos_timestamps_ms": oos_ts_all,
        "oos_equity_curve": [float(x) for x in eq_curve],
    }


def _compute_daily_utc_returns_matrix(
    sim_results: dict[str, dict[str, Any]],
    cols: list[str],
) -> pd.DataFrame:
    """Align continuous UTC daily equity curves and return simple daily returns."""
    series_map: dict[str, pd.Series] = {}
    for col in cols:
        res = sim_results.get(col)
        if res is None:
            continue
        edf = res.get("equity_daily_utc")
        if edf is None or edf.empty:
            continue
        series_map[col] = edf["equity"].astype("float64")
    if len(series_map) < 2:
        return pd.DataFrame()

    eq_df = pd.DataFrame(series_map).sort_index()
    eq_df = eq_df.dropna(how="any")
    if len(eq_df) < 3:
        return pd.DataFrame()
    ret_df = eq_df.pct_change().iloc[1:].copy()
    ret_df.index = ret_df.index.astype("int64")
    ret_df.index.name = "timestamp_ms"
    return ret_df


def _compute_overfitting_suite(
    ret_df: pd.DataFrame,
    cols: list[str],
    *,
    n_trials: int,
    daily_utc_ret_df: pd.DataFrame | None = None,
    dsr_target_cols: list[str] | None = None,
) -> dict[str, Any]:
    block = d_v2_study._compute_overfitting_block(ret_df, cols, n_trials=n_trials)
    block.pop("_trial_sharpes_list", None)

    # L9: Exclude degenerate zero-variance columns from DSR dispersion while preserving full n_trials denominator.
    non_deg_dispersion_cols: list[str] = []
    non_deg_sharpes: list[float] = []
    for col in cols:
        arr = ret_df[col].to_numpy(dtype=np.float64)
        if len(arr) >= 2 and d_study._is_non_degenerate_col(arr, n_splits=8):
            sd = float(np.std(arr, ddof=1))
            if sd >= 1e-12:
                non_deg_dispersion_cols.append(col)
                non_deg_sharpes.append(float(np.mean(arr) / sd))

    block["n_non_degenerate_dispersion_cols"] = int(len(non_deg_dispersion_cols))
    block["dropped_dispersion_columns"] = [c for c in cols if c not in non_deg_dispersion_cols]

    target_cols = dsr_target_cols if dsr_target_cols is not None else cols
    dsr_map: dict[str, Any] = {}
    for pname in target_cols:
        r = ret_df[pname].to_numpy(dtype=np.float64)
        dsr_map[pname] = d_stats.compute_dsr(
            r,
            trial_sharpes=non_deg_sharpes if len(non_deg_sharpes) >= 2 else None,
            trial_sharpes_annualized=False,
            n_trials=n_trials,
            periods_per_year=252.0,
            sensitivity_trials=100,
        )

    sharpes_map = block["trial_sharpes_per_bar"]
    highest_target = max(target_cols, key=lambda c: sharpes_map[c])
    block["highest_sharpe_policy"] = highest_target
    block["highest_sharpe_dsr"] = dsr_map[highest_target]
    block["dsr"] = dsr_map

    if daily_utc_ret_df is not None and not daily_utc_ret_df.empty:
        avail_cols = [c for c in cols if c in daily_utc_ret_df.columns]
        used_utc = [
            c for c in avail_cols
            if d_study._is_non_degenerate_col(daily_utc_ret_df[c].to_numpy(dtype=np.float64), n_splits=8)
        ]
        if len(used_utc) >= 2:
            mat_utc = daily_utc_ret_df[used_utc].to_numpy(dtype=np.float64)
            cscv_utc = {
                "sharpe": d_stats.compute_cscv_pbo(mat_utc, n_splits=8, objective="sharpe"),
                "log_growth": d_stats.compute_cscv_pbo(mat_utc, n_splits=8, objective="log_growth"),
            }
        else:
            inc = {"status": "inconclusive", "reason": "fewer_than_2_non_degenerate_strategies"}
            cscv_utc = {"sharpe": dict(inc), "log_growth": dict(inc)}
        block["cscv_pbo_daily_utc"] = cscv_utc
    else:
        inc = {"status": "inconclusive", "reason": "daily_utc_returns_unavailable"}
        block["cscv_pbo_daily_utc"] = {"sharpe": dict(inc), "log_growth": dict(inc)}

    return block


def run_e_study(
    htf_frames: dict[str, pd.DataFrame],
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
    spy_rows: list[dict],
    *,
    overlay_c_triggers: dict[str, pd.DataFrame] | None = None,
    start: date,
    end: date,
    prior_d_returns_df: pd.DataFrame | None = None,
    allow_eval: bool = False,
    seed: int = 42,
    n_boot: int = 5000,
    block_len: int = 10,
    n_random_seeds: int = 50,
) -> dict:
    """Run Candidate E's frozen 20-policy HTF overlay study and fail-closed promotion scorecard."""
    if start > end:
        raise ValueError("start must be <= end")
    if not allow_eval and end >= DEV_EVAL_CUTOFF_DATE:
        raise ValueError("only development dates through 2023 permitted without allow_eval")
    if not htf_frames:
        raise ValueError("htf_frames must be non-empty")
    if n_boot < 1 or block_len < 1:
        raise ValueError("n_boot and block_len must be >= 1")
    if n_random_seeds < 1:
        raise ValueError("n_random_seeds must be >= 1")

    max_bars_12h = max(len(df) for df in htf_frames.values())
    if max_bars_12h > WARMUP_BARS_12H:
        first_eligible_open_ms = int(
            datetime.combine(start + timedelta(days=60), datetime.min.time(), UTC).timestamp()
        ) * 1000
    else:
        first_eligible_open_ms = min(int(df.index.min()) for df in htf_frames.values() if not df.empty)

    spy_active, spy_equity = d_study._normalize_spy_active(spy_rows, start, end, first_eligible_open_ms)
    window_start_ms = int(spy_active[0]["event_ms"])
    window_end_ms = int(spy_active[-1]["event_ms"])
    mark_timestamps_ms = [int(r["event_ms"]) for r in spy_active]
    mark_dates = [str(r["date"]) for r in spy_active]

    sim_results: dict[str, dict[str, Any]] = {}
    portfolios: dict[str, Any] = {}

    def run_policy(cfg: EPolicyConfig) -> None:
        res = e_sim.simulate_candidate_e(
            htf_frames,
            bars_5m,
            funding,
            cfg,
            overlay_c_triggers=overlay_c_triggers,
            mark_timestamps_ms=mark_timestamps_ms,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            allow_eval=allow_eval,
        )
        sim_results[cfg.name] = res
        portfolios[cfg.name] = _summarize_e_portfolio(
            res, spy_equity, mark_timestamps_ms, arm=cfg.arm,
        )

    # 1. Run frozen 20-policy Candidate E grid
    for cfg in E_POLICY_CONFIGS:
        run_policy(cfg)

    # 2. Benchmarks & base anchors
    spy_ts_arr = np.asarray(mark_timestamps_ms, dtype=np.int64)
    spy_metrics = d_stats.portfolio_metrics(
        spy_equity,
        timestamps_ms=spy_ts_arr,
        spy_equity=spy_equity,
        spy_timestamps_ms=mark_timestamps_ms,
        periods_per_year=252.0,
        exposure_series=np.ones(len(spy_equity), dtype=np.float64),
    )
    spy_cagr = spy_metrics.get("cagr")
    spy_dd = spy_metrics.get("max_drawdown")
    spy_metrics["calmar"] = (
        float(spy_cagr) / abs(float(spy_dd))
        if (spy_cagr is not None and spy_dd is not None and float(spy_dd) < 0.0)
        else None
    )
    spy_metrics["yearly_max_drawdown"] = _yearly_max_drawdowns(spy_equity, spy_ts_arr)
    portfolios["spy_buy_hold"] = spy_metrics

    passive_res = e_sim.simulate_passive_btc_eth(
        bars_5m,
        INITIAL_CAPITAL,
        mark_timestamps_ms,
        window_start_ms,
        window_end_ms,
        fee_bps=5.0,
        slippage_bps=5.0,
        charge_terminal_liquidation=True,
    )
    sim_results["passive_btc_eth"] = passive_res
    portfolios["passive_btc_eth"] = _summarize_e_portfolio(
        passive_res, spy_equity, mark_timestamps_ms,
    )

    base_slps_cfg = EPolicyConfig(name="htf_trend_only__slps", arm="spot_long_perp_short")
    base_spot_cfg = EPolicyConfig(name="htf_trend_only__long_spot", arm="long_spot")
    base_ab_cfg = EPolicyConfig(
        name="e_combo_AB__slps_base_for_ovc",
        arm="spot_long_perp_short",
        overlay_a="haircut",
        overlay_b="lock_k20",
        overlay_c="none",
    )
    run_policy(base_slps_cfg)
    run_policy(base_spot_cfg)

    # 3. M9: Arm-matched random nulls (SLPS + long_spot) + multi-seed distribution diagnostics
    rand_htf_slps_res = e_sim.simulate_matched_random_htf(
        htf_frames,
        bars_5m,
        funding,
        sim_results["htf_trend_only__slps"]["trades"],
        arm="spot_long_perp_short",
        seed=seed,
        mark_timestamps_ms=mark_timestamps_ms,
        window_start_ms=window_start_ms,
        window_end_ms=window_end_ms,
        allow_eval=allow_eval,
    )
    sim_results["matched_random_htf__slps"] = rand_htf_slps_res
    portfolios["matched_random_htf__slps"] = _summarize_e_portfolio(
        rand_htf_slps_res, spy_equity, mark_timestamps_ms, arm="spot_long_perp_short",
    )

    rand_htf_spot_res = e_sim.simulate_matched_random_htf(
        htf_frames,
        bars_5m,
        funding,
        sim_results["htf_trend_only__long_spot"]["trades"],
        arm="long_spot",
        seed=seed,
        mark_timestamps_ms=mark_timestamps_ms,
        window_start_ms=window_start_ms,
        window_end_ms=window_end_ms,
        allow_eval=allow_eval,
    )
    sim_results["matched_random_htf__long_spot"] = rand_htf_spot_res
    portfolios["matched_random_htf__long_spot"] = _summarize_e_portfolio(
        rand_htf_spot_res, spy_equity, mark_timestamps_ms, arm="long_spot",
    )

    seed_list = [int(seed + i) for i in range(int(n_random_seeds))]
    random_null_distributions: dict[str, Any] = {}
    for arm_name, base_name, first_res in (
        ("spot_long_perp_short", "htf_trend_only__slps", rand_htf_slps_res),
        ("long_spot", "htf_trend_only__long_spot", rand_htf_spot_res),
    ):
        rets_list: list[float] = [float(first_res["summary"]["total_return"])]
        drawn_ratios: list[float] = []
        first_rmd = first_res["summary"].get("random_match_diagnostics")
        if isinstance(first_rmd, dict):
            fr_val = first_rmd.get("drawn_ratio")
            if _is_finite_num(fr_val):
                drawn_ratios.append(float(fr_val))
        base_trades = sim_results[base_name]["trades"]
        for s_val in seed_list[1:]:
            r_res = e_sim.simulate_matched_random_htf(
                htf_frames,
                bars_5m,
                funding,
                base_trades,
                arm=arm_name,
                seed=s_val,
                mark_timestamps_ms=mark_timestamps_ms,
                window_start_ms=window_start_ms,
                window_end_ms=window_end_ms,
                allow_eval=allow_eval,
            )
            rets_list.append(float(r_res["summary"]["total_return"]))
            rmd = r_res["summary"].get("random_match_diagnostics")
            if isinstance(rmd, dict):
                rv = rmd.get("drawn_ratio")
                if _is_finite_num(rv):
                    drawn_ratios.append(float(rv))
        r_arr = np.asarray(rets_list, dtype=np.float64)
        random_null_distributions[arm_name] = {
            "n_seeds": int(len(r_arr)),
            "seed_start": int(seed_list[0]),
            "seed_end": int(seed_list[-1]),
            "median_total_return": float(np.median(r_arr)),
            "p90_total_return": float(np.percentile(r_arr, 90)),
            "min_total_return": float(np.min(r_arr)),
            "max_total_return": float(np.max(r_arr)),
            "mean_drawn_ratio": float(np.mean(drawn_ratios)) if drawn_ratios else None,
            "min_drawn_ratio": float(np.min(drawn_ratios)) if drawn_ratios else None,
            "returns": [float(x) for x in r_arr],
        }

    # Per-policy percentile vs arm-matched multi-seed random return distribution
    policy_random_percentiles: dict[str, float | None] = {}
    for cfg in E_POLICY_CONFIGS:
        dist_rets = np.asarray(random_null_distributions[cfg.arm]["returns"], dtype=np.float64)
        pol_ret = portfolios[cfg.name].get("total_return")
        if _is_finite_num(pol_ret) and len(dist_rets) > 0:
            policy_random_percentiles[cfg.name] = float(np.mean(dist_rets < float(pol_ret)) * 100.0)
        else:
            policy_random_percentiles[cfg.name] = None

    # 4. H2: 5 exact like-for-like Overlay C placebos matched by (arm, A/B stack, mode)
    placebo_specs = (
        ("overlay_c_placebo_C1__slps", base_slps_cfg, "e_ovC1_tighten_twoplus__slps", "tighten"),
        ("overlay_c_placebo_C2__slps", base_slps_cfg, "e_ovC2_exit_twoplus__slps", "exit"),
        ("overlay_c_placebo_C3__slps", base_slps_cfg, "e_ovC3_exit_flowcross__slps", "exit"),
        ("overlay_c_placebo_C1__long_spot", base_spot_cfg, "e_ovC1_tighten_twoplus__long_spot", "tighten"),
        ("overlay_c_placebo_ABC__slps", base_ab_cfg, "e_combo_ABC__slps", "tighten"),
    )
    for pl_name, pl_base_cfg, target_pol, pl_mode in placebo_specs:
        pl_res = e_sim.simulate_overlay_c_random_placebo(
            htf_frames,
            bars_5m,
            funding,
            pl_base_cfg,
            sim_results[target_pol]["trades"],
            mode=pl_mode,
            seed=seed,
            mark_timestamps_ms=mark_timestamps_ms,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            allow_eval=allow_eval,
        )
        sim_results[pl_name] = pl_res
        portfolios[pl_name] = _summarize_e_portfolio(
            pl_res,
            spy_equity,
            mark_timestamps_ms,
            arm=pl_base_cfg.arm,
            extra={"matched_policy": target_pol, "placebo_mode": pl_mode},
        )

    # 5. Equity curves & returns matrices
    eq_data: dict[str, Any] = {"date": mark_dates, "spy_buy_hold": spy_equity}
    ret_data: dict[str, Any] = {"date": mark_dates[1:], "spy_buy_hold": spy_equity[1:] / spy_equity[:-1] - 1.0}
    for name, res in sim_results.items():
        eq_vals = res["equity_marked"]["equity"].to_numpy(dtype=np.float64)
        eq_data[name] = eq_vals
        ret_data[name] = eq_vals[1:] / eq_vals[:-1] - 1.0

    equity_curves_df = pd.DataFrame(eq_data, index=pd.Index(mark_timestamps_ms, dtype="int64", name="timestamp_ms"))
    returns_matrix_df = pd.DataFrame(ret_data, index=pd.Index(mark_timestamps_ms[1:], dtype="int64", name="timestamp_ms"))

    all_sim_names = list(sim_results.keys())
    daily_utc_eq_map: dict[str, pd.Series] = {}
    for name in all_sim_names:
        edf = sim_results[name].get("equity_daily_utc")
        if edf is not None and not edf.empty:
            daily_utc_eq_map[name] = edf["equity"].astype("float64")
    equity_daily_utc_df = pd.DataFrame(daily_utc_eq_map).sort_index() if daily_utc_eq_map else pd.DataFrame()
    if not equity_daily_utc_df.empty:
        equity_daily_utc_df.index = equity_daily_utc_df.index.astype("int64")
        equity_daily_utc_df.index.name = "timestamp_ms"

    daily_utc_returns_df = _compute_daily_utc_returns_matrix(sim_results, list(E_TRIAL_POLICIES))

    # 6. Quarterly returns across all 20 trials + all controls/placebos
    all_portfolio_names = [*E_TRIAL_POLICIES, *CONTROL_POLICIES]
    quarterly_returns = d_v2_study._compute_quarterly_returns(returns_matrix_df, all_portfolio_names)

    # 7. Paired circular moving-block bootstrap comparisons & multiplicity
    vs_spy: dict[str, Any] = {}
    for pname in all_portfolio_names:
        if pname == "spy_buy_hold":
            continue
        vs_spy[pname] = d_study._bootstrap_comparison(
            eq_data[pname],
            spy_equity,
            n_trades_a=int(portfolios[pname]["n_trades"]),
            block_len=block_len,
            n_boot=n_boot,
            periods_per_year=252.0,
            seed=seed,
        )

    vs_base_anchor: dict[str, Any] = {}
    vs_base_anchor_daily_utc: dict[str, Any] = {}
    for cfg in E_POLICY_CONFIGS:
        ctrl_name = "htf_trend_only__long_spot" if cfg.arm == "long_spot" else "htf_trend_only__slps"
        n_a = int(portfolios[cfg.name]["n_trades"])
        n_b = int(portfolios[ctrl_name]["n_trades"])
        comp = d_study._bootstrap_comparison(
            eq_data[cfg.name],
            eq_data[ctrl_name],
            n_trades_a=n_a,
            n_trades_b=n_b,
            block_len=block_len,
            n_boot=n_boot,
            periods_per_year=252.0,
            seed=seed,
        )
        comp["control"] = ctrl_name
        vs_base_anchor[cfg.name] = comp

        a_daily_df = sim_results[cfg.name]["equity_daily_utc"]["equity"]
        b_daily_df = sim_results[ctrl_name]["equity_daily_utc"]["equity"]
        common_idx = a_daily_df.index.intersection(b_daily_df.index)
        comp_utc = d_study._bootstrap_comparison(
            a_daily_df.loc[common_idx].to_numpy(dtype=np.float64),
            b_daily_df.loc[common_idx].to_numpy(dtype=np.float64),
            n_trades_a=n_a,
            n_trades_b=n_b,
            block_len=block_len,
            n_boot=n_boot,
            periods_per_year=365.0,
            seed=seed,
        )
        comp_utc["control"] = ctrl_name
        vs_base_anchor_daily_utc[cfg.name] = comp_utc

    vs_passive: dict[str, Any] = {}
    passive_eq = eq_data["passive_btc_eth"]
    passive_trades = int(portfolios["passive_btc_eth"]["n_trades"])
    for pname in E_TRIAL_POLICIES:
        vs_passive[pname] = d_study._bootstrap_comparison(
            eq_data[pname],
            passive_eq,
            n_trades_a=int(portfolios[pname]["n_trades"]),
            n_trades_b=passive_trades,
            block_len=block_len,
            n_boot=n_boot,
            periods_per_year=252.0,
            seed=seed,
        )

    vs_matched_random: dict[str, Any] = {}
    for cfg in E_POLICY_CONFIGS:
        rand_ctrl = "matched_random_htf__long_spot" if cfg.arm == "long_spot" else "matched_random_htf__slps"
        comp_r = d_study._bootstrap_comparison(
            eq_data[cfg.name],
            eq_data[rand_ctrl],
            n_trades_a=int(portfolios[cfg.name]["n_trades"]),
            n_trades_b=int(portfolios[rand_ctrl]["n_trades"]),
            block_len=block_len,
            n_boot=n_boot,
            periods_per_year=252.0,
            seed=seed,
        )
        comp_r["control"] = rand_ctrl
        vs_matched_random[cfg.name] = comp_r

    vs_ovc_placebo: dict[str, Any] = {}
    for pname, placebo_name in OVERLAY_C_PLACEBO_MAP.items():
        comp = d_study._bootstrap_comparison(
            eq_data[pname],
            eq_data[placebo_name],
            n_trades_a=int(portfolios[pname]["n_trades"]),
            n_trades_b=int(portfolios[placebo_name]["n_trades"]),
            block_len=block_len,
            n_boot=n_boot,
            periods_per_year=252.0,
            seed=seed,
        )
        comp["placebo_control"] = placebo_name
        comp["placebo_match_diagnostics"] = portfolios[placebo_name].get("placebo_match_diagnostics")
        vs_ovc_placebo[pname] = comp

    overlay_d_be_ablation = {
        "tp20_be_vs_nobe": d_study._bootstrap_comparison(
            eq_data["e_ovD2_tp20_be__slps"],
            eq_data["e_ovD1_tp20_nobe__slps"],
            n_trades_a=int(portfolios["e_ovD2_tp20_be__slps"]["n_trades"]),
            n_trades_b=int(portfolios["e_ovD1_tp20_nobe__slps"]["n_trades"]),
            block_len=block_len,
            n_boot=n_boot,
            periods_per_year=252.0,
            seed=seed,
        ),
        "tp15_be_vs_nobe": d_study._bootstrap_comparison(
            eq_data["e_ovD4_tp15_be__slps"],
            eq_data["e_ovD3_tp15_nobe__slps"],
            n_trades_a=int(portfolios["e_ovD4_tp15_be__slps"]["n_trades"]),
            n_trades_b=int(portfolios["e_ovD3_tp15_nobe__slps"]["n_trades"]),
            block_len=block_len,
            n_boot=n_boot,
            periods_per_year=252.0,
            seed=seed,
        ),
    }

    # Preserve exact prespecified non-stress family size m = 18
    m_non_stress = len(E_NON_STRESS_POLICIES)
    multiplicity = {
        "family_size": m_non_stress,
        "vs_spy_non_stress_two_sided": d_stats.adjust_pvalues(
            {k: vs_spy[k]["p_value_two_sided"] for k in E_NON_STRESS_POLICIES},
            family_size=m_non_stress,
        ),
        "vs_spy_non_stress_greater": d_stats.adjust_pvalues(
            {k: vs_spy[k]["p_value_greater"] for k in E_NON_STRESS_POLICIES},
            family_size=m_non_stress,
        ),
        "vs_base_anchor_non_stress_two_sided": d_stats.adjust_pvalues(
            {k: vs_base_anchor[k]["p_value_two_sided"] for k in E_NON_STRESS_POLICIES},
            family_size=m_non_stress,
        ),
        "vs_base_anchor_non_stress_greater": d_stats.adjust_pvalues(
            {k: vs_base_anchor[k]["p_value_greater"] for k in E_NON_STRESS_POLICIES},
            family_size=m_non_stress,
        ),
        "vs_base_anchor_daily_utc_non_stress_two_sided": d_stats.adjust_pvalues(
            {k: vs_base_anchor_daily_utc[k]["p_value_two_sided"] for k in E_NON_STRESS_POLICIES},
            family_size=m_non_stress,
        ),
        "vs_base_anchor_daily_utc_non_stress_greater": d_stats.adjust_pvalues(
            {k: vs_base_anchor_daily_utc[k]["p_value_greater"] for k in E_NON_STRESS_POLICIES},
            family_size=m_non_stress,
        ),
    }

    # 8. M1: 4-Fold Purged Walk-Forward Stability Audit (global + per-policy F2–F4 OOS Sharpe)
    purged_walk_forward = _run_purged_walk_forward(
        returns_matrix_df, E_NON_STRESS_POLICIES,
    )

    # 9. L9 & M2: Overfitting Gates: within-E (N=20), non-stress (N=18), cross-program (N=68)
    within_e_20 = _compute_overfitting_suite(
        returns_matrix_df,
        list(E_TRIAL_POLICIES),
        n_trials=len(E_TRIAL_POLICIES),
        daily_utc_ret_df=daily_utc_returns_df,
    )
    non_stress_18 = _compute_overfitting_suite(
        returns_matrix_df,
        list(E_NON_STRESS_POLICIES),
        n_trials=len(E_NON_STRESS_POLICIES),
        daily_utc_ret_df=daily_utc_returns_df,
    )

    if prior_d_returns_df is not None:
        d_clean = _normalize_prior_d_returns_df(prior_d_returns_df, returns_matrix_df.index)
        d_prefixed = d_clean.add_prefix("d::")
        comb_df = pd.concat([d_prefixed, returns_matrix_df[list(E_TRIAL_POLICIES)]], axis=1)
        comb_cols = list(comb_df.columns)
        cross_block = _compute_overfitting_suite(
            comb_df,
            comb_cols,
            n_trials=len(comb_cols),
            daily_utc_ret_df=None,
            dsr_target_cols=list(E_TRIAL_POLICIES),
        )
        cross_program_68: dict[str, Any] = {
            "status": "ok",
            "n_prior_d_trials": int(len(d_prefixed.columns)),
            "n_e_trials": int(len(E_TRIAL_POLICIES)),
            **cross_block,
        }
    else:
        cross_program_68 = {
            "status": "not_provided",
            "reason": "prior_d_returns_df not provided",
            "n_prior_d_trials": 0,
            "n_e_trials": int(len(E_TRIAL_POLICIES)),
            "n_trials": int(len(E_TRIAL_POLICIES)),
        }

    overfitting = {
        "n_trials": int(len(E_TRIAL_POLICIES)),
        "n_non_stress": int(len(E_NON_STRESS_POLICIES)),
        "trial_columns": list(E_TRIAL_POLICIES),
        "non_stress_columns": list(E_NON_STRESS_POLICIES),
        "excluded_control_columns": list(CONTROL_POLICIES),
        "n_obs_nyse": int(len(returns_matrix_df)),
        "n_obs_daily_utc": int(len(daily_utc_returns_df)),
        "within_e_20": within_e_20,
        "non_stress_18": non_stress_18,
        "cross_program_68": cross_program_68,
    }

    study_raw = {
        "track": "candidate_e",
        "version": "v1",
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
        "params": {
            "seed": int(seed),
            "n_boot": int(n_boot),
            "block_len": int(block_len),
            "n_random_seeds": int(n_random_seeds),
            "initial_capital": float(INITIAL_CAPITAL),
            "allow_eval": bool(allow_eval),
        },
        "policy_specs": [
            {
                "name": c.name,
                "arm": c.arm,
                "overlay_a": c.overlay_a,
                "overlay_b": c.overlay_b,
                "overlay_c": c.overlay_c,
                "overlay_d": c.overlay_d,
                "fee_bps": float(c.fee_bps),
                "slippage_bps": float(c.slippage_bps),
                "extra_delay_ms": int(c.extra_delay_ms),
            }
            for c in E_POLICY_CONFIGS
        ],
        "portfolios": portfolios,
        "quarterly_returns": quarterly_returns,
        "random_null_distributions": random_null_distributions,
        "policy_random_percentiles": policy_random_percentiles,
        "comparisons": {
            "vs_spy": vs_spy,
            "vs_base_anchor": vs_base_anchor,
            "vs_base_anchor_daily_utc": vs_base_anchor_daily_utc,
            "vs_passive": vs_passive,
            "vs_matched_random": vs_matched_random,
            "vs_ovc_placebo": vs_ovc_placebo,
            "overlay_d_be_ablation": overlay_d_be_ablation,
            "multiplicity": multiplicity,
        },
        "purged_walk_forward": purged_walk_forward,
        "overfitting": overfitting,
    }

    study = d_study._json_safe(study_raw)
    study["promotion_gates"] = d_study._json_safe(evaluate_promotion_gates(study))
    study["_frames"] = {
        "returns_matrix_df": returns_matrix_df,
        "equity_curves_df": equity_curves_df,
        "equity_daily_utc_df": equity_daily_utc_df,
        "trades_by_policy": {name: res["trades"] for name, res in sim_results.items()},
    }
    return study


def _is_finite_num(val: Any) -> bool:
    return (
        val is not None
        and not isinstance(val, bool)
        and isinstance(val, (int, float, np.integer, np.floating))
        and math.isfinite(float(val))
    )


def _boot_detail(entry: dict[str, Any], mult_greater: dict[str, Any]) -> dict[str, Any]:
    holm_p = mult_greater.get("holm")
    bh_p = mult_greater.get("bh")
    sig_holm_10 = bool(_is_finite_num(holm_p) and float(holm_p) < 0.10)
    return {
        "total_log_diff": entry.get("total_log_diff"),
        "wealth_ratio_ci": entry.get("wealth_ratio_ci"),
        "p_value_greater": entry.get("p_value_greater"),
        "holm_p": holm_p,
        "bh_p": bh_p,
        "statistically_significant_holm_10": sig_holm_10,
    }


def _meets_incremental_bar(p: dict[str, Any], ref: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    eq, ret, max_dd, calmar, sharpe = (
        p.get("terminal_equity"), p.get("total_return"), p.get("max_drawdown"),
        p.get("calmar"), p.get("sharpe_annualized"),
    )
    r_eq, r_ret, r_dd, r_calmar, r_sharpe = (
        ref.get("terminal_equity"), ref.get("total_return"), ref.get("max_drawdown"),
        ref.get("calmar"), ref.get("sharpe_annualized"),
    )
    beats_wealth = bool(_is_finite_num(eq) and _is_finite_num(r_eq) and float(eq) > float(r_eq))
    calmar_delta = (
        float(calmar) - float(r_calmar)
        if (_is_finite_num(calmar) and _is_finite_num(r_calmar))
        else None
    )
    sharpe_delta = (
        float(sharpe) - float(r_sharpe)
        if (_is_finite_num(sharpe) and _is_finite_num(r_sharpe))
        else None
    )
    ret_delta = (
        float(ret) - float(r_ret)
        if (_is_finite_num(ret) and _is_finite_num(r_ret))
        else None
    )
    dd_improvement = (
        float(max_dd) - float(r_dd)
        if (_is_finite_num(max_dd) and _is_finite_num(r_dd))
        else None
    )
    risk_adj_override = bool(
        ((calmar_delta is not None and calmar_delta >= 0.15) or (sharpe_delta is not None and sharpe_delta >= 0.15))
        and (ret_delta is not None and ret_delta >= -0.02)
        and (
            (dd_improvement is not None and dd_improvement >= 0.05)
            or (_is_finite_num(eq) and _is_finite_num(r_eq) and float(eq) >= float(r_eq))
        )
    )
    return bool(beats_wealth or risk_adj_override), {
        "beats_wealth": beats_wealth,
        "risk_adj_override": risk_adj_override,
        "calmar_delta": calmar_delta,
        "sharpe_delta": sharpe_delta,
        "ret_delta": ret_delta,
        "dd_improvement": dd_improvement,
    }


def evaluate_promotion_gates(study: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed 9-gate promotion scorecard matching Registry v1.1 Section 6.3 verbatim."""
    portfolios = study.get("portfolios", {})
    comparisons = study.get("comparisons", {})
    vs_spy_map = comparisons.get("vs_spy", {})
    vs_base_map = comparisons.get("vs_base_anchor", {})
    mult = comparisons.get("multiplicity", {})
    mult_spy_g = mult.get("vs_spy_non_stress_greater", {})
    mult_base_g = mult.get("vs_base_anchor_non_stress_greater", {})
    rand_dists = study.get("random_null_distributions", {})
    rand_pcts = study.get("policy_random_percentiles", {})
    wf = study.get("purged_walk_forward", {})
    per_pol_wf_sr = wf.get("per_policy_f2_f4_oos_sharpe", {})
    ovf = study.get("overfitting", {})
    within_20 = ovf.get("within_e_20", {})
    cscv_20 = within_20.get("cscv_pbo", {})
    dsr_20_map = within_20.get("dsr", {})
    cross_68 = ovf.get("cross_program_68", {})
    cross_68_ok = cross_68.get("status") == "ok"
    cross_dsr_map = cross_68.get("dsr", {}) if cross_68_ok else {}

    spy_p = portfolios.get("spy_buy_hold", {})
    passive_p = portfolios.get("passive_btc_eth", {})
    stress_19_p = portfolios.get("e_combo_ABC__slps__friction_2x", {})
    stress_20_p = portfolios.get("e_combo_ABC__slps__delay_1h", {})

    spy_eq = spy_p.get("terminal_equity")
    spy_sr = spy_p.get("sharpe_annualized")
    spy_yearly = spy_p.get("yearly_returns", {})
    spy_ret_2022 = spy_yearly.get("2022")

    passive_eq = passive_p.get("terminal_equity")
    passive_ret = passive_p.get("total_return")
    passive_dd = passive_p.get("max_drawdown")
    passive_sr = passive_p.get("sharpe_annualized")

    # Gate 5: CSCV PBO < 0.25 on both objectives (within Candidate E N=20)
    cscv_sh = cscv_20.get("sharpe", {})
    cscv_lg = cscv_20.get("log_growth", {})
    gate_5_pass = bool(
        cscv_sh.get("status") == "ok"
        and _is_finite_num(cscv_sh.get("pbo"))
        and float(cscv_sh["pbo"]) < 0.25
        and cscv_lg.get("status") == "ok"
        and _is_finite_num(cscv_lg.get("pbo"))
        and float(cscv_lg["pbo"]) < 0.25
    )

    # Gate 8 stress survival helper (#19 and #20 vs SPY & passive BTC/ETH)
    def _stress_beats_benchmarks(sp: dict[str, Any]) -> bool:
        return bool(
            _is_finite_num(sp.get("terminal_equity"))
            and _is_finite_num(sp.get("sharpe_annualized"))
            and _is_finite_num(spy_eq)
            and _is_finite_num(spy_sr)
            and _is_finite_num(passive_eq)
            and _is_finite_num(passive_sr)
            and float(sp["terminal_equity"]) > float(spy_eq)
            and float(sp["sharpe_annualized"]) > float(spy_sr)
            and float(sp["terminal_equity"]) > float(passive_eq)
            and float(sp["sharpe_annualized"]) > float(passive_sr)
        )

    stress_19_ok = _stress_beats_benchmarks(stress_19_p)
    stress_20_ok = _stress_beats_benchmarks(stress_20_p)

    wf_global_sharpe = wf.get("oos_sharpe")
    wf_global_ok = bool(
        wf.get("status") == "ok"
        and _is_finite_num(wf_global_sharpe)
        and float(wf_global_sharpe) > 0.0
    )

    per_policy: dict[str, Any] = {}
    passing_policies: list[str] = []
    needing_dedicated_stress: list[str] = []

    for pname in E_NON_STRESS_POLICIES:
        p = portfolios.get(pname, {})
        arm = "long_spot" if pname.endswith("__long_spot") else "spot_long_perp_short"
        n_camp = p.get("n_base_campaigns")
        ov_act = p.get("overlay_activations")
        eq = p.get("terminal_equity")
        ret = p.get("total_return")
        max_dd = p.get("max_drawdown")
        single_yr_dom = p.get("single_year_dominated")
        yearly_ret = p.get("yearly_returns", {})
        yearly_dd = p.get("yearly_max_drawdown", {})
        miss_slots = p.get("total_missing_funding_slots")
        miss_marks = p.get("total_missing_funding_marks")
        spot_fb_marks = p.get("n_spot_fallback_funding_marks")
        n_causal_viol = p.get("n_causal_violations")
        top5_camp = p.get("top5_campaign_share")
        fee_share = p.get("fee_plus_slip_share_of_gross")
        gross_pnl = p.get("gross_pnl_usd")
        total_fees = p.get("total_fees_usd")
        total_slip = p.get("total_slippage_usd")

        # Gate 1: Minimum active sample
        gate_1 = bool(
            _is_finite_num(n_camp)
            and int(n_camp) >= 25
            and _is_finite_num(ov_act)
            and int(ov_act) >= 10
        )

        # Gate 2: Net excess wealth vs SPY (+ M3 bootstrap transparency)
        vs_spy_entry = vs_spy_map.get(pname, {})
        vs_spy_boot = _boot_detail(vs_spy_entry, mult_spy_g.get(pname, {}))
        spy_log_diff = vs_spy_entry.get("total_log_diff")
        gate_2 = bool(
            _is_finite_num(eq)
            and _is_finite_num(spy_eq)
            and float(eq) > float(spy_eq)
            and _is_finite_num(spy_log_diff)
            and float(spy_log_diff) > 0.0
            and _is_finite_num(max_dd)
            and float(max_dd) > -0.35
        )

        # Gate 3: M9 — Beat passive BTC/ETH (return + MaxDD) & arm-matched random null (single seed + multi-seed median)
        rand_ctrl = "matched_random_htf__long_spot" if arm == "long_spot" else "matched_random_htf__slps"
        rand_single_ret = portfolios.get(rand_ctrl, {}).get("total_return")
        rand_median_ret = rand_dists.get(arm, {}).get("median_total_return")
        gate_3 = bool(
            _is_finite_num(ret)
            and _is_finite_num(passive_ret)
            and float(ret) > float(passive_ret)
            and _is_finite_num(max_dd)
            and _is_finite_num(passive_dd)
            and float(max_dd) > float(passive_dd)
            and _is_finite_num(rand_single_ret)
            and float(ret) > float(rand_single_ret)
            and _is_finite_num(rand_median_ret)
            and float(ret) > float(rand_median_ret)
        )

        # Gate 4: H2 & M7 — Incremental overlay value vs arm-matched base anchor,
        # like-for-like Overlay C placebo (achieved_ratio >= 0.90), and #18 vs AB stack!
        base_name = "htf_trend_only__long_spot" if arm == "long_spot" else "htf_trend_only__slps"
        base_p = portfolios.get(base_name, {})
        beats_base, base_delta = _meets_incremental_bar(p, base_p)
        vs_base_boot = _boot_detail(vs_base_map.get(pname, {}), mult_base_g.get(pname, {}))

        ovc_placebo_ok = True
        ovc_ratio_ok = True
        ovc_placebo_name: str | None = None
        ovc_achieved_ratio: float | None = None
        ovc_placebo_diag: dict[str, Any] | None = None
        if pname in OVERLAY_C_PLACEBO_MAP:
            ovc_placebo_name = OVERLAY_C_PLACEBO_MAP[pname]
            pl_p = portfolios.get(ovc_placebo_name, {})
            ovc_pl_eq = pl_p.get("terminal_equity")
            ovc_placebo_diag = pl_p.get("placebo_match_diagnostics")
            ovc_placebo_ok = bool(
                _is_finite_num(eq) and _is_finite_num(ovc_pl_eq) and float(eq) > float(ovc_pl_eq)
            )
            if isinstance(ovc_placebo_diag, dict):
                tot_tgt = ovc_placebo_diag.get("total_target")
                ach_ratio = ovc_placebo_diag.get("achieved_ratio")
                if _is_finite_num(ach_ratio):
                    ovc_achieved_ratio = float(ach_ratio)
                if _is_finite_num(tot_tgt) and int(tot_tgt) > 0:
                    ovc_ratio_ok = bool(_is_finite_num(ach_ratio) and float(ach_ratio) >= 0.90)
                else:
                    ovc_ratio_ok = True
            else:
                ovc_ratio_ok = False

        beats_ab_ok = True
        ab_delta: dict[str, Any] | None = None
        if pname == _STRESS_PAIRED_POLICY:
            ab_p = portfolios.get(_COMBO_AB_POLICY, {})
            beats_ab_ok, ab_delta = _meets_incremental_bar(p, ab_p)

        gate_4 = bool(beats_base and ovc_placebo_ok and ovc_ratio_ok and beats_ab_ok)

        # Gate 5: CSCV PBO < 0.25 on both objectives
        gate_5 = gate_5_pass

        # Gate 6: M2 — cross-program DSR(100) >= 0.85, status == "ok", dispersion_source == "measured" (fail-closed!)
        dsr_within_entry = dsr_20_map.get(pname, {})
        dsr_cross_entry = cross_dsr_map.get(pname, {}) if cross_68_ok else {}
        dsr_cross_100 = dsr_cross_entry.get("dsr_100")
        gate_6_reason: str | None = None
        if not cross_68_ok:
            gate_6 = False
            gate_6_reason = "missing_cross_program_68_prior_d_returns"
        elif dsr_cross_entry.get("status") != "ok":
            gate_6 = False
            gate_6_reason = f"cross_program_dsr_status_{dsr_cross_entry.get('status', 'missing')}"
        elif dsr_cross_entry.get("dispersion_source") != "measured":
            gate_6 = False
            gate_6_reason = "dispersion_source_not_measured"
        elif not _is_finite_num(dsr_cross_100) or float(dsr_cross_100) < 0.85:
            gate_6 = False
            gate_6_reason = "cross_program_dsr_100_below_0_85"
        else:
            gate_6 = True

        # Gate 7: M1 — Regime stability + BOTH global WF OOS Sharpe > 0 AND per-policy F2–F4 OOS Sharpe > 0
        dd_2022 = yearly_dd.get("2022")
        ret_2022 = yearly_ret.get("2022")
        ret_2023 = yearly_ret.get("2023")
        pol_f2_f4_sr = per_pol_wf_sr.get(pname)
        y2022_dd_ok = bool(_is_finite_num(dd_2022) and float(dd_2022) > -0.35)
        y2022_ret_ok = bool(
            _is_finite_num(ret_2022)
            and (
                float(ret_2022) > -0.10
                or (_is_finite_num(spy_ret_2022) and float(ret_2022) > float(spy_ret_2022))
            )
        )
        y2023_ret_ok = bool(_is_finite_num(ret_2023) and float(ret_2023) > 0.0)
        pol_wf_ok = bool(_is_finite_num(pol_f2_f4_sr) and float(pol_f2_f4_sr) > 0.0)
        gate_7 = bool(
            single_yr_dom is False
            and y2022_dd_ok
            and y2022_ret_ok
            and y2023_ret_ok
            and wf_global_ok
            and pol_wf_ok
        )

        # Gate 8: H1 — Strict per-policy stress evidence (only #18 has pre-registered #19/#20 stress runs!)
        fee_headroom_ok = bool(
            _is_finite_num(ret)
            and float(ret) > 0.0
            and _is_finite_num(gross_pnl)
            and _is_finite_num(total_fees)
            and _is_finite_num(total_slip)
            and float(gross_pnl) > (float(total_fees) + float(total_slip))
        )
        gate_8_reason: str | None = None
        if pname != _STRESS_PAIRED_POLICY:
            gate_8 = False
            gate_8_reason = "no_stress_evidence"
        elif not (stress_19_ok and stress_20_ok and fee_headroom_ok):
            gate_8 = False
            gate_8_reason = "failed_stress_or_fee_headroom"
        else:
            gate_8 = True

        # Gate 9: M4 — Fail-closed campaign-level top5_campaign_share + n_causal_violations == 0
        top5_ok = bool(_is_finite_num(top5_camp) and float(top5_camp) <= 0.65)
        causal_ok = bool(_is_finite_num(n_causal_viol) and int(n_causal_viol) == 0)
        turnover_ok = bool(_is_finite_num(n_camp) and int(n_camp) <= 120)
        fee_share_ok = bool(_is_finite_num(fee_share) and float(fee_share) < 0.35)
        gate_9 = bool(
            _is_finite_num(miss_slots)
            and int(miss_slots) == 0
            and _is_finite_num(miss_marks)
            and int(miss_marks) == 0
            and causal_ok
            and top5_ok
            and turnover_ok
            and fee_share_ok
        )

        gates = {
            "gate_1_min_sample": gate_1,
            "gate_2_vs_spy": gate_2,
            "gate_3_vs_passive_and_random": gate_3,
            "gate_4_overlay_value": gate_4,
            "gate_5_cscv_pbo": gate_5,
            "gate_6_dsr_100": gate_6,
            "gate_7_regime_stability": gate_7,
            "gate_8_stress_survival": gate_8,
            "gate_9_data_and_accounting": gate_9,
        }
        failed = [k for k, v in gates.items() if not v]
        passes_all = len(failed) == 0
        if passes_all:
            passing_policies.append(pname)

        other_gates_pass = all(v for k, v in gates.items() if k != "gate_8_stress_survival")
        if pname != _STRESS_PAIRED_POLICY and other_gates_pass:
            needing_dedicated_stress.append(pname)

        per_policy[pname] = {
            "passes_all": passes_all,
            "gates": gates,
            "failed_gates": failed,
            "gate_reasons": {
                "gate_6_dsr_100": gate_6_reason,
                "gate_8_stress_survival": gate_8_reason,
            },
            "gate_2_vs_spy_boot": vs_spy_boot,
            "gate_4_vs_base_boot": vs_base_boot,
            "diagnostics": {
                "arm": arm,
                "base_anchor": base_name,
                "matched_random_control": rand_ctrl,
                "matched_random_single_ret": rand_single_ret,
                "matched_random_multiseed_median_ret": rand_median_ret,
                "percentile_vs_random_null": rand_pcts.get(pname),
                "ovc_placebo": ovc_placebo_name,
                "ovc_placebo_achieved_ratio": ovc_achieved_ratio,
                "ovc_placebo_ok": ovc_placebo_ok,
                "ovc_ratio_ok": ovc_ratio_ok,
                "beats_ab_ok": beats_ab_ok,
                "ab_delta": ab_delta,
                "n_base_campaigns": n_camp,
                "overlay_activations": ov_act,
                "terminal_equity": eq,
                "max_drawdown": max_dd,
                "calmar_delta_vs_base": base_delta["calmar_delta"],
                "sharpe_delta_vs_base": base_delta["sharpe_delta"],
                "ret_delta_vs_base": base_delta["ret_delta"],
                "dd_improvement_vs_base": base_delta["dd_improvement"],
                "cscv_pbo_sharpe": cscv_sh.get("pbo"),
                "cscv_pbo_log_growth": cscv_lg.get("pbo"),
                "within_e_dsr_20": dsr_within_entry.get("dsr"),
                "within_e_dsr_100": dsr_within_entry.get("dsr_100"),
                "cross_program_dsr_68": dsr_cross_entry.get("dsr"),
                "cross_program_dsr_100": dsr_cross_100,
                "cross_program_dispersion_source": dsr_cross_entry.get("dispersion_source"),
                "dd_2022": dd_2022,
                "ret_2022": ret_2022,
                "ret_2023": ret_2023,
                "wf_global_oos_sharpe": wf_global_sharpe,
                "policy_f2_f4_oos_sharpe": pol_f2_f4_sr,
                "stress_19_ok": stress_19_ok if pname == _STRESS_PAIRED_POLICY else None,
                "stress_20_ok": stress_20_ok if pname == _STRESS_PAIRED_POLICY else None,
                "fee_headroom_ok": fee_headroom_ok,
                "fee_plus_slip_share_of_gross": fee_share,
                "top5_campaign_share": top5_camp,
                "n_causal_violations": n_causal_viol,
                "total_missing_funding_slots": miss_slots,
                "total_missing_funding_marks": miss_marks,
                "n_spot_fallback_funding_marks": spot_fb_marks,
            },
        }

    verdict = "PROMOTE_TO_PROPOSAL" if len(passing_policies) >= 1 else "REJECT_IN_DEVELOPMENT"
    return {
        "verdict": verdict,
        "passing_policies": passing_policies,
        "policies_passing_gates_1_7_9_needing_dedicated_stress": needing_dedicated_stress,
        "n_passing": len(passing_policies),
        "n_evaluated": len(E_NON_STRESS_POLICIES),
        "per_policy": per_policy,
    }


def _fmt_pct(val: Any, digits: int = 2) -> str:
    return f"{float(val) * 100:.{digits}f}%" if _is_finite_num(val) else "—"


def _fmt_num(val: Any, digits: int = 2) -> str:
    return f"{float(val):.{digits}f}" if _is_finite_num(val) else "—"


def _fmt_usd(val: Any) -> str:
    return f"${float(val):,.0f}" if _is_finite_num(val) else "—"


def _fmt_ci(ci: Any) -> str:
    if isinstance(ci, (list, tuple)) and len(ci) == 2 and _is_finite_num(ci[0]) and _is_finite_num(ci[1]):
        return f"[{float(ci[0]):.3f}, {float(ci[1]):.3f}]"
    return "—"


def render_dev_report(study: dict[str, Any], *, study_dir: Path | None = None) -> str:
    """Render a crisp institutional Markdown report for Candidate E v1 development study."""
    win = study.get("window", {})
    portfolios = study.get("portfolios", {})
    gates = study.get("promotion_gates", {})
    wf = study.get("purged_walk_forward", {})
    ovf = study.get("overfitting", {})
    comps = study.get("comparisons", {})
    rand_dists = study.get("random_null_distributions", {})
    rand_pcts = study.get("policy_random_percentiles", {})

    lines: list[str] = [
        "# Candidate E Development Study Report (v1)",
        "",
        f"> **Verdict:** **`{gates.get('verdict', 'UNKNOWN')}`** "
        f"({gates.get('n_passing', 0)}/{gates.get('n_evaluated', 18)} non-stress policies passed all 9 gates)",
        f"> **Development Window:** `{win.get('active_start_date', win.get('start'))}` – "
        f"`{win.get('active_end_date', win.get('end'))}` ({win.get('n_spy_sessions', 0)} NYSE sessions)",
        "> **Holdout Firewall:** `2024-01-01+` strictly sealed and untouched.",
    ]
    need_stress = gates.get("policies_passing_gates_1_7_9_needing_dedicated_stress", [])
    if need_stress:
        lines.append(
            "> **Policies Passing Gates 1–7 & 9 (Need Dedicated Stress Runs):** "
            + ", ".join(f"`{p}`" for p in need_stress)
        )
    if study_dir is not None:
        lines.append(f"> **Study Artifact Dir:** `{study_dir}`")

    lines.extend(["", "## 1. Contest Table (20 Frozen Policies + Controls & Like-for-Like Placebos)", ""])
    lines.append(
        "| Policy | Equity | Total Ret | CAGR | MaxDD | Sharpe | Calmar | Trades | OvAct | "
        "Fee+Slip/Gross | Top5 Camp | Rand Pct | 2022 | 2023 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    ordered_names = [*E_TRIAL_POLICIES, *CONTROL_POLICIES]
    for name in ordered_names:
        p = portfolios.get(name)
        if not p:
            continue
        yr = p.get("yearly_returns", {})
        n_tr = p.get("n_base_campaigns", p.get("n_trades", 0))
        if name == "spy_buy_hold":
            n_tr = 0
        rpct = _fmt_num(rand_pcts.get(name), 1) + "%" if _is_finite_num(rand_pcts.get(name)) else "—"
        lines.append(
            f"| `{name}` | {_fmt_usd(p.get('terminal_equity'))} | {_fmt_pct(p.get('total_return'))} | "
            f"{_fmt_pct(p.get('cagr'))} | {_fmt_pct(p.get('max_drawdown'))} | "
            f"{_fmt_num(p.get('sharpe_annualized'))} | {_fmt_num(p.get('calmar'))} | "
            f"{n_tr} | {p.get('overlay_activations', '—')} | "
            f"{_fmt_pct(p.get('fee_plus_slip_share_of_gross'), 1)} | "
            f"{_fmt_pct(p.get('top5_campaign_share'), 1)} | {rpct} | "
            f"{_fmt_pct(yr.get('2022'), 1)} | {_fmt_pct(yr.get('2023'), 1)} |"
        )

    if rand_dists:
        lines.extend(["", "### Multi-Seed Arm-Matched Random Null Distributions", ""])
        lines.append("| Arm | Seeds | Min Ret | Median Ret | P90 Ret | Max Ret | Mean Drawn | Min Drawn |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm_name, dinfo in rand_dists.items():
            lines.append(
                f"| `{arm_name}` | {dinfo.get('n_seeds', 0)} | {_fmt_pct(dinfo.get('min_total_return'))} | "
                f"{_fmt_pct(dinfo.get('median_total_return'))} | {_fmt_pct(dinfo.get('p90_total_return'))} | "
                f"{_fmt_pct(dinfo.get('max_total_return'))} | {_fmt_pct(dinfo.get('mean_drawn_ratio'), 1)} | "
                f"{_fmt_pct(dinfo.get('min_drawn_ratio'), 1)} |"
            )

    lines.extend(["", "## 2. Ablation Deltas & Paired Bootstrap Transparency (Gates 2 & 4)", ""])
    lines.append(
        "| Policy | Base Anchor | Δ Ret (pp) | Δ MaxDD (pp) | Δ SR | "
        "vs SPY WR CI | vs SPY Holm p (>) | vs Base WR CI | vs Base Holm p (>) | UTC p (2s) |"
    )
    lines.append("|---|---|---:|---:|---:|---|---:|---|---:|---:|")
    vs_base_utc = comps.get("vs_base_anchor_daily_utc", {})
    per_pol_gates = gates.get("per_policy", {})
    for name in E_NON_STRESS_POLICIES:
        p = portfolios.get(name, {})
        base_name = "htf_trend_only__long_spot" if name.endswith("__long_spot") else "htf_trend_only__slps"
        bp = portfolios.get(base_name, {})
        d_ret = (
            (float(p["total_return"]) - float(bp["total_return"])) * 100.0
            if (_is_finite_num(p.get("total_return")) and _is_finite_num(bp.get("total_return")))
            else None
        )
        d_dd = (
            (float(p["max_drawdown"]) - float(bp["max_drawdown"])) * 100.0
            if (_is_finite_num(p.get("max_drawdown")) and _is_finite_num(bp.get("max_drawdown")))
            else None
        )
        d_sr = (
            float(p["sharpe_annualized"]) - float(bp["sharpe_annualized"])
            if (_is_finite_num(p.get("sharpe_annualized")) and _is_finite_num(bp.get("sharpe_annualized")))
            else None
        )
        g_rec = per_pol_gates.get(name, {})
        spy_b = g_rec.get("gate_2_vs_spy_boot", {})
        base_b = g_rec.get("gate_4_vs_base_boot", {})
        lines.append(
            f"| `{name}` | `{base_name}` | {_fmt_num(d_ret, 2)} | {_fmt_num(d_dd, 2)} | {_fmt_num(d_sr, 2)} | "
            f"{_fmt_ci(spy_b.get('wealth_ratio_ci'))} | {_fmt_num(spy_b.get('holm_p'), 4)} | "
            f"{_fmt_ci(base_b.get('wealth_ratio_ci'))} | {_fmt_num(base_b.get('holm_p'), 4)} | "
            f"{_fmt_num(vs_base_utc.get(name, {}).get('p_value_two_sided'), 4)} |"
        )

    lines.extend(["", "## 3. Overlay D `no_be` vs. `be_stop` Head-to-Head Ablation", ""])
    lines.append("| Comparison | Ann Log Diff | Total Return Gap (pp) | Wealth Ratio | p-value (2s) |")
    lines.append("|---|---:|---:|---:|---:|")
    ovd_ab = comps.get("overlay_d_be_ablation", {})
    for key, label in (
        ("tp20_be_vs_nobe", "`D2 (TP 2.0R, BE)` vs `D1 (TP 2.0R, no BE)`"),
        ("tp15_be_vs_nobe", "`D4 (TP 1.5R, BE)` vs `D3 (TP 1.5R, no BE)`"),
    ):
        row = ovd_ab.get(key, {})
        lines.append(
            f"| {label} | {_fmt_num(row.get('ann_log_diff'), 4)} | "
            f"{_fmt_num(row.get('total_return_gap_pp'), 2)} | "
            f"{_fmt_num(row.get('wealth_ratio'), 3)} | "
            f"{_fmt_num(row.get('p_value_two_sided'), 4)} |"
        )

    lines.extend(["", "## 4. 4-Fold Purged Walk-Forward Stability Audit", ""])
    lines.append(
        f"- **Mode:** `{wf.get('fold_mode')}` · **Purge/Embargo:** `{wf.get('purge_embargo_days', 7)}` calendar days "
        f"(min realized gap: `{_fmt_num(wf.get('min_purge_gap_days'), 1)}` days)"
    )
    lines.append(
        f"- **Concatenated OOS:** Return `{_fmt_pct(wf.get('oos_total_return'))}`, "
        f"Sharpe `{_fmt_num(wf.get('oos_sharpe'))}`, MaxDD `{_fmt_pct(wf.get('oos_max_drawdown'))}`, "
        f"Excess vs Base SLPS `{_fmt_num(wf.get('oos_excess_vs_base_slps_pp'), 2)} pp`, "
        f"Excess vs SPY `{_fmt_num(wf.get('oos_excess_vs_spy_pp'), 2)} pp`"
    )
    lines.extend(["", "| Fold | Train Window | OOS Window | Purge (d) | Selected Policy | IS SR | OOS SR | OOS Ret |", "|---|---|---|---:|---|---:|---:|---:|"])
    for f in wf.get("folds", []):
        lines.append(
            f"| `{f.get('fold')}` | `{f.get('train_start_date', '—')}..{f.get('train_end_date', '—')}` | "
            f"`{f.get('oos_start_date', '—')}..{f.get('oos_end_date', '—')}` | "
            f"{_fmt_num(f.get('purge_gap_days'), 1)} | `{f.get('selected_policy', '—')}` | "
            f"{_fmt_num(f.get('is_sharpe'), 2)} | {_fmt_num(f.get('oos_sharpe'), 2)} | "
            f"{_fmt_pct(f.get('oos_total_return'))} |"
        )

    lines.extend(["", "## 5. Overfitting Gates (CSCV PBO & DSR)", ""])
    w20 = ovf.get("within_e_20", {})
    n18 = ovf.get("non_stress_18", {})
    c68 = ovf.get("cross_program_68", {})
    lines.append("| Scope | N Trials | Non-Deg Disp Cols | CSCV PBO (SR) | CSCV PBO (LogG) | Top Policy | Top DSR(N) | Top DSR(100) |")
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|")
    for label, blk in (
        ("Within Candidate E (all)", w20),
        ("Non-Stress Only", n18),
        ("Cross-Program (D v1+v2 + E)", c68),
    ):
        if blk.get("status") == "not_provided":
            lines.append(f"| {label} | — | — | not provided | not provided | — | — | — |")
            continue
        cp = blk.get("cscv_pbo", {})
        hi = blk.get("highest_sharpe_policy")
        hi_dsr = blk.get("highest_sharpe_dsr", {})
        lines.append(
            f"| {label} | {blk.get('n_trials', '—')} | {blk.get('n_non_degenerate_dispersion_cols', '—')} | "
            f"{_fmt_pct(cp.get('sharpe', {}).get('pbo'), 1)} | "
            f"{_fmt_pct(cp.get('log_growth', {}).get('pbo'), 1)} | "
            f"`{hi or '—'}` | {_fmt_pct(hi_dsr.get('dsr'), 1)} | {_fmt_pct(hi_dsr.get('dsr_100'), 1)} |"
        )

    lines.extend(["", "## 6. Automated 9-Gate Promotion Scorecard", ""])
    lines.append("| Policy | G1 | G2 | G3 | G4 | G5 | G6 | G7 | G8 | G9 | Verdict | F2–F4 SR | Notes |")
    lines.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|---:|---|")
    for pname in E_NON_STRESS_POLICIES:
        rec = per_pol_gates.get(pname, {})
        g = rec.get("gates", {})
        diag = rec.get("diagnostics", {})
        reasons = rec.get("gate_reasons", {})
        marks = ["PASS" if g.get(k) else "FAIL" for k in (
            "gate_1_min_sample",
            "gate_2_vs_spy",
            "gate_3_vs_passive_and_random",
            "gate_4_overlay_value",
            "gate_5_cscv_pbo",
            "gate_6_dsr_100",
            "gate_7_regime_stability",
            "gate_8_stress_survival",
            "gate_9_data_and_accounting",
        )]
        notes = [r for r in (reasons.get("gate_6_dsr_100"), reasons.get("gate_8_stress_survival")) if r]
        verdict_cell = "PASS" if rec.get("passes_all") else "FAIL"
        lines.append(
            f"| `{pname}` | " + " | ".join(marks) + f" | **{verdict_cell}** | "
            f"{_fmt_num(diag.get('policy_f2_f4_oos_sharpe'), 2)} | {', '.join(notes) or '—'} |"
        )

    return "\n".join(lines) + "\n"


def _e_study_code_hashes() -> dict[str, str]:
    """L10: Full SHA-256 hash manifest across all Candidate E + shared Candidate D modules & registry."""
    pkg_dir = Path(__file__).resolve().parent
    files = [
        pkg_dir / "e_bars.py",
        pkg_dir / "e_overlays.py",
        pkg_dir / "e_sim.py",
        pkg_dir / "e_study.py",
        pkg_dir / "d_sim.py",
        pkg_dir / "d_stats.py",
        pkg_dir / "d_spy.py",
        pkg_dir / "d_archive.py",
        pkg_dir / "d_study.py",
        pkg_dir / "d_v2_signals.py",
        pkg_dir / "d_v2_study.py",
        pkg_dir / "d_events.py",
        pkg_dir / "d_funding.py",
        pkg_dir / "d_bars.py",
        pkg_dir / "d_coverage.py",
        pkg_dir / "d_votes.py",
        Path(__file__).resolve().parents[2] / "docs" / "candidate_e_htf_overlay_registry.md",
    ]
    return {p.name: digest(p.read_bytes()) for p in files}


def _load_verified_d_returns(study_dir: Path, expected_cols: int, label: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    sdir = Path(study_dir)
    results_path = sdir / "study_results.json"
    returns_path = sdir / "returns_matrix.csv"
    manifest_path = sdir / "manifest.json"

    sres = json.loads(results_path.read_text())
    trial_cols = list(sres["overfitting"]["trial_columns"])
    if len(trial_cols) != expected_cols:
        raise ValueError(f"expected {expected_cols} {label} trial_columns in {results_path}, got {len(trial_cols)}")

    manifest_outputs: dict[str, Any] | None = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        outputs = manifest.get("outputs", {})
        manifest_outputs = outputs
        if "study_results.json" in outputs and digest(results_path.read_bytes()) != outputs["study_results.json"]:
            raise ValueError(f"{label} study_results.json checksum mismatch in {sdir}")
        if "returns_matrix.csv" in outputs and digest(returns_path.read_bytes()) != outputs["returns_matrix.csv"]:
            raise ValueError(f"{label} returns_matrix.csv checksum mismatch in {sdir}")

    ret_df = pd.read_csv(returns_path, index_col="timestamp_ms")
    ret_df.index = ret_df.index.astype("int64")
    missing = [c for c in trial_cols if c not in ret_df.columns]
    if missing:
        raise ValueError(f"{label} returns_matrix.csv missing trial_columns: {missing}")

    selected = ret_df[trial_cols].copy()
    prov = {
        "study_dir": str(sdir),
        "n_trials": len(trial_cols),
        "study_results_hash": digest(results_path.read_bytes()),
        "returns_matrix_hash": digest(returns_path.read_bytes()),
        "manifest_outputs": manifest_outputs,
    }
    return selected, prov


def run_e_and_save(
    root: Path,
    event_v2_run_dir: Path,
    *,
    d_v1_study_dir: Path | None = None,
    d_v2_study_dir: Path | None = None,
    out_dir: Path | None = None,
    spy_cutoff_ms: int | None = None,
    allow_eval: bool = False,
    n_boot: int = 5000,
    block_len: int = 10,
    n_random_seeds: int = 200,
    seed: int = 42,
) -> Path:
    """Load pinned archive & events_v2 inputs, run Candidate E study, and persist atomically."""
    root_path = Path(root)
    run_dir = Path(event_v2_run_dir)
    event_manifest = json.loads((run_dir / "manifest.json").read_text())

    start = date.fromisoformat(event_manifest["start"])
    end = date.fromisoformat(event_manifest["end"])
    if not allow_eval and end >= DEV_EVAL_CUTOFF_DATE:
        raise ValueError("only development dates through 2023 permitted without allow_eval")

    archive_cutoff_ms = int(event_manifest["archive_cutoff_ms"])
    events_path = run_dir / "events.parquet"
    if "output_hash" not in event_manifest or not event_manifest["output_hash"]:
        raise ValueError(f"event manifest missing mandatory output_hash in {run_dir}")
    events_hash = digest(events_path.read_bytes())
    if events_hash != event_manifest["output_hash"]:
        raise ValueError(f"events.parquet checksum mismatch in {run_dir}")
    events_v2_df = pd.read_parquet(events_path)
    overlay_c_triggers = e_overlays.extract_overlay_c_triggers(events_v2_df)

    prior_d_returns_df: pd.DataFrame | None = None
    prior_d_prov: dict[str, Any] = {}
    if (d_v1_study_dir is None) != (d_v2_study_dir is None):
        raise ValueError("both d_v1_study_dir and d_v2_study_dir must be provided together")
    if d_v1_study_dir is not None and d_v2_study_dir is not None:
        v1_df, v1_prov = _load_verified_d_returns(Path(d_v1_study_dir), 24, "d_v1")
        v2_df, v2_prov = _load_verified_d_returns(Path(d_v2_study_dir), 24, "d_v2")
        if not v1_df.index.equals(v2_df.index):
            raise ValueError("d_v1 and d_v2 returns_matrix.csv timestamp_ms indices do not match")
        prior_d_returns_df = pd.concat([v1_df.add_prefix("v1::"), v2_df.add_prefix("v2::")], axis=1)
        prior_d_prov = {"d_v1": v1_prov, "d_v2": v2_prov}

    htf_raw, bars_5m, funding, market_meta = e_bars.build_htf_frames(
        root_path, start, end, archive_cutoff_ms, allow_eval=allow_eval,
    )
    htf_frames = e_overlays.enrich_htf_frames(htf_raw, funding)

    spy_cutoff = now_ms() if spy_cutoff_ms is None else spy_cutoff_ms
    spy_rows, spy_prov = d_spy.load_spy(
        root_path, start, end, spy_cutoff, allow_eval=allow_eval,
    )

    study = run_e_study(
        htf_frames,
        bars_5m,
        funding,
        spy_rows,
        overlay_c_triggers=overlay_c_triggers,
        start=start,
        end=end,
        prior_d_returns_df=prior_d_returns_df,
        allow_eval=allow_eval,
        seed=seed,
        n_boot=n_boot,
        block_len=block_len,
        n_random_seeds=n_random_seeds,
    )
    frames = study.pop("_frames")
    returns_matrix_df: pd.DataFrame = frames["returns_matrix_df"]
    equity_curves_df: pd.DataFrame = frames["equity_curves_df"]
    equity_daily_utc_df: pd.DataFrame = frames["equity_daily_utc_df"]

    target = Path(out_dir) if out_dir is not None else (DEFAULT_STUDIES_ROOT / f"{start}-{end}-{now_ms()}")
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
        daily_utc_path = stage / "equity_daily_utc.csv"
        manifest_path = stage / "manifest.json"

        results_path.write_text(json.dumps(study, indent=2, sort_keys=True, allow_nan=False))
        returns_matrix_df.to_csv(returns_path, index=True)
        equity_curves_df.to_csv(equity_path, index=True)
        equity_daily_utc_df.to_csv(daily_utc_path, index=True)

        outputs_hashes = {
            "study_results.json": digest(results_path.read_bytes()),
            "returns_matrix.csv": digest(returns_path.read_bytes()),
            "equity_curves.csv": digest(equity_path.read_bytes()),
            "equity_daily_utc.csv": digest(daily_utc_path.read_bytes()),
        }
        manifest = d_study._json_safe({
            "track": "candidate_e",
            "version": "v1",
            "start": start.isoformat(),
            "end": end.isoformat(),
            "allow_eval": bool(allow_eval),
            "event_v2_run_dir": str(run_dir),
            "input_hashes": {
                "events_v2_parquet": events_hash,
                "prior_d": prior_d_prov or None,
            },
            "archive_cutoff_ms": archive_cutoff_ms,
            "spy_cutoff_ms": spy_cutoff,
            "params": {
                "seed": seed,
                "n_boot": n_boot,
                "block_len": block_len,
                "n_random_seeds": n_random_seeds,
            },
            "files": _e_study_code_hashes(),
            "spy_provenance": spy_prov,
            "market_data_diagnostics": market_meta.get("diagnostics", {}),
            "market_data_sources_count": len(market_meta.get("sources", {})),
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

    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_v2_run_dir", type=Path, help="Published v2 event run directory")
    parser.add_argument("--d-v1-study-dir", type=Path, default=None)
    parser.add_argument("--d-v2-study-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--spy-cutoff", type=int, default=None)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--block-len", type=int, default=10)
    parser.add_argument("--n-random-seeds", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument("--allow-eval", action="store_true")
    args = parser.parse_args(argv)

    out = run_e_and_save(
        args.root,
        args.event_v2_run_dir,
        d_v1_study_dir=args.d_v1_study_dir,
        d_v2_study_dir=args.d_v2_study_dir,
        out_dir=args.out_dir,
        spy_cutoff_ms=args.spy_cutoff,
        allow_eval=args.allow_eval,
        n_boot=args.n_boot,
        block_len=args.block_len,
        n_random_seeds=args.n_random_seeds,
        seed=args.seed,
    )
    if args.report_out is not None:
        study = json.loads((out / "study_results.json").read_text())
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(render_dev_report(study, study_dir=out))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
