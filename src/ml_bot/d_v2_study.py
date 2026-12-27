"""Candidate D v2 frozen development study orchestrator."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import d_sim, d_spy, d_stats, d_study
from .d_archive import ROOT, digest, now_ms

__all__ = [
    "DEV_EVAL_CUTOFF_DATE",
    "WARMUP_SLOTS",
    "INITIAL_CAPITAL",
    "V2_TRIAL_POLICIES",
    "build_htf_trend_only_events",
    "invert_events_for_fade",
    "run_v2_study",
    "run_v2_and_save",
    "main",
]

DEV_EVAL_CUTOFF_DATE = date(2024, 1, 1)
WARMUP_SLOTS = 2880
INITIAL_CAPITAL = 100_000.0
FIVE_MIN_MS = 300_000
HOLD_24H_MS = 24 * 3_600_000
HOLD_72H_MS = 72 * 3_600_000
DELAY_30M_MS = 1_800_000

V2_EVENT_ARMS: tuple[d_sim.Arm, ...] = ("spot_long_perp_short", "long_spot")
V2_INDIVIDUAL_TAGS: tuple[str, ...] = ("flow", "absorption", "buildup", "release", "sequence", "cross_raw")
V2_BARRIER_PCTS: tuple[tuple[str, float], ...] = (("1.5%", 0.015), ("2.5%", 0.025))
V2_BARRIER_BUCKETS: tuple[str, ...] = ("single", "two_plus", "triple", "any_signal")
V2_CONDITION_SLICES: tuple[str, ...] = (
    "in_favorable_half",
    "htf_aligned",
    "funding_favorable",
    "loc_and_htf",
)


@dataclass(frozen=True)
class PolicySpec:
    """Pre-registered Candidate D v2 strategy policy specification."""

    name: str
    bucket: str  # "single" | "two_plus" | "triple" | "any_signal"
    arm: d_sim.Arm
    hold_ms: int = HOLD_24H_MS
    cond: str | None = None  # None | "loc" | "htf" | "loc_htf" | "funding"
    fade: bool = False
    fee_bps: float = 5.0
    slippage_bps: float = 5.0
    extra_delay_ms: int = 0


V2_POLICY_SPECS: tuple[PolicySpec, ...] = (
    # Block 1: Core confirmation (follow, 24h, 6 policies)
    PolicySpec("v2_single__slps", "single", "spot_long_perp_short"),
    PolicySpec("v2_two_plus__slps", "two_plus", "spot_long_perp_short"),
    PolicySpec("v2_triple__slps", "triple", "spot_long_perp_short"),
    PolicySpec("v2_any__slps", "any_signal", "spot_long_perp_short"),
    PolicySpec("v2_single__long_spot", "single", "long_spot"),
    PolicySpec("v2_two_plus__long_spot", "two_plus", "long_spot"),
    # Block 2: Conditioned confirmation (follow, 24h, 7 policies)
    PolicySpec("v2_two_plus_loc__slps", "two_plus", "spot_long_perp_short", cond="loc"),
    PolicySpec("v2_two_plus_htf__slps", "two_plus", "spot_long_perp_short", cond="htf"),
    PolicySpec("v2_two_plus_htf__long_spot", "two_plus", "long_spot", cond="htf"),
    PolicySpec("v2_two_plus_loc_htf__slps", "two_plus", "spot_long_perp_short", cond="loc_htf"),
    PolicySpec("v2_two_plus_funding__slps", "two_plus", "spot_long_perp_short", cond="funding"),
    PolicySpec("v2_any_htf__slps", "any_signal", "spot_long_perp_short", cond="htf"),
    PolicySpec("v2_any_htf__long_spot", "any_signal", "long_spot", cond="htf"),
    # Block 3: Lower-turnover 72h hold (follow, 5 policies)
    PolicySpec("v2_two_plus_72h__slps", "two_plus", "spot_long_perp_short", hold_ms=HOLD_72H_MS),
    PolicySpec("v2_two_plus_72h__long_spot", "two_plus", "long_spot", hold_ms=HOLD_72H_MS),
    PolicySpec("v2_two_plus_htf_72h__slps", "two_plus", "spot_long_perp_short", hold_ms=HOLD_72H_MS, cond="htf"),
    PolicySpec("v2_two_plus_htf_72h__long_spot", "two_plus", "long_spot", hold_ms=HOLD_72H_MS, cond="htf"),
    PolicySpec("v2_any_htf_72h__long_spot", "any_signal", "long_spot", hold_ms=HOLD_72H_MS, cond="htf"),
    # Block 4: Contrarian / Fade hypothesis (fade, SLPS, 4 policies)
    PolicySpec("v2_fade_single_24h__slps", "single", "spot_long_perp_short", hold_ms=HOLD_24H_MS, fade=True),
    PolicySpec("v2_fade_two_plus_24h__slps", "two_plus", "spot_long_perp_short", hold_ms=HOLD_24H_MS, fade=True),
    PolicySpec("v2_fade_two_plus_72h__slps", "two_plus", "spot_long_perp_short", hold_ms=HOLD_72H_MS, fade=True),
    PolicySpec(
        "v2_fade_two_plus_htf_24h__slps",
        "two_plus",
        "spot_long_perp_short",
        hold_ms=HOLD_24H_MS,
        cond="htf",
        fade=True,
    ),
    # Block 5: Friction & delay stresses on v2_two_plus_htf__slps (2 policies)
    PolicySpec(
        "v2_two_plus_htf__slps__friction_2x",
        "two_plus",
        "spot_long_perp_short",
        cond="htf",
        fee_bps=10.0,
        slippage_bps=10.0,
    ),
    PolicySpec(
        "v2_two_plus_htf__slps__delay_30m",
        "two_plus",
        "spot_long_perp_short",
        cond="htf",
        extra_delay_ms=DELAY_30M_MS,
    ),
)

V2_TRIAL_POLICIES: tuple[str, ...] = tuple(spec.name for spec in V2_POLICY_SPECS)


def build_htf_trend_only_events(events_v2_df: pd.DataFrame) -> pd.DataFrame:
    """Build pure causal 7-day HTF SMA trend-following ablation events.

    Uses only ``htf_trend`` on non-warmup eligible rows (suppressing warmup where
    ``bucket == "unavailable"`` in ``events_v2_df``), mapping ``"up" -> "long"``
    and ``"down" -> "short"`` and emitting ``event = True`` on every directional
    eligible bar so fixed-hold simulation re-enters immediately whenever flat.
    """
    required = {"open_ms", "end_ms", "model_available_ms", "symbol", "htf_trend", "bucket"}
    missing = required - set(events_v2_df.columns)
    if missing:
        raise ValueError(f"events_v2_df missing required columns: {sorted(missing)}")

    out = events_v2_df.copy()
    bucket_str = out["bucket"].astype(str)
    trend_str = out["htf_trend"].astype(str)

    eligible = bucket_str != "unavailable"
    is_up = eligible & (trend_str == "up")
    is_down = eligible & (trend_str == "down")
    is_dir = is_up | is_down

    out["direction"] = np.where(is_up, "long", np.where(is_down, "short", "unavailable"))
    out["votes"] = np.where(is_dir, 1, 0).astype("int64")
    out["bucket"] = np.where(is_dir, "single", "unavailable")
    out["two_plus"] = False
    out["event"] = is_dir.astype(bool)
    out["reason"] = np.where(
        is_up,
        "htf_trend_only_long",
        np.where(is_down, "htf_trend_only_short", "unavailable"),
    )
    out["htf_aligned"] = is_dir.astype(bool)
    return out


def invert_events_for_fade(events_v2_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy flipping ``long <-> short`` and recomputing ``htf_aligned``."""
    if "direction" not in events_v2_df.columns:
        raise ValueError("events_v2_df must contain 'direction'")

    out = events_v2_df.copy()
    dir_series = out["direction"].astype(str)
    out["direction"] = dir_series.map(lambda d: "short" if d == "long" else ("long" if d == "short" else d))

    if "htf_trend" in out.columns:
        trend = out["htf_trend"].astype(str)
        faded_dir = out["direction"].astype(str)
        out["htf_aligned"] = (
            ((faded_dir == "long") & (trend == "up"))
            | ((faded_dir == "short") & (trend == "down"))
        ).astype(bool)

    return out


def _v2_policy_mask(df: pd.DataFrame, spec: PolicySpec, active_time_mask: pd.Series) -> pd.Series:
    is_event = df["event"].astype(bool) & df["direction"].isin(["long", "short"])
    if spec.bucket == "single":
        bucket_mask = df["bucket"] == "single"
    elif spec.bucket == "two_plus":
        two_plus = df["two_plus"].astype(bool) if "two_plus" in df.columns else (df["votes"].astype(int) >= 2)
        bucket_mask = two_plus
    elif spec.bucket == "triple":
        bucket_mask = df["bucket"] == "triple"
    elif spec.bucket == "any_signal":
        bucket_mask = df["votes"].astype(int) >= 1
    else:
        raise ValueError(f"unknown bucket: {spec.bucket!r}")

    mask = is_event & bucket_mask & active_time_mask

    if spec.cond is None:
        return mask
    if spec.cond == "loc":
        return mask & df["in_favorable_half"].astype(bool)
    if spec.cond == "htf":
        return mask & df["htf_aligned"].astype(bool)
    if spec.cond == "loc_htf":
        return mask & df["in_favorable_half"].astype(bool) & df["htf_aligned"].astype(bool)
    if spec.cond == "funding":
        return mask & df["funding_favorable"].astype(bool)
    raise ValueError(f"unknown conditioning mode: {spec.cond!r}")


def _conditioning_summary(active_events_df: pd.DataFrame) -> dict[str, Any]:
    triggers = active_events_df[
        active_events_df["event"].astype(bool) & active_events_df["direction"].isin(["long", "short"])
    ].copy()

    def _counts_for(sub: pd.DataFrame) -> dict[str, Any]:
        n = int(len(sub))
        if n == 0:
            return {
                "n_triggers": 0,
                "in_favorable_half": 0,
                "htf_aligned": 0,
                "funding_favorable": 0,
                "in_favorable_half_and_htf_aligned": 0,
                "in_favorable_half_rate": None,
                "htf_aligned_rate": None,
                "funding_favorable_rate": None,
            }
        loc = int(sub["in_favorable_half"].astype(bool).sum())
        htf = int(sub["htf_aligned"].astype(bool).sum())
        fnd = int(sub["funding_favorable"].astype(bool).sum())
        loc_htf = int((sub["in_favorable_half"].astype(bool) & sub["htf_aligned"].astype(bool)).sum())
        return {
            "n_triggers": n,
            "in_favorable_half": loc,
            "htf_aligned": htf,
            "funding_favorable": fnd,
            "in_favorable_half_and_htf_aligned": loc_htf,
            "in_favorable_half_rate": d_study._finite_or_none(loc / n),
            "htf_aligned_rate": d_study._finite_or_none(htf / n),
            "funding_favorable_rate": d_study._finite_or_none(fnd / n),
        }

    by_bucket: dict[str, Any] = {}
    for b in ("single", "pair", "triple", "two_plus", "any_signal"):
        if b == "two_plus":
            sub = triggers[triggers["bucket"].isin(["pair", "triple"])]
        elif b == "any_signal":
            sub = triggers[triggers["bucket"].isin(["single", "pair", "triple"])]
        else:
            sub = triggers[triggers["bucket"] == b]
        by_bucket[b] = _counts_for(sub)

    htf_trend_counts = (
        {str(k): int(v) for k, v in active_events_df["htf_trend"].value_counts(dropna=False).items()}
        if "htf_trend" in active_events_df.columns and not active_events_df.empty
        else {}
    )
    prior_funding_finite = (
        int(pd.to_numeric(active_events_df["prior_funding_rate"], errors="coerce").notna().sum())
        if "prior_funding_rate" in active_events_df.columns and not active_events_df.empty
        else 0
    )

    conditioned_episodes: dict[str, Any] = {}
    tp_trig = triggers[triggers["bucket"].isin(["pair", "triple"])]
    cond_subsets = {
        "two_plus_loc": tp_trig[tp_trig["in_favorable_half"].astype(bool)],
        "two_plus_htf": tp_trig[tp_trig["htf_aligned"].astype(bool)],
        "two_plus_loc_htf": tp_trig[tp_trig["in_favorable_half"].astype(bool) & tp_trig["htf_aligned"].astype(bool)],
        "two_plus_funding": tp_trig[tp_trig["funding_favorable"].astype(bool)],
        "any_htf": triggers[triggers["htf_aligned"].astype(bool)],
    }
    for cname, cframe in cond_subsets.items():
        de = d_stats.decluster_episodes(cframe, horizon_ms=HOLD_24H_MS, min_episodes=100)
        conditioned_episodes[cname] = {
            "raw_triggers": de["raw_triggers"],
            "joint_episodes": de["joint_episodes"],
            "per_symbol_episodes": de["per_symbol_episodes"],
            "inconclusive_sample": de["inconclusive_sample"],
        }

    return {
        "all_triggers": _counts_for(triggers),
        "by_bucket": by_bucket,
        "htf_trend_row_counts": htf_trend_counts,
        "prior_funding_finite_rows": prior_funding_finite,
        "conditioned_episodes": conditioned_episodes,
    }


def _run_v2_event_study_section(
    events_df: pd.DataFrame,
    active_events_df: pd.DataFrame,
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
    window_start_ms: int,
    window_end_ms: int,
) -> dict[str, Any]:
    horizons_ms = tuple(h for _, h in d_study.HORIZONS)
    tag_active_frames: dict[str, pd.DataFrame] = {}
    for tag in V2_INDIVIDUAL_TAGS:
        tag_df = d_study._build_tag_events(events_df, tag)
        if not tag_df.empty:
            tag_df = tag_df[
                (tag_df["model_available_ms"] >= window_start_ms)
                & (tag_df["model_available_ms"] <= window_end_ms)
                & tag_df["event"].astype(bool)
            ].copy()
        tag_active_frames[tag] = tag_df

    cond_lookup = active_events_df[
        ["symbol", "open_ms", "in_favorable_half", "htf_aligned", "funding_favorable"]
    ].drop_duplicates(subset=["symbol", "open_ms"], keep="first")

    out: dict[str, Any] = {}
    for arm in V2_EVENT_ARMS:
        cfg = d_sim.SimConfig(arm=arm)
        ev_df = d_sim.evaluate_events(
            active_events_df, bars_5m, funding, cfg, horizons_ms=horizons_ms, only_triggers=True,
        )
        if not ev_df.empty:
            ev_df = ev_df.copy()
            ev_df["_combo"] = d_study._combo_series(ev_df)
            ev_df = ev_df.merge(cond_lookup, on=["symbol", "open_ms"], how="left")

        tag_evals: dict[str, pd.DataFrame] = {
            tag: d_sim.evaluate_events(
                tdf, bars_5m, funding, cfg, horizons_ms=horizons_ms, only_triggers=True,
            )
            for tag, tdf in tag_active_frames.items()
        }

        arm_out: dict[str, Any] = {}
        for label, h_ms in d_study.HORIZONS:
            h_df = ev_df[ev_df["horizon_ms"] == h_ms] if not ev_df.empty else ev_df

            by_bucket: dict[str, Any] = {}
            for b in d_study.EVENT_BUCKETS:
                if h_df.empty:
                    sub = h_df
                elif b == "any_signal":
                    sub = h_df[h_df["bucket"].isin(["single", "pair", "triple"])]
                elif b == "two_plus":
                    sub = h_df[h_df["bucket"].isin(["pair", "triple"])]
                else:
                    sub = h_df[h_df["bucket"] == b]
                by_bucket[b] = d_study._summarize_event_slice(sub)

            by_tag: dict[str, Any] = {}
            for tag in V2_INDIVIDUAL_TAGS:
                t_eval = tag_evals[tag]
                t_h = t_eval[t_eval["horizon_ms"] == h_ms] if not t_eval.empty else t_eval
                by_tag[tag] = d_study._summarize_event_slice(t_h)

            by_group_combo: dict[str, Any] = {}
            for combo_name in d_study.GROUP_COMBOS:
                sub = h_df[h_df["_combo"] == combo_name] if not h_df.empty else h_df
                by_group_combo[combo_name] = d_study._summarize_event_slice(sub)

            tp_df = h_df[h_df["bucket"].isin(["pair", "triple"])] if not h_df.empty else h_df
            by_two_plus_conditioned: dict[str, Any] = {}
            for cond_key in V2_CONDITION_SLICES:
                if tp_df.empty:
                    sub = tp_df
                elif cond_key == "loc_and_htf":
                    sub = tp_df[
                        tp_df["in_favorable_half"].fillna(False).astype(bool)
                        & tp_df["htf_aligned"].fillna(False).astype(bool)
                    ]
                else:
                    sub = tp_df[tp_df[cond_key].fillna(False).astype(bool)]
                by_two_plus_conditioned[cond_key] = d_study._summarize_event_slice(sub)

            arm_out[label] = {
                "by_bucket": by_bucket,
                "by_tag": by_tag,
                "by_group_combo": by_group_combo,
                "by_two_plus_conditioned": by_two_plus_conditioned,
            }
        out[arm] = arm_out
    return out


def _run_v2_symmetric_barrier_section(
    active_events_df: pd.DataFrame,
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    bucket_lookup = active_events_df[["symbol", "open_ms", "bucket"]].drop_duplicates(
        subset=["symbol", "open_ms"], keep="first"
    )
    out: dict[str, Any] = {}
    for pct_label, pct_val in V2_BARRIER_PCTS:
        pct_out: dict[str, Any] = {}
        for arm in V2_EVENT_ARMS:
            cfg = d_sim.SimConfig(arm=arm, hold_ms=HOLD_24H_MS)
            bar_df = d_sim.evaluate_symmetric_barrier(
                active_events_df,
                bars_5m,
                funding,
                cfg,
                barrier_pct=pct_val,
                max_hold_ms=HOLD_24H_MS,
            )
            if not bar_df.empty:
                bar_df = bar_df.merge(bucket_lookup, on=["symbol", "open_ms"], how="left")

            arm_buckets: dict[str, Any] = {}
            for b in V2_BARRIER_BUCKETS:
                if bar_df.empty:
                    sub = bar_df
                elif b == "any_signal":
                    sub = bar_df[bar_df["bucket"].isin(["single", "pair", "triple"])]
                elif b == "two_plus":
                    sub = bar_df[bar_df["bucket"].isin(["pair", "triple"])]
                else:
                    sub = bar_df[bar_df["bucket"] == b]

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
                    "win_rate_of_resolved": d_study._finite_or_none(n_target / n_resolved) if n_resolved > 0 else None,
                    "win_rate_of_filled": d_study._finite_or_none((filled["net_ret"] > 0.0).mean()) if not filled.empty else None,
                    "mean_net_ret": d_study._finite_or_none(filled["net_ret"].mean()) if not filled.empty else None,
                }
            pct_out[arm] = arm_buckets
        out[pct_label] = pct_out
    return out


def _compute_quarterly_returns(
    returns_matrix_df: pd.DataFrame,
    portfolio_names: list[str],
) -> dict[str, dict[str, float]]:
    if returns_matrix_df.empty:
        return {name: {} for name in portfolio_names}
    dt_idx = pd.to_datetime(returns_matrix_df.index.to_numpy(dtype=np.int64), unit="ms", utc=True)
    quarters = [f"{int(ts.year)}-Q{((int(ts.month) - 1) // 3) + 1}" for ts in dt_idx]
    q_series = pd.Series(quarters, index=returns_matrix_df.index)

    out: dict[str, dict[str, float]] = {}
    for name in portfolio_names:
        col_rets = returns_matrix_df[name].to_numpy(dtype=np.float64)
        q_dict: dict[str, float] = {}
        for q_label, grp_idx in q_series.groupby(q_series, sort=False).groups.items():
            pos = returns_matrix_df.index.get_indexer(grp_idx)
            r_vals = col_rets[pos]
            q_dict[str(q_label)] = float(np.prod(1.0 + r_vals) - 1.0)
        out[name] = q_dict
    return out


def _compute_overfitting_block(
    ret_df: pd.DataFrame,
    cols: list[str],
    *,
    n_trials: int,
) -> dict[str, Any]:
    used_columns: list[str] = []
    dropped_zero_variance_columns: list[str] = []
    for col in cols:
        arr = ret_df[col].to_numpy(dtype=np.float64)
        if d_study._is_non_degenerate_col(arr, n_splits=8):
            used_columns.append(col)
        else:
            dropped_zero_variance_columns.append(col)

    if len(used_columns) >= 2:
        mat_nondeg = ret_df[used_columns].to_numpy(dtype=np.float64)
        cscv_sharpe = d_stats.compute_cscv_pbo(mat_nondeg, n_splits=8, objective="sharpe")
        cscv_log_growth = d_stats.compute_cscv_pbo(mat_nondeg, n_splits=8, objective="log_growth")
    else:
        reason = "fewer_than_2_non_degenerate_strategies"
        inconclusive = {
            "status": "inconclusive",
            "reason": reason,
            "n_strategies": len(used_columns),
            "n_duplicate_cols_dropped": 0,
            "n_tail_rows_dropped": 0,
            "n_is_ties": 0,
        }
        cscv_sharpe = dict(inconclusive)
        cscv_log_growth = dict(inconclusive)

    trial_sharpes: list[float] = []
    for col in cols:
        r = ret_df[col].to_numpy(dtype=np.float64)
        if len(r) >= 2:
            sd = float(np.std(r, ddof=1))
            trial_sharpes.append(float(np.mean(r) / sd) if sd >= 1e-12 else 0.0)
        else:
            trial_sharpes.append(0.0)

    return {
        "n_trials": int(n_trials),
        "trial_columns": list(cols),
        "used_columns_cscv": used_columns,
        "dropped_zero_variance_columns": dropped_zero_variance_columns,
        "cscv_pbo": {
            "sharpe": cscv_sharpe,
            "log_growth": cscv_log_growth,
        },
        "trial_sharpes_per_bar": dict(zip(cols, trial_sharpes, strict=True)),
        "_trial_sharpes_list": trial_sharpes,
    }


def _normalize_v1_returns_df(
    v1_returns_matrix_df: pd.DataFrame,
    expected_index: pd.Index,
) -> pd.DataFrame:
    if not isinstance(v1_returns_matrix_df, pd.DataFrame):
        raise TypeError("v1_returns_matrix_df must be a pandas DataFrame")

    v1_df = v1_returns_matrix_df.copy()
    if "timestamp_ms" in v1_df.columns and v1_df.index.name != "timestamp_ms":
        v1_df = v1_df.set_index("timestamp_ms")

    try:
        v1_df.index = v1_df.index.astype("int64")
    except (TypeError, ValueError) as exc:
        raise ValueError("v1_returns_matrix_df index must be convertible to int64 timestamp_ms") from exc

    if not v1_df.index.equals(expected_index):
        raise ValueError("v1_returns_matrix_df timestamp_ms index must identically match v2 returns_matrix_df")

    if "date" in v1_df.columns:
        v1_df = v1_df.drop(columns=["date"])

    if len(v1_df.columns) != 24:
        raise ValueError(
            f"v1_returns_matrix_df must contain exactly 24 v1 strategy trial columns, got {len(v1_df.columns)}"
        )

    for col in v1_df.columns:
        v1_df[col] = pd.to_numeric(v1_df[col], errors="raise").astype("float64")
        if not np.all(np.isfinite(v1_df[col].to_numpy(dtype=np.float64))):
            raise ValueError(f"v1_returns_matrix_df column {col!r} contains non-finite values")

    return v1_df


def run_v2_study(
    events_v2_df: pd.DataFrame,
    bars_5m: dict[tuple[str, str], pd.DataFrame],
    funding: dict[str, pd.DataFrame],
    spy_rows: list[dict],
    *,
    start: date,
    end: date,
    v1_returns_matrix_df: pd.DataFrame | None = None,
    bars_30m_by_symbol: dict[str, pd.DataFrame] | None = None,
    allow_eval: bool = False,
    seed: int = 42,
    n_boot: int = 5000,
    block_len: int = 10,
) -> dict:
    """Run Candidate D v2's frozen development study and return results + data frames."""
    if start > end:
        raise ValueError("start must be <= end")
    if not allow_eval and end >= DEV_EVAL_CUTOFF_DATE:
        raise ValueError("only development dates through 2023 permitted without allow_eval")
    if events_v2_df is None or events_v2_df.empty:
        raise ValueError("events_v2_df must be non-empty")
    if n_boot < 1 or block_len < 1:
        raise ValueError("n_boot and block_len must be >= 1")

    ev = events_v2_df.copy()
    if "two_plus" not in ev.columns:
        ev["two_plus"] = ev["votes"].astype(int) >= 2
    if "model_available_ms" not in ev.columns:
        ev["model_available_ms"] = ev["end_ms"].astype("int64") + FIVE_MIN_MS

    if bars_30m_by_symbol is None:
        bars_30m = d_study._build_bars_30m_by_symbol(ev, bars_5m)
    else:
        bars_30m = bars_30m_by_symbol

    max_slots = int(ev.groupby("symbol")["open_ms"].nunique().max())
    if max_slots > WARMUP_SLOTS:
        first_eligible_open_ms = int(
            datetime.combine(start + timedelta(days=60), datetime.min.time(), UTC).timestamp()
        ) * 1000
    else:
        first_eligible_open_ms = int(ev["open_ms"].min())

    spy_active, spy_equity = d_study._normalize_spy_active(spy_rows, start, end, first_eligible_open_ms)
    window_start_ms = int(spy_active[0]["event_ms"])
    window_end_ms = int(spy_active[-1]["event_ms"])
    mark_timestamps_ms = [int(r["event_ms"]) for r in spy_active]
    mark_dates = [str(r["date"]) for r in spy_active]

    active_time_mask = (ev["model_available_ms"] >= window_start_ms) & (ev["model_available_ms"] < window_end_ms)
    active_events_df = ev[(ev["model_available_ms"] >= window_start_ms) & (ev["model_available_ms"] <= window_end_ms)].copy()

    # 1. Decision accounting (including conditioning tag counts)
    reason_counts_by_symbol: dict[str, dict[str, int]] = {}
    if "reason" in active_events_df.columns and not active_events_df.empty:
        for sym, grp in active_events_df.groupby("symbol", sort=True):
            reason_counts_by_symbol[str(sym)] = {
                str(k): int(v) for k, v in grp["reason"].value_counts(dropna=False).items()
            }
    episodes = d_stats.decluster_episodes(active_events_df, horizon_ms=HOLD_24H_MS, min_episodes=100)
    decision_accounting = {
        "n_total_rows": int(len(ev)),
        "n_active_rows": int(len(active_events_df)),
        "reason_counts_by_symbol": reason_counts_by_symbol,
        "episodes": episodes,
        "conditioning_tags": _conditioning_summary(active_events_df),
    }

    # 2. Event study (6h, 24h, 72h across SLPS & long_spot, plus two_plus conditioned slices)
    event_study = _run_v2_event_study_section(
        ev, active_events_df, bars_5m, funding, window_start_ms, window_end_ms,
    )

    # 3. Symmetric barrier (1.5% and 2.5%, 24h max hold, SLPS & long_spot)
    symmetric_barrier = _run_v2_symmetric_barrier_section(active_events_df, bars_5m, funding)

    # 4. Pre-registered 24 v2 policies & 5 mandatory controls
    fade_ev = invert_events_for_fade(ev)
    fade_active_time_mask = (
        (fade_ev["model_available_ms"] >= window_start_ms) & (fade_ev["model_available_ms"] < window_end_ms)
    )

    portfolios: dict[str, Any] = {}
    sim_results: dict[str, dict[str, Any]] = {}
    trial_columns: list[str] = []

    def run_sim(
        name: str,
        frame: pd.DataFrame,
        mask: pd.Series,
        cfg: d_sim.SimConfig,
        *,
        is_trial: bool,
        extra: dict | None = None,
    ) -> None:
        if not isinstance(mask, pd.Series) or not mask.index.equals(frame.index):
            raise ValueError(f"signal_mask for {name!r} must have exact index equality with frame.index")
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
        portfolios[name] = d_study._summarize_portfolio(res, spy_equity, mark_timestamps_ms, arm=cfg.arm, extra=extra)
        if is_trial:
            trial_columns.append(name)

    for spec in V2_POLICY_SPECS:
        src_df = fade_ev if spec.fade else ev
        t_mask = fade_active_time_mask if spec.fade else active_time_mask
        mask = _v2_policy_mask(src_df, spec, t_mask)
        cfg = d_sim.SimConfig(
            initial_capital=INITIAL_CAPITAL,
            arm=spec.arm,
            hold_ms=spec.hold_ms,
            extra_delay_ms=spec.extra_delay_ms,
            fee_bps=spec.fee_bps,
            slippage_bps=spec.slippage_bps,
        )
        run_sim(spec.name, src_df, mask, cfg, is_trial=True)

    # Mandatory control 1: spy_buy_hold
    spy_metrics = d_stats.portfolio_metrics(
        spy_equity,
        timestamps_ms=np.asarray(mark_timestamps_ms, dtype=np.int64),
        spy_equity=spy_equity,
        spy_timestamps_ms=mark_timestamps_ms,
        periods_per_year=252.0,
        exposure_series=np.ones(len(spy_equity), dtype=np.float64),
    )
    portfolios["spy_buy_hold"] = spy_metrics

    # Mandatory control 2: passive_btc_eth
    passive_res = d_sim.simulate_passive_btc_eth(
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
    portfolios["passive_btc_eth"] = d_study._summarize_portfolio(passive_res, spy_equity, mark_timestamps_ms)

    # Mandatory controls 3 & 4: htf_trend_only__long_spot & htf_trend_only__slps (24h hold)
    htf_df = build_htf_trend_only_events(ev)
    htf_active_time_mask = (
        (htf_df["model_available_ms"] >= window_start_ms) & (htf_df["model_available_ms"] < window_end_ms)
    )
    htf_mask = htf_df["event"].astype(bool) & htf_df["direction"].isin(["long", "short"]) & htf_active_time_mask
    run_sim(
        "htf_trend_only__long_spot",
        htf_df,
        htf_mask,
        d_sim.SimConfig(initial_capital=INITIAL_CAPITAL, arm="long_spot", hold_ms=HOLD_24H_MS),
        is_trial=False,
    )
    run_sim(
        "htf_trend_only__slps",
        htf_df,
        htf_mask,
        d_sim.SimConfig(initial_capital=INITIAL_CAPITAL, arm="spot_long_perp_short", hold_ms=HOLD_24H_MS),
        is_trial=False,
    )

    # Mandatory control 5: matched_random_v2_two_plus_slps (matched to realized v2_two_plus__slps trades)
    slps_cfg = d_sim.SimConfig(initial_capital=INITIAL_CAPITAL, arm="spot_long_perp_short", hold_ms=HOLD_24H_MS)
    raw_tp_mask = _v2_policy_mask(ev, PolicySpec("v2_two_plus__slps", "two_plus", "spot_long_perp_short"), active_time_mask)
    strat_trades = sim_results["v2_two_plus__slps"]["trades"]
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
        target_mask = raw_tp_mask & realized_mask
    else:
        target_mask = pd.Series(False, index=ev.index, dtype=bool)
    rand_df, rand_meta = d_study._matched_random_targets(
        ev, target_mask, bars_30m, window_start_ms, window_end_ms, seed=seed,
    )
    rand_meta["n_raw_strategy_triggers"] = int(raw_tp_mask.sum())
    rand_meta["n_realized_strategy_trades"] = int(len(strat_trades))
    rand_mask = (
        rand_df["event"].astype(bool) & rand_df["direction"].isin(["long", "short"])
        if not rand_df.empty
        else pd.Series(False, index=rand_df.index, dtype=bool)
    )
    run_sim("matched_random_v2_two_plus_slps", rand_df, rand_mask, slps_cfg, is_trial=False, extra=rand_meta)

    # 5. Equity curves & returns matrix
    eq_data: dict[str, Any] = {"date": mark_dates, "spy_buy_hold": spy_equity}
    ret_data: dict[str, Any] = {"date": mark_dates[1:], "spy_buy_hold": spy_equity[1:] / spy_equity[:-1] - 1.0}
    for name, res in sim_results.items():
        eq_vals = res["equity_marked"]["equity"].to_numpy(dtype=np.float64)
        eq_data[name] = eq_vals
        ret_data[name] = eq_vals[1:] / eq_vals[:-1] - 1.0

    equity_curves_df = pd.DataFrame(eq_data, index=pd.Index(mark_timestamps_ms, dtype="int64", name="timestamp_ms"))
    returns_matrix_df = pd.DataFrame(ret_data, index=pd.Index(mark_timestamps_ms[1:], dtype="int64", name="timestamp_ms"))

    # 6. Quarterly returns across all 24 v2 policies + 5 controls
    all_portfolio_names = [*trial_columns, "spy_buy_hold", "passive_btc_eth", "htf_trend_only__long_spot", "htf_trend_only__slps", "matched_random_v2_two_plus_slps"]
    quarterly_returns = _compute_quarterly_returns(returns_matrix_df, all_portfolio_names)

    # 7. Comparisons & multiplicity
    vs_spy: dict[str, Any] = {}
    control_vs_spy_names = [
        "passive_btc_eth",
        "htf_trend_only__long_spot",
        "htf_trend_only__slps",
        "matched_random_v2_two_plus_slps",
    ]
    for pname in [*trial_columns, *control_vs_spy_names]:
        eq_p = eq_data[pname]
        n_tr = int(portfolios[pname]["n_trades"])
        vs_spy[pname] = d_study._bootstrap_comparison(
            eq_p,
            spy_equity,
            n_trades_a=n_tr,
            block_len=block_len,
            n_boot=n_boot,
            periods_per_year=252.0,
            seed=seed,
        )

    vs_htf_trend: dict[str, Any] = {}
    htf_policies = [spec for spec in V2_POLICY_SPECS if spec.cond in ("htf", "loc_htf")]
    for spec in htf_policies:
        ctrl_name = "htf_trend_only__long_spot" if spec.arm == "long_spot" else "htf_trend_only__slps"
        comp = d_study._bootstrap_comparison(
            eq_data[spec.name],
            eq_data[ctrl_name],
            n_trades_a=int(portfolios[spec.name]["n_trades"]),
            n_trades_b=int(portfolios[ctrl_name]["n_trades"]),
            block_len=block_len,
            n_boot=n_boot,
            periods_per_year=252.0,
            seed=seed,
        )
        comp["control"] = ctrl_name
        vs_htf_trend[spec.name] = comp

    vs_passive: dict[str, Any] = {}
    passive_eq = eq_data["passive_btc_eth"]
    passive_trades = int(portfolios["passive_btc_eth"]["n_trades"])
    for pname in trial_columns:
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
    rand_eq = eq_data["matched_random_v2_two_plus_slps"]
    rand_trades = int(portfolios["matched_random_v2_two_plus_slps"]["n_trades"])
    for pname in trial_columns:
        vs_matched_random[pname] = d_study._bootstrap_comparison(
            eq_data[pname],
            rand_eq,
            n_trades_a=int(portfolios[pname]["n_trades"]),
            n_trades_b=rand_trades,
            block_len=block_len,
            n_boot=n_boot,
            periods_per_year=252.0,
            seed=seed,
        )

    two_plus_vs_single_nyse: dict[str, Any] = {}
    two_plus_vs_single_daily_utc: dict[str, Any] = {}
    tp_sg_pairs = (
        ("spot_long_perp_short", "v2_two_plus__slps", "v2_single__slps"),
        ("long_spot", "v2_two_plus__long_spot", "v2_single__long_spot"),
    )
    for arm_label, tp_name, sg_name in tp_sg_pairs:
        n_tp = int(portfolios[tp_name]["n_trades"])
        n_sg = int(portfolios[sg_name]["n_trades"])
        two_plus_vs_single_nyse[arm_label] = d_study._bootstrap_comparison(
            eq_data[tp_name],
            eq_data[sg_name],
            n_trades_a=n_tp,
            n_trades_b=n_sg,
            block_len=block_len,
            n_boot=n_boot,
            periods_per_year=252.0,
            seed=seed,
        )

        tp_daily_df = sim_results[tp_name]["equity_daily_utc"]["equity"]
        sg_daily_df = sim_results[sg_name]["equity_daily_utc"]["equity"]
        common_idx = tp_daily_df.index.intersection(sg_daily_df.index)
        tp_daily = tp_daily_df.loc[common_idx].to_numpy(dtype=np.float64)
        sg_daily = sg_daily_df.loc[common_idx].to_numpy(dtype=np.float64)
        two_plus_vs_single_daily_utc[arm_label] = d_study._bootstrap_comparison(
            tp_daily,
            sg_daily,
            n_trades_a=n_tp,
            n_trades_b=n_sg,
            block_len=block_len,
            n_boot=n_boot,
            periods_per_year=365.0,
            seed=seed,
        )

    def _adjust(pvals: dict[str, float | None]) -> dict[str, dict[str, float | None]]:
        return d_stats.adjust_pvalues(pvals, family_size=len(pvals))

    multiplicity = {
        "vs_spy_v2_all_two_sided": _adjust({k: vs_spy[k]["p_value_two_sided"] for k in trial_columns}),
        "vs_spy_v2_all_greater": _adjust({k: vs_spy[k]["p_value_greater"] for k in trial_columns}),
        "vs_htf_trend_two_sided": _adjust({k: vs_htf_trend[k]["p_value_two_sided"] for k in vs_htf_trend}),
        "vs_htf_trend_greater": _adjust({k: vs_htf_trend[k]["p_value_greater"] for k in vs_htf_trend}),
        "two_plus_vs_single_nyse_two_sided": _adjust(
            {arm: two_plus_vs_single_nyse[arm]["p_value_two_sided"] for arm, _, _ in tp_sg_pairs}
        ),
        "two_plus_vs_single_nyse_greater": _adjust(
            {arm: two_plus_vs_single_nyse[arm]["p_value_greater"] for arm, _, _ in tp_sg_pairs}
        ),
        "two_plus_vs_single_daily_utc_two_sided": _adjust(
            {arm: two_plus_vs_single_daily_utc[arm]["p_value_two_sided"] for arm, _, _ in tp_sg_pairs}
        ),
        "two_plus_vs_single_daily_utc_greater": _adjust(
            {arm: two_plus_vs_single_daily_utc[arm]["p_value_greater"] for arm, _, _ in tp_sg_pairs}
        ),
    }

    # 8. Overfitting gates: v2_only (N=24) & cumulative_v1_v2 (N=48)
    v2_block = _compute_overfitting_block(returns_matrix_df, trial_columns, n_trials=len(trial_columns))
    v2_trial_sharpes = v2_block.pop("_trial_sharpes_list")
    v2_dsr: dict[str, Any] = {}
    for pname in trial_columns:
        r = returns_matrix_df[pname].to_numpy(dtype=np.float64)
        v2_dsr[pname] = d_stats.compute_dsr(
            r,
            trial_sharpes=v2_trial_sharpes,
            trial_sharpes_annualized=False,
            n_trials=len(trial_columns),
            periods_per_year=252.0,
            sensitivity_trials=100,
        )
    v2_sharpes_map = v2_block["trial_sharpes_per_bar"]
    highest_sharpe_v2 = max(trial_columns, key=lambda c: v2_sharpes_map[c])
    v2_block["highest_sharpe_policy"] = highest_sharpe_v2
    v2_block["dsr"] = v2_dsr

    if v1_returns_matrix_df is not None:
        v1_clean = _normalize_v1_returns_df(v1_returns_matrix_df, returns_matrix_df.index)
        v1_prefixed = v1_clean.add_prefix("v1::")
        cum_df = pd.concat([v1_prefixed, returns_matrix_df[trial_columns]], axis=1)
        cum_cols = list(cum_df.columns)
        cum_block = _compute_overfitting_block(cum_df, cum_cols, n_trials=len(cum_cols))
        cum_trial_sharpes = cum_block.pop("_trial_sharpes_list")
        cum_dsr: dict[str, Any] = {}
        for pname in trial_columns:
            r = cum_df[pname].to_numpy(dtype=np.float64)
            cum_dsr[pname] = d_stats.compute_dsr(
                r,
                trial_sharpes=cum_trial_sharpes,
                trial_sharpes_annualized=False,
                n_trials=len(cum_cols),
                periods_per_year=252.0,
                sensitivity_trials=100,
            )
        cumulative_v1_v2: dict[str, Any] = {
            "status": "ok",
            "n_v1_trials": int(len(v1_prefixed.columns)),
            "n_v2_trials": int(len(trial_columns)),
            **cum_block,
            "highest_sharpe_v2_policy": highest_sharpe_v2,
            "highest_sharpe_v2_dsr": cum_dsr[highest_sharpe_v2],
            "dsr": cum_dsr,
        }
    else:
        cumulative_v1_v2 = {
            "status": "not_provided",
            "reason": "v1_returns_matrix_df not provided",
            "n_trials": int(len(trial_columns)),
            "n_v1_trials": 0,
            "n_v2_trials": int(len(trial_columns)),
        }

    overfitting = {
        "n_trials": int(len(trial_columns)),
        "n_total_evaluated": int(len(portfolios)),
        "trial_columns": trial_columns,
        "excluded_control_columns": [k for k in portfolios if k not in trial_columns],
        "n_obs_nyse": int(len(returns_matrix_df)),
        "v2_only": v2_block,
        "cumulative_v1_v2": cumulative_v1_v2,
    }

    result = d_study._json_safe({
        "signal_version": "v2",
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
        "symmetric_barrier": symmetric_barrier,
        "portfolios": portfolios,
        "quarterly_returns": quarterly_returns,
        "comparisons": {
            "vs_spy": vs_spy,
            "vs_htf_trend": vs_htf_trend,
            "vs_passive": vs_passive,
            "vs_matched_random": vs_matched_random,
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


def _v2_study_code_hashes() -> dict[str, str]:
    pkg_dir = Path(__file__).resolve().parent
    files = [
        pkg_dir / "d_v2_signals.py",
        pkg_dir / "d_v2_study.py",
        pkg_dir / "d_spy.py",
        pkg_dir / "d_sim.py",
        pkg_dir / "d_stats.py",
        pkg_dir / "d_bars.py",
        pkg_dir / "d_votes.py",
        pkg_dir / "d_funding.py",
        Path(__file__).resolve().parents[2] / "docs" / "candidate_d_v2_registry.md",
    ]
    return {p.name: digest(p.read_bytes()) for p in files}


def _load_v1_returns_matrix(v1_study_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    v1_dir = Path(v1_study_dir)
    results_path = v1_dir / "study_results.json"
    returns_path = v1_dir / "returns_matrix.csv"
    manifest_path = v1_dir / "manifest.json"

    v1_results = json.loads(results_path.read_text())
    trial_cols = list(v1_results["overfitting"]["trial_columns"])
    if len(trial_cols) != 24:
        raise ValueError(f"expected 24 v1 trial_columns in {results_path}, got {len(trial_cols)}")

    v1_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        v1_manifest = json.loads(manifest_path.read_text())
        outputs = v1_manifest.get("outputs", {})
        if "study_results.json" in outputs and digest(results_path.read_bytes()) != outputs["study_results.json"]:
            raise ValueError(f"v1 study_results.json checksum mismatch in {v1_dir}")
        if "returns_matrix.csv" in outputs and digest(returns_path.read_bytes()) != outputs["returns_matrix.csv"]:
            raise ValueError(f"v1 returns_matrix.csv checksum mismatch in {v1_dir}")

    ret_df = pd.read_csv(returns_path, index_col="timestamp_ms")
    ret_df.index = ret_df.index.astype("int64")
    missing_cols = [c for c in trial_cols if c not in ret_df.columns]
    if missing_cols:
        raise ValueError(f"v1 returns_matrix.csv missing trial_columns: {missing_cols}")

    selected = ret_df[trial_cols].copy()
    provenance = {
        "v1_study_dir": str(v1_dir),
        "n_v1_trials": len(trial_cols),
        "v1_trial_columns": trial_cols,
        "v1_window": v1_results.get("window"),
        "study_results_hash": digest(results_path.read_bytes()),
        "returns_matrix_hash": digest(returns_path.read_bytes()),
        "manifest_outputs": v1_manifest.get("outputs"),
    }
    return selected, provenance


def run_v2_and_save(
    root: Path,
    event_v2_run_dir: Path,
    *,
    v1_study_dir: Path | None = None,
    out_dir: Path | None = None,
    spy_cutoff_ms: int | None = None,
    allow_eval: bool = False,
    n_boot: int = 5000,
    block_len: int = 10,
    seed: int = 42,
) -> Path:
    """Load pinned v2 inputs (and optional v1 trial returns), run v2 study, and save atomically."""
    root_path = Path(root)
    run_dir = Path(event_v2_run_dir)
    event_manifest, events_v2_df = d_study._load_event_run(run_dir, allow_eval)
    start = date.fromisoformat(event_manifest["start"])
    end = date.fromisoformat(event_manifest["end"])
    archive_cutoff_ms = int(event_manifest["archive_cutoff_ms"])

    v1_returns_df: pd.DataFrame | None = None
    v1_provenance: dict[str, Any] | None = None
    if v1_study_dir is not None:
        v1_returns_df, v1_provenance = _load_v1_returns_matrix(Path(v1_study_dir))

    bars_5m, funding, market_meta = d_sim.load_market_data(
        root_path, start, end, archive_cutoff_ms, allow_eval=allow_eval,
    )
    spy_cutoff = now_ms() if spy_cutoff_ms is None else spy_cutoff_ms
    spy_rows, spy_prov = d_spy.load_spy(
        root_path, start, end, spy_cutoff, allow_eval=allow_eval,
    )

    study = run_v2_study(
        events_v2_df,
        bars_5m,
        funding,
        spy_rows,
        start=start,
        end=end,
        v1_returns_matrix_df=v1_returns_df,
        allow_eval=allow_eval,
        seed=seed,
        n_boot=n_boot,
        block_len=block_len,
    )
    frames = study.pop("_frames")
    target = Path(out_dir) if out_dir is not None else (root_path / "studies_v2" / f"{start}-{end}-{now_ms()}")
    manifest = {
        "signal_version": "v2",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "allow_eval": bool(allow_eval),
        "event_v2_run_dir": str(run_dir),
        "event_v2_run_output_hash": event_manifest.get("output_hash"),
        "v1_study_dir": str(v1_study_dir) if v1_study_dir is not None else None,
        "v1_provenance": v1_provenance,
        "archive_cutoff_ms": archive_cutoff_ms,
        "spy_cutoff_ms": spy_cutoff,
        "params": {"seed": seed, "n_boot": n_boot, "block_len": block_len},
        "files": _v2_study_code_hashes(),
        "spy_provenance": spy_prov,
        "market_data_diagnostics": market_meta.get("diagnostics", {}),
        "market_data_sources_count": len(market_meta.get("sources", {})),
    }
    d_study._publish_study(target, study, frames, manifest)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_v2_run_dir", type=Path, help="Published v2 event run directory")
    parser.add_argument("--v1-study-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--spy-cutoff", type=int, default=None)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--block-len", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-eval", action="store_true")
    args = parser.parse_args(argv)

    out = run_v2_and_save(
        args.root,
        args.event_v2_run_dir,
        v1_study_dir=args.v1_study_dir,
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
