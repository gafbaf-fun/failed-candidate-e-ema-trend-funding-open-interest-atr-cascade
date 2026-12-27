"""Statistical inference, episode de-clustering, matched controls, and overfitting gates for Candidate D.

All functions are pure/offline and deterministic given their inputs/seeds.
"""

from __future__ import annotations

import itertools
import math
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import stats

from .d_votes import decide, transition

__all__ = [
    "adjust_pvalues",
    "build_leave_one_group_out_events",
    "build_price_only_events",
    "compute_cscv_pbo",
    "compute_dsr",
    "decluster_episodes",
    "paired_block_bootstrap",
    "portfolio_metrics",
    "sample_matched_random_events",
]

_BUCKETS = ("single", "pair", "triple", "two_plus", "any_signal")
_GROUPS = ("flow_group", "positioning", "cross")
_GROUP_COMBOS = {
    "flow_group_only": ("flow_group",),
    "positioning_only": ("positioning",),
    "cross_only": ("cross",),
    "flow_group+positioning": ("flow_group", "positioning"),
    "flow_group+cross": ("flow_group", "cross"),
    "positioning+cross": ("positioning", "cross"),
    "triple": ("flow_group", "positioning", "cross"),
}
_DIRECTIONAL = frozenset({"long", "short"})
_DAY_MS = 86_400_000
_STEP_MS = 1_800_000
_MODEL_DELAY_MS = 300_000
_WARMUP_SLOTS = 2880
_NY_TZ = ZoneInfo("America/New_York")


def _as_bool_mask(mask: pd.Series | np.ndarray | list[bool], index: pd.Index) -> pd.Series:
    if isinstance(mask, pd.Series):
        if not mask.index.equals(index):
            raise ValueError("mask index must exactly match DataFrame index")
        return mask.astype(bool)
    arr = np.asarray(mask, dtype=bool)
    if len(arr) != len(index):
        raise ValueError(f"mask length {len(arr)} != index length {len(index)}")
    return pd.Series(arr, index=index)


def _bucket_match(bucket: str, key: str) -> bool:
    if key == "any_signal":
        return bucket in {"single", "pair", "triple"}
    if key == "two_plus":
        return bucket in {"pair", "triple"}
    return bucket == key


def _cluster_count(sorted_open_ms: np.ndarray, horizon_ms: int) -> int:
    if len(sorted_open_ms) == 0:
        return 0
    count = 1
    cluster_start = int(sorted_open_ms[0])
    for ts in sorted_open_ms[1:]:
        ts_int = int(ts)
        # Subsequent triggers strictly within [cluster_start, cluster_start + horizon_ms) belong to the same episode.
        if ts_int < cluster_start + horizon_ms:
            continue
        count += 1
        cluster_start = ts_int
    return count


def _combo_name(row: pd.Series) -> str | None:
    direction = row.get("direction")
    if direction not in _DIRECTIONAL:
        return None
    active = tuple(g for g in _GROUPS if row.get(g) == direction)
    for name, combo in _GROUP_COMBOS.items():
        if active == combo:
            return name
    return None


def _breakdown_counts(matched: pd.DataFrame) -> dict[str, Any]:
    by_symbol_direction: dict[str, int] = {}
    if not matched.empty:
        for (symbol, direction), group in matched.groupby(["symbol", "direction"], dropna=False):
            by_symbol_direction[f"{symbol}:{direction}"] = int(len(group))

    by_group_combo = {name: 0 for name in _GROUP_COMBOS}
    if not matched.empty:
        names = matched.apply(_combo_name, axis=1)
        for name, count in names.value_counts(dropna=True).items():
            if name in by_group_combo:
                by_group_combo[str(name)] = int(count)

    return {
        "by_symbol_direction": by_symbol_direction,
        "by_group_combo": by_group_combo,
    }


def decluster_episodes(
    events_df: pd.DataFrame,
    *,
    horizon_ms: int = 24 * 3_600_000,
    min_episodes: int = 100,
) -> dict[str, Any]:
    """Count raw triggers and de-clustered independent episodes.

    Joint episodes cluster across BTCUSDT and ETHUSDT whenever the next event's
    ``open_ms`` falls strictly within ``cluster_start_ms + horizon_ms``.
    Per-symbol episodes cluster within each asset then sum across assets.
    """
    if horizon_ms <= 0:
        raise ValueError("horizon_ms must be positive")
    if min_episodes < 0:
        raise ValueError("min_episodes must be non-negative")

    required = {"open_ms", "symbol", "direction", "bucket"}
    missing = required - set(events_df.columns)
    if missing:
        raise ValueError(f"events_df missing required columns: {sorted(missing)}")

    df = events_df.copy()
    is_dir = df["direction"].isin(_DIRECTIONAL)
    if "event" in df.columns:
        df = df[df["event"].astype(bool) & is_dir].copy()
    else:
        df = df[is_dir].copy()

    out: dict[str, Any] = {
        "horizon_ms": int(horizon_ms),
        "min_episodes": int(min_episodes),
        "buckets": {},
    }

    for bucket_key in _BUCKETS:
        bucket_df = df[df["bucket"].map(lambda b: _bucket_match(str(b), bucket_key))].copy()
        raw_triggers = int(len(bucket_df))
        if raw_triggers == 0:
            stats_dict: dict[str, Any] = {
                "raw_triggers": 0,
                "joint_episodes": 0,
                "per_symbol_episodes": 0,
                "overlap_rate": None,
                "inconclusive_sample": True,
            }
            stats_dict.update(_breakdown_counts(bucket_df))
            out["buckets"][bucket_key] = stats_dict
            continue

        joint_open = np.sort(bucket_df["open_ms"].astype("int64").to_numpy())
        joint_episodes = int(_cluster_count(joint_open, int(horizon_ms)))

        per_symbol_episodes = 0
        for _, sym_df in bucket_df.groupby("symbol", sort=False):
            per_symbol_episodes += _cluster_count(
                np.sort(sym_df["open_ms"].astype("int64").to_numpy()),
                int(horizon_ms),
            )

        stats_dict = {
            "raw_triggers": raw_triggers,
            "joint_episodes": joint_episodes,
            "per_symbol_episodes": int(per_symbol_episodes),
            "overlap_rate": float(1.0 - (joint_episodes / raw_triggers)),
            "inconclusive_sample": bool(joint_episodes == 0 or joint_episodes < min_episodes),
        }
        stats_dict.update(_breakdown_counts(bucket_df))
        out["buckets"][bucket_key] = stats_dict

    any_stats = out["buckets"]["any_signal"]
    out.update(
        {
            "raw_triggers": any_stats["raw_triggers"],
            "joint_episodes": any_stats["joint_episodes"],
            "per_symbol_episodes": any_stats["per_symbol_episodes"],
            "overlap_rate": any_stats["overlap_rate"],
            "inconclusive_sample": any_stats["inconclusive_sample"],
        }
    )
    return out


def _finite_1d(name: str, values: np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN/inf")
    return arr


def paired_block_bootstrap(
    log_ret_a: np.ndarray | pd.Series,
    log_ret_b: np.ndarray | pd.Series,
    *,
    block_len: int = 10,
    n_boot: int = 5000,
    periods_per_year: float = 252.0,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired circular moving-block bootstrap on aligned log returns.

    Resamples identical contiguous blocks for A and B to preserve cross-sectional
    and serial dependence.
    """
    a = _finite_1d("log_ret_a", log_ret_a)
    b = _finite_1d("log_ret_b", log_ret_b)
    if len(a) != len(b):
        raise ValueError(f"log_ret_a/log_ret_b length mismatch: {len(a)} != {len(b)}")
    if block_len < 1:
        raise ValueError("block_len must be >= 1")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")

    diff = a - b
    t = len(diff)
    total_log_diff = float(np.sum(diff))
    wealth_ratio = float(np.exp(total_log_diff))
    total_ret_a = float(np.expm1(np.sum(a)))
    total_ret_b = float(np.expm1(np.sum(b)))
    total_return_gap_pp = float((total_ret_a - total_ret_b) * 100.0)
    ann_log_diff = float(np.mean(diff) * periods_per_year)

    base: dict[str, Any] = {
        "status": "inconclusive",
        "ann_log_diff": ann_log_diff,
        "ann_log_diff_ci": (None, None),
        "total_log_diff": total_log_diff,
        "total_log_diff_ci": (None, None),
        "wealth_ratio": wealth_ratio,
        "wealth_ratio_ci": (None, None),
        "total_return_gap_pp": total_return_gap_pp,
        "se_ann_log_diff": None,
        "p_value_two_sided": None,
        "p_value_greater": None,
        "n_obs": int(t),
        "block_len": int(block_len),
        "n_boot": int(n_boot),
    }

    if t < 2:
        base["reason"] = "insufficient_observations"
        return base

    if float(np.std(diff, ddof=1)) < 1e-15:
        base["reason"] = "zero_variance"
        return base

    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(t / block_len))
    starts = rng.integers(0, t, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)
    idx = (starts[..., None] + offsets).reshape(n_boot, n_blocks * block_len) % t
    idx = idx[:, :t]

    boot_sums = np.sum(diff[idx], axis=1)
    boot_ann = (boot_sums / t) * periods_per_year
    boot_wealth = np.exp(boot_sums)

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    ann_ci = (float(np.percentile(boot_ann, lo_q)), float(np.percentile(boot_ann, hi_q)))
    total_ci = (float(np.percentile(boot_sums, lo_q)), float(np.percentile(boot_sums, hi_q)))
    wealth_ci = (float(np.percentile(boot_wealth, lo_q)), float(np.percentile(boot_wealth, hi_q)))
    se_ann = float(np.std(boot_ann, ddof=1))

    diff_centered = diff - np.mean(diff)
    boot_means_centered = np.sum(diff_centered[idx], axis=1) / t
    observed_mean = float(np.mean(diff))
    count_two = int(np.sum(np.abs(boot_means_centered) >= abs(observed_mean) - 1e-15))
    count_greater = int(np.sum(boot_means_centered >= observed_mean - 1e-15))
    # Finite-sample (1 + count) / (n_boot + 1) prevents false 0.0 p-values.
    p_two = float((1 + count_two) / (n_boot + 1))
    p_greater = float((1 + count_greater) / (n_boot + 1))

    return {
        "status": "ok",
        "ann_log_diff": ann_log_diff,
        "ann_log_diff_ci": ann_ci,
        "total_log_diff": total_log_diff,
        "total_log_diff_ci": total_ci,
        "wealth_ratio": wealth_ratio,
        "wealth_ratio_ci": wealth_ci,
        "total_return_gap_pp": total_return_gap_pp,
        "se_ann_log_diff": se_ann,
        "p_value_two_sided": min(1.0, max(0.0, p_two)),
        "p_value_greater": min(1.0, max(0.0, p_greater)),
        "n_obs": int(t),
        "block_len": int(block_len),
        "n_boot": int(n_boot),
    }


def _as_series(values: pd.Series | np.ndarray | list[float], name: str) -> pd.Series:
    if isinstance(values, pd.Series):
        s = values.astype(float).copy()
    else:
        s = pd.Series(np.asarray(values, dtype=np.float64), dtype=float, name=name)
    if s.empty:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(s.to_numpy(dtype=np.float64))):
        raise ValueError(f"{name} contains NaN/inf")
    return s


def _max_underwater_days(timestamps_ms: np.ndarray, equity: np.ndarray) -> int:
    running_peak = -np.inf
    peak_ts = int(timestamps_ms[0])
    max_days = 0.0
    for ts, eq in zip(timestamps_ms, equity):
        ts_int = int(ts)
        eq_val = float(eq)
        if eq_val >= running_peak * (1.0 - 1e-12):
            running_peak = eq_val
            peak_ts = ts_int
            continue
        days = (ts_int - peak_ts) / float(_DAY_MS)
        if days > max_days:
            max_days = days
    return int(math.floor(max_days + 1e-12))


def _trade_concentration(trades_df: pd.DataFrame | None) -> dict[str, Any]:
    empty_stats: dict[str, Any] = {
        "n_trades": 0,
        "win_rate": None,
        "payoff_ratio": None,
        "top1_trade_share": None,
        "top5_trade_share": None,
        "concentrated_trades": False,
    }
    if trades_df is None or trades_df.empty:
        return empty_stats
    if "net_pnl" not in trades_df.columns:
        raise ValueError("trades_df must contain net_pnl")

    pnl = pd.to_numeric(trades_df["net_pnl"], errors="coerce").dropna().astype(float)
    n_trades = int(len(pnl))
    if n_trades == 0:
        return empty_stats

    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    win_rate = float((pnl > 0).mean())
    payoff_ratio = None
    if len(wins) > 0 and len(losses) > 0:
        avg_win = float(wins.mean())
        avg_loss = float(abs(losses.mean()))
        payoff_ratio = float(avg_win / avg_loss) if avg_loss > 0 else None

    positive_total = float(wins.sum())
    top_sorted = wins.sort_values(ascending=False)
    top1_share = float(top_sorted.head(1).sum() / positive_total) if positive_total > 0 else None
    top5_share = float(top_sorted.head(5).sum() / positive_total) if positive_total > 0 else None
    concentrated = bool(top5_share is not None and top5_share > 0.5)

    return {
        "n_trades": n_trades,
        "win_rate": win_rate,
        "payoff_ratio": payoff_ratio,
        "top1_trade_share": top1_share,
        "top5_trade_share": top5_share,
        "concentrated_trades": concentrated,
    }


def portfolio_metrics(
    equity_series: pd.Series | np.ndarray,
    *,
    timestamps_ms: np.ndarray | pd.Series,
    spy_equity: pd.Series | np.ndarray | None = None,
    spy_timestamps_ms: np.ndarray | pd.Series | None = None,
    trades_df: pd.DataFrame | None = None,
    periods_per_year: float = 252.0,
    exposure_series: pd.Series | np.ndarray | None = None,
    total_fees_usd: float = 0.0,
    total_slippage_usd: float = 0.0,
    total_funding_usd: float = 0.0,
    turnover: float = 0.0,
) -> dict[str, Any]:
    """Compute portfolio performance, risk, SPY-relative, and concentration metrics."""
    eq = _as_series(equity_series, "equity_series")
    ts = np.asarray(timestamps_ms, dtype=np.int64)
    if ts.ndim != 1:
        raise ValueError("timestamps_ms must be 1-dimensional")
    if len(ts) != len(eq):
        raise ValueError("timestamps_ms and equity_series length mismatch")
    if spy_timestamps_ms is not None:
        spy_ts = np.asarray(spy_timestamps_ms, dtype=np.int64)
        if spy_ts.ndim != 1 or not np.array_equal(ts, spy_ts):
            raise ValueError("spy_timestamps_ms must match timestamps_ms")
    if len(eq) < 2:
        raise ValueError("equity_series must have at least 2 points")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")

    eqv = eq.to_numpy(dtype=np.float64)
    if np.any(eqv <= 0):
        raise ValueError("equity_series values must be positive")
    if not np.all(np.diff(ts) >= 0):
        raise ValueError("timestamps_ms must be sorted")

    initial_equity = float(eqv[0])
    terminal_equity = float(eqv[-1])
    total_return = float(terminal_equity / initial_equity - 1.0)
    elapsed_years = float((int(ts[-1]) - int(ts[0])) / (365.25 * _DAY_MS))
    cagr = float((terminal_equity / initial_equity) ** (1.0 / elapsed_years) - 1.0) if elapsed_years > 0 else None

    running_peak = np.maximum.accumulate(eqv)
    max_drawdown = float(np.min(eqv / running_peak - 1.0))
    max_underwater = _max_underwater_days(ts, eqv)

    rets = pd.Series(eqv).pct_change().dropna().to_numpy(dtype=np.float64)
    p1_return = float(np.percentile(rets, 1)) if len(rets) else None
    p5_return = float(np.percentile(rets, 5)) if len(rets) else None
    sharpe_annualized = None
    if len(rets) >= 5:
        std = float(np.std(rets, ddof=1))
        if std > 1e-15:
            sharpe_annualized = float(np.mean(rets) / std * math.sqrt(periods_per_year))

    if exposure_series is None:
        avg_exposure: float | None = None
        pct_time_in_market: float | None = None
    else:
        exposure = _as_series(exposure_series, "exposure_series")
        if len(exposure) != len(eq):
            raise ValueError("exposure_series length mismatch")
        exp_arr = exposure.to_numpy(dtype=np.float64)
        avg_exposure = float(np.mean(np.abs(exp_arr)))
        pct_time_in_market = float(np.mean(np.abs(exp_arr) > 0))

    # Yearly returns and single-year dominance (>75% of positive total log return from one calendar year).
    log_rets = np.diff(np.log(eqv))
    step_years = pd.to_datetime(ts[1:], unit="ms", utc=True).year
    yearly_log: dict[str, float] = {}
    for yr, lr in zip(step_years, log_rets):
        key = str(int(yr))
        yearly_log[key] = yearly_log.get(key, 0.0) + float(lr)
    yearly_returns = {k: float(math.expm1(v)) for k, v in yearly_log.items()}
    pos_yearly_log = [v for v in yearly_log.values() if v > 0.0]
    pos_log_total = float(sum(pos_yearly_log))
    single_year_dominated = bool(pos_log_total > 0.0 and (max(pos_yearly_log) / pos_log_total) > 0.75)

    out: dict[str, Any] = {
        "initial_equity": initial_equity,
        "terminal_equity": terminal_equity,
        "total_return": total_return,
        "cagr": cagr,
        "max_drawdown": max_drawdown,
        "max_underwater_days": int(max_underwater),
        "p1_return": p1_return,
        "p5_return": p5_return,
        "sharpe_annualized": sharpe_annualized,
        "avg_exposure": avg_exposure,
        "pct_time_in_market": pct_time_in_market,
        "total_fees_usd": float(total_fees_usd),
        "total_slippage_usd": float(total_slippage_usd),
        "total_funding_usd": float(total_funding_usd),
        "turnover": float(turnover),
        "spy_total_return": None,
        "total_return_gap_pp": None,
        "terminal_wealth_ratio": None,
        "yearly_returns": yearly_returns,
        "single_year_dominated": single_year_dominated,
    }

    if spy_equity is not None:
        spy = _as_series(spy_equity, "spy_equity")
        if len(spy) != len(eq):
            raise ValueError("spy_equity length mismatch")
        spyv = spy.to_numpy(dtype=np.float64)
        if np.any(spyv <= 0):
            raise ValueError("spy_equity values must be positive")
        spy_total_return = float(spyv[-1] / spyv[0] - 1.0)
        out["spy_total_return"] = spy_total_return
        out["total_return_gap_pp"] = float((total_return - spy_total_return) * 100.0)
        out["terminal_wealth_ratio"] = float((terminal_equity / initial_equity) / (spyv[-1] / spyv[0]))

    out.update(_trade_concentration(trades_df))
    return out


def _expected_max_sr(sigma_sr: float, trials: int) -> float:
    if trials <= 1:
        return 0.0
    gamma = 0.5772156649015329
    return float(
        sigma_sr
        * (
            (1.0 - gamma) * stats.norm.ppf(1.0 - 1.0 / trials)
            + gamma * stats.norm.ppf(1.0 - 1.0 / (trials * math.e))
        )
    )


def compute_dsr(
    returns: np.ndarray,
    *,
    trial_sharpes: np.ndarray | list[float] | None = None,
    trial_sharpes_annualized: bool = False,
    n_trials: int | None = None,
    periods_per_year: float = 252.0,
    sensitivity_trials: int = 100,
) -> dict[str, Any]:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    ``trial_sharpes`` defaults to per-bar Sharpes. If ``trial_sharpes_annualized=True``,
    each entry is divided by ``sqrt(periods_per_year)`` before computing dispersion.
    Reports Lo (2002) lag-1 variance-ratio factor ``q_lo = max(1e-6, 1 + 2 * autocorr_lag1)``
    and ``sharpe_lo2002_annualized`` alongside ``iid_warning``.
    """
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if sensitivity_trials < 1:
        raise ValueError("sensitivity_trials must be >= 1")
    if n_trials is not None and n_trials < 1:
        raise ValueError("n_trials must be >= 1")

    raw_r = np.asarray(returns, dtype=np.float64)
    raw_len = int(raw_r.size)
    r = raw_r[np.isfinite(raw_r)]
    t = int(len(r))
    n_non_finite_dropped = int(raw_len - t)
    base: dict[str, Any] = {
        "status": "inconclusive",
        "sharpe_annualized": None,
        "sharpe_per_bar": None,
        "sharpe_lo2002_annualized": None,
        "autocorr_lag1": None,
        "q_lo": None,
        "iid_warning": False,
        "skewness": None,
        "kurtosis": None,
        "n_obs": t,
        "n_non_finite_dropped": n_non_finite_dropped,
        "n_trials": None,
        "dispersion_source": None,
        "expected_max_sr_per_bar": None,
        "dsr": None,
        "dsr_100": None,
        "passes_dsr_100_gate": False,
    }
    if t < 20:
        base["reason"] = "insufficient_observations"
        return base
    std = float(np.std(r, ddof=1))
    if std < 1e-12:
        base["reason"] = "zero_variance"
        return base

    mean_r = float(np.mean(r))
    sr_bar = float(mean_r / std)
    sr_ann = float(sr_bar * math.sqrt(periods_per_year))
    centered = r - mean_r
    denom_acf = float(np.sum(centered ** 2))
    autocorr_lag1 = float(np.dot(centered[:-1], centered[1:]) / denom_acf) if denom_acf > 0 else 0.0
    q_lo = float(max(1e-6, 1.0 + 2.0 * autocorr_lag1))
    sharpe_lo2002_annualized = float(sr_ann / math.sqrt(q_lo)) if q_lo > 0 else None
    iid_warning = bool(abs(autocorr_lag1) > 0.1)

    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))

    measured_sigma = None
    measured_m = None
    if trial_sharpes is not None:
        ts = np.asarray(list(trial_sharpes), dtype=np.float64)
        ts = ts[np.isfinite(ts)]
        if trial_sharpes_annualized:
            ts = ts / math.sqrt(periods_per_year)
        if ts.size >= 2:
            var_ts = float(np.var(ts, ddof=1))
            if var_ts > 0:
                measured_sigma = float(math.sqrt(var_ts))
                measured_m = int(n_trials) if n_trials is not None else int(ts.size)

    if measured_sigma is not None and measured_m is not None:
        sigma_sr = measured_sigma
        m = max(1, measured_m)
        dispersion_source = "measured"
    else:
        sigma_sr = float(math.sqrt(1.0 / max(1, t - 1)))
        m = int(n_trials) if n_trials is not None else (int(len(trial_sharpes)) if trial_sharpes is not None else 1)
        m = max(1, m)
        dispersion_source = "null_fallback"

    sr0 = _expected_max_sr(sigma_sr, m)
    sr0_100 = _expected_max_sr(sigma_sr, sensitivity_trials)

    denom_sq = 1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar ** 2)
    if denom_sq <= 0 or not math.isfinite(denom_sq):
        base.update(
            {
                "sharpe_annualized": sr_ann,
                "sharpe_per_bar": sr_bar,
                "sharpe_lo2002_annualized": sharpe_lo2002_annualized,
                "autocorr_lag1": autocorr_lag1,
                "q_lo": q_lo,
                "iid_warning": iid_warning,
                "skewness": skew,
                "kurtosis": kurt,
                "n_trials": m,
                "dispersion_source": dispersion_source,
                "expected_max_sr_per_bar": sr0,
                "reason": "invalid_denom",
            }
        )
        return base

    denom = math.sqrt(denom_sq)
    scale = math.sqrt(max(1, t - 1))
    dsr = float(stats.norm.cdf((sr_bar - sr0) * scale / denom))
    dsr_100 = float(stats.norm.cdf((sr_bar - sr0_100) * scale / denom))

    return {
        "status": "ok",
        "sharpe_annualized": sr_ann,
        "sharpe_per_bar": sr_bar,
        "sharpe_lo2002_annualized": sharpe_lo2002_annualized,
        "autocorr_lag1": autocorr_lag1,
        "q_lo": q_lo,
        "iid_warning": iid_warning,
        "skewness": skew,
        "kurtosis": kurt,
        "n_obs": t,
        "n_non_finite_dropped": n_non_finite_dropped,
        "n_trials": m,
        "dispersion_source": dispersion_source,
        "expected_max_sr_per_bar": sr0,
        "dsr": dsr,
        "dsr_100": dsr_100,
        "passes_dsr_100_gate": bool(dsr_100 >= 0.85),
    }


def compute_cscv_pbo(
    returns_matrix: np.ndarray,
    *,
    n_splits: int = 8,
    objective: str = "sharpe",
) -> dict[str, Any]:
    """Combinatorially Symmetric Cross-Validation PBO (Bailey et al., 2015)."""
    if objective not in {"sharpe", "log_growth"}:
        raise ValueError("objective must be 'sharpe' or 'log_growth'")

    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2:
        return {"status": "inconclusive", "reason": "returns_matrix_must_be_2d"}
    t_len, n_strats_raw = mat.shape
    if n_strats_raw < 2:
        return {"status": "inconclusive", "reason": "need_at_least_2_strategies"}
    if n_splits < 4 or n_splits % 2 != 0:
        return {"status": "inconclusive", "reason": "n_splits_must_be_even_and_ge_4"}
    if t_len < n_splits * 5:
        return {
            "status": "inconclusive",
            "reason": "insufficient_rows_for_splits",
            "n_splits": int(n_splits),
            "n_obs": int(t_len),
        }
    if not np.all(np.isfinite(mat)):
        return {"status": "inconclusive", "reason": "non_finite_returns"}

    unique_cols: list[int] = []
    for j in range(n_strats_raw):
        col = mat[:, j]
        if not any(np.array_equal(col, mat[:, u]) for u in unique_cols):
            unique_cols.append(j)
    n_duplicate_cols_dropped = int(n_strats_raw - len(unique_cols))
    if len(unique_cols) < 2:
        return {
            "status": "inconclusive",
            "reason": "fewer_than_2_unique_strategies",
            "n_duplicate_cols_dropped": n_duplicate_cols_dropped,
            "n_strategies": int(len(unique_cols)),
        }
    mat = mat[:, unique_cols]
    n_strats = int(mat.shape[1])

    block_size = t_len // n_splits
    if block_size < 5:
        return {"status": "inconclusive", "reason": "block_too_small"}
    trimmed = mat[: block_size * n_splits, :]
    n_tail_rows_dropped = int(t_len - block_size * n_splits)
    if np.any(np.std(trimmed, axis=0, ddof=1) < 1e-12):
        return {
            "status": "inconclusive",
            "reason": "zero_variance_columns",
            "n_duplicate_cols_dropped": n_duplicate_cols_dropped,
            "n_tail_rows_dropped": n_tail_rows_dropped,
        }
    if objective == "log_growth" and np.any(trimmed <= -1.0):
        return {"status": "inconclusive", "reason": "non_positive_wealth_in_log_growth"}

    blocks = [trimmed[i * block_size : (i + 1) * block_size, :] for i in range(n_splits)]

    def score(x: np.ndarray) -> np.ndarray:
        if objective == "log_growth":
            return np.sum(np.log1p(x), axis=0)
        mu = np.mean(x, axis=0)
        sd = np.std(x, axis=0, ddof=1)
        return np.where(sd > 1e-12, mu / sd, 0.0)

    half = n_splits // 2
    all_idx = set(range(n_splits))
    logits: list[float] = []
    oos_ranks: list[float] = []
    n_is_ties = 0

    for is_indices in itertools.combinations(range(n_splits), half):
        oos_indices = sorted(all_idx - set(is_indices))
        is_mat = np.vstack([blocks[i] for i in is_indices])
        oos_mat = np.vstack([blocks[i] for i in oos_indices])

        is_scores = score(is_mat)
        oos_scores = score(oos_mat)
        if not np.all(np.isfinite(is_scores)) or not np.all(np.isfinite(oos_scores)):
            continue

        max_is = float(np.max(is_scores))
        tied_best = np.flatnonzero(is_scores >= max_is - 1e-12)
        if len(tied_best) > 1:
            n_is_ties += 1
        oos_all_ranks = stats.rankdata(oos_scores, method="average")
        rank_best = float(np.median(oos_all_ranks[tied_best]))
        w_bar = rank_best / (n_strats + 1.0)
        w_bar = min(max(w_bar, 1e-6), 1.0 - 1e-6)
        logits.append(float(math.log(w_bar / (1.0 - w_bar))))
        oos_ranks.append(float(rank_best / n_strats))

    if not logits:
        return {"status": "inconclusive", "reason": "no_valid_partitions"}

    logits_arr = np.asarray(logits, dtype=np.float64)
    pbo = float(np.mean(logits_arr <= 0.0))
    return {
        "status": "ok",
        "pbo": pbo,
        "median_oos_rank_pct": float(np.median(np.asarray(oos_ranks, dtype=np.float64))),
        "n_combinations": int(len(logits)),
        "n_strategies": int(n_strats),
        "n_splits": int(n_splits),
        "n_duplicate_cols_dropped": n_duplicate_cols_dropped,
        "n_tail_rows_dropped": n_tail_rows_dropped,
        "n_is_ties": int(n_is_ties),
        "passes_pbo_gate": bool(pbo < 0.25),
    }


def adjust_pvalues(
    pvalues: dict[str, float | None],
    *,
    family_size: int | None = None,
) -> dict[str, dict[str, float | None]]:
    """Holm-Bonferroni and Benjamini-Hochberg adjusted p-values.

    ``None`` entries keep ``holm: None, bh: None`` while preserving the
    prespecified family size ``m`` (defaulting to ``len(pvalues)``) so
    inconclusive tests do not shrink the multiplicity denominator.
    """
    items = list(pvalues.items())
    valid: list[tuple[str, float]] = []
    out: dict[str, dict[str, float | None]] = {
        k: {"p_value": (None if v is None else float(v)), "holm": None, "bh": None}
        for k, v in items
    }
    for k, v in items:
        if v is None:
            continue
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
            raise ValueError(f"p-value for {k!r} must be finite and in [0, 1]")
        valid.append((k, fv))

    if family_size is not None and isinstance(family_size, bool):
        raise ValueError("family_size must be an integer or None")
    m = len(items) if family_size is None else int(family_size)
    if m < len(valid):
        raise ValueError(f"family_size ({m}) must be >= number of valid p-values ({len(valid)})")

    if not valid:
        return out

    sorted_valid = sorted(valid, key=lambda kv: kv[1])

    # Holm-Bonferroni step-down (FWER) using full prespecified family size m
    prev_holm = 0.0
    holm_adj: dict[str, float] = {}
    for i, (k, p) in enumerate(sorted_valid, start=1):
        val = max(prev_holm, min(1.0, p * (m - i + 1)))
        holm_adj[k] = min(1.0, val)
        prev_holm = holm_adj[k]

    # Benjamini-Hochberg step-up (FDR) using full prespecified family size m
    k_valid = len(sorted_valid)
    prev_bh = 1.0
    bh_adj: dict[str, float] = {}
    for rank, (k, p) in enumerate(reversed(sorted_valid), start=0):
        i = k_valid - rank
        val = min(prev_bh, min(1.0, p * m / i))
        bh_adj[k] = val
        prev_bh = val

    for k, _ in valid:
        out[k]["holm"] = float(holm_adj[k])
        out[k]["bh"] = float(bh_adj[k])
    return out


def build_leave_one_group_out_events(events_df: pd.DataFrame, drop_group: str) -> pd.DataFrame:
    """Recompute D events after dropping one active group.

    Sets ``drop_group`` to ``"neutral"`` only where it was not ``"unavailable"``
    so missing-data masks remain identical, then recomputes via ``d_votes.decide``
    and ``d_votes.transition`` per symbol.
    """
    if drop_group not in _GROUPS:
        raise ValueError(f"drop_group must be one of {list(_GROUPS)}, got {drop_group!r}")
    required = {"open_ms", "end_ms", "model_available_ms", "symbol", "flow_group", "positioning", "cross"}
    missing = required - set(events_df.columns)
    if missing:
        raise ValueError(f"events_df missing required columns: {sorted(missing)}")

    df = events_df.copy().sort_values(["symbol", "open_ms"]).reset_index(drop=True)

    out_rows: list[dict[str, Any]] = []
    prev_by_symbol: dict[str, dict[str, Any] | None] = {}
    for row in df.itertuples(index=False):
        flow_group = str(row.flow_group)
        positioning = str(row.positioning)
        cross = str(row.cross)

        if drop_group == "flow_group" and flow_group != "unavailable":
            flow_group = "neutral"
        if drop_group == "positioning" and positioning != "unavailable":
            positioning = "neutral"
        if drop_group == "cross" and cross != "unavailable":
            cross = "neutral"

        # Passing flow_group as flow and absorption="neutral" preserves all 5 group states identically under decide().
        decision = decide(flow_group, "neutral", positioning, cross)

        symbol = str(row.symbol)
        is_event = transition(prev_by_symbol.get(symbol), decision)
        prev_by_symbol[symbol] = decision
        votes = int(decision["votes"])
        bucket = str(decision["bucket"])
        reason = "trigger" if is_event else ("repeat" if votes else bucket)

        out_rows.append(
            {
                "open_ms": int(row.open_ms),
                "end_ms": int(row.end_ms),
                "model_available_ms": int(row.model_available_ms),
                "symbol": symbol,
                "direction": str(decision["direction"]),
                "votes": votes,
                "bucket": bucket,
                "two_plus": bool(votes >= 2),
                "event": bool(is_event),
                "reason": reason,
                "flow_group": flow_group,
                "positioning": positioning,
                "cross": cross,
                "dropped_group": drop_group,
            }
        )

    if not out_rows:
        return pd.DataFrame(
            columns=[
                "open_ms", "end_ms", "model_available_ms", "symbol", "direction",
                "votes", "bucket", "two_plus", "event", "reason",
                "flow_group", "positioning", "cross", "dropped_group",
            ]
        )
    return pd.DataFrame(out_rows).sort_values(["open_ms", "symbol"]).reset_index(drop=True)


def build_price_only_events(bars_30m_by_symbol: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Causal price-only 48-bar sweep-and-reclaim control events.

    Uses strict ``shift(1)`` prior 48-bar high/low extremes, suppresses the first
    2,880 warmup slots per symbol, and tracks transitions via ``d_votes.decide``
    and ``d_votes.transition``.
    """
    required = {"open_ms", "high", "low", "close"}
    rows_out: list[dict[str, Any]] = []

    for symbol, bars in bars_30m_by_symbol.items():
        if not isinstance(bars, pd.DataFrame):
            raise ValueError(f"bars for {symbol!r} must be a DataFrame")
        missing = required - set(bars.columns)
        if missing:
            raise ValueError(f"bars for {symbol!r} missing columns: {sorted(missing)}")

        df = bars.copy().sort_values("open_ms").reset_index(drop=True)
        for col in ("open_ms", "high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        prior_high = df["high"].shift(1).rolling(window=48, min_periods=48).max().to_numpy(dtype=np.float64)
        prior_low = df["low"].shift(1).rolling(window=48, min_periods=48).min().to_numpy(dtype=np.float64)
        opens = df["open_ms"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        lows = df["low"].to_numpy(dtype=np.float64)
        closes = df["close"].to_numpy(dtype=np.float64)

        prev: dict[str, Any] | None = None
        for i in range(len(df)):
            if not np.isfinite(opens[i]):
                continue
            open_ms = int(opens[i])
            end_ms = open_ms + _STEP_MS
            model_available_ms = end_ms + _MODEL_DELAY_MS

            high = highs[i]
            low = lows[i]
            close = closes[i]
            ph = prior_high[i]
            pl = prior_low[i]
            eligible = (
                i >= _WARMUP_SLOTS
                and np.isfinite(ph)
                and np.isfinite(pl)
                and np.isfinite(high)
                and np.isfinite(low)
                and np.isfinite(close)
            )

            if not eligible:
                raw_dir = "neutral"
                reason = "price_only_warmup_or_missing"
            else:
                reclaimed_short = high > ph and close < ph
                reclaimed_long = low < pl and close > pl
                if reclaimed_long and reclaimed_short:
                    raw_dir = "conflicted"
                    reason = "price_only_both_sweeps"
                elif reclaimed_long:
                    raw_dir = "long"
                    reason = "price_only_sweep_reclaim_long"
                elif reclaimed_short:
                    raw_dir = "short"
                    reason = "price_only_sweep_reclaim_short"
                else:
                    raw_dir = "neutral"
                    reason = "price_only_no_signal"

            # Map the price-only signal into flow_group so transition() detects state changes properly.
            decision = decide(raw_dir, "neutral", "neutral", "neutral")
            is_event = transition(prev, decision)
            prev = decision
            votes = int(decision["votes"])
            if is_event:
                final_reason = reason
            elif votes:
                final_reason = "repeat"
            else:
                final_reason = reason

            rows_out.append(
                {
                    "open_ms": open_ms,
                    "end_ms": end_ms,
                    "model_available_ms": model_available_ms,
                    "symbol": str(symbol),
                    "direction": str(decision["direction"]),
                    "votes": votes,
                    "bucket": str(decision["bucket"]),
                    "two_plus": bool(votes >= 2),
                    "event": bool(is_event),
                    "reason": final_reason,
                }
            )

    if not rows_out:
        return pd.DataFrame(
            columns=[
                "open_ms", "end_ms", "model_available_ms", "symbol", "direction",
                "votes", "bucket", "two_plus", "event", "reason",
            ]
        )
    return pd.DataFrame(rows_out).sort_values(["open_ms", "symbol"]).reset_index(drop=True)


def _ny_session_buckets(open_ms_series: pd.Series) -> pd.Series:
    dt_ny = pd.to_datetime(open_ms_series.astype("int64"), unit="ms", utc=True).dt.tz_convert(_NY_TZ)
    weekday = dt_ny.dt.day_of_week
    minutes = dt_ny.dt.hour * 60 + dt_ny.dt.minute
    is_weekend = weekday >= 5
    is_regular = (~is_weekend) & (minutes >= 9 * 60 + 30) & (minutes < 16 * 60)
    return pd.Series(
        np.where(is_weekend, "weekend", np.where(is_regular, "ny_regular", "ny_off_hours")),
        index=open_ms_series.index,
    )


def _causal_vol_tercile_frame(bars: pd.DataFrame) -> pd.DataFrame:
    if "open_ms" not in bars.columns or "close" not in bars.columns:
        raise ValueError("bars DataFrame must contain open_ms and close")
    df = bars[["open_ms", "close"]].copy()
    df["open_ms"] = pd.to_numeric(df["open_ms"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["open_ms"]).sort_values("open_ms").drop_duplicates("open_ms").reset_index(drop=True)
    df["open_ms"] = df["open_ms"].astype("int64")
    df["slot_idx"] = np.arange(len(df), dtype=np.int64)

    close_pos = df["close"].where(df["close"] > 0)
    log_ret = np.log(close_pos / close_pos.shift(1))
    vol = log_ret.rolling(window=48, min_periods=24).std(ddof=1)
    prior_vol = vol.shift(1)
    q33 = prior_vol.rolling(window=_WARMUP_SLOTS, min_periods=30).quantile(1.0 / 3.0)
    q67 = prior_vol.rolling(window=_WARMUP_SLOTS, min_periods=30).quantile(2.0 / 3.0)

    valid = vol.notna() & q33.notna() & q67.notna()
    tercile = np.full(len(df), -1, dtype=np.int64)
    vol_arr = vol.to_numpy(dtype=np.float64)
    q33_arr = q33.to_numpy(dtype=np.float64)
    q67_arr = q67.to_numpy(dtype=np.float64)
    valid_arr = valid.to_numpy(dtype=bool)
    tercile[valid_arr & (vol_arr <= q33_arr)] = 0
    tercile[valid_arr & (vol_arr > q33_arr) & (vol_arr <= q67_arr)] = 1
    tercile[valid_arr & (vol_arr > q67_arr)] = 2

    df["causal_vol_tercile"] = tercile
    df["has_full_warmup"] = len(df) > _WARMUP_SLOTS
    return df[["open_ms", "slot_idx", "causal_vol_tercile", "has_full_warmup"]]


def sample_matched_random_events(
    events_df: pd.DataFrame,
    target_mask: pd.Series,
    bars_30m_by_symbol: dict[str, pd.DataFrame],
    *,
    seed: int = 42,
    min_gap_ms: int = 0,
    allow_replacement: bool = False,
) -> pd.DataFrame:
    """Draw deterministic matched random entries with the same count as ``target_mask``.

    Matches each target trigger by ``(symbol, direction, ny_session_bucket, causal_vol_tercile)``
    across eligible non-warmup, non-unavailable bars. Enforces per-symbol non-overlap
    when ``min_gap_ms > 0`` and records match tiers & diagnostics.
    """
    required = {"open_ms", "symbol", "direction"}
    missing = required - set(events_df.columns)
    if missing:
        raise ValueError(f"events_df missing required columns: {sorted(missing)}")
    if not isinstance(bars_30m_by_symbol, dict) or not bars_30m_by_symbol:
        raise ValueError("bars_30m_by_symbol must be a non-empty dict of DataFrames")
    if min_gap_ms < 0:
        raise ValueError("min_gap_ms must be >= 0")

    mask = _as_bool_mask(target_mask, events_df.index)
    out_cols = [
        "open_ms", "end_ms", "model_available_ms", "symbol", "direction",
        "votes", "bucket", "two_plus", "event", "reason",
        "ny_session_bucket", "causal_vol_tercile",
        "match_tier", "target_ny_session_bucket", "target_vol_tercile",
    ]
    tier_counts: dict[str, int] = {
        "exact_non_target": 0,
        "exact_any": 0,
        "session_only": 0,
        "symbol_only": 0,
        "replaced": 0,
    }
    if not bool(mask.any()):
        empty = pd.DataFrame(columns=out_cols)
        empty.attrs["match_diagnostics"] = {
            "requested": 0,
            "sampled": 0,
            "tier_counts": tier_counts,
            "n_relaxed": 0,
            "n_replaced": 0,
        }
        return empty

    df = events_df.copy()
    df["_is_target"] = mask.to_numpy(dtype=bool)
    df["ny_session_bucket"] = _ny_session_buckets(df["open_ms"])

    vol_frames = []
    for sym, bars in bars_30m_by_symbol.items():
        if not isinstance(bars, pd.DataFrame):
            raise ValueError(f"bars for {sym!r} must be a DataFrame")
        vf = _causal_vol_tercile_frame(bars)
        vf["symbol"] = str(sym)
        vol_frames.append(vf)
    vol_all = pd.concat(vol_frames, ignore_index=True)

    df = df.merge(vol_all, on=["symbol", "open_ms"], how="left")
    targets = df[df["_is_target"]].copy()
    if not targets["direction"].isin(_DIRECTIONAL).all():
        raise ValueError("target_mask must select only directional ('long'/'short') rows")

    # Identify eligible non-warmup, non-unavailable candidate bars.
    non_unavailable = df["direction"].ne("unavailable")
    if "bucket" in df.columns:
        non_unavailable &= df["bucket"].ne("unavailable")
    for grp in _GROUPS:
        if grp in df.columns:
            non_unavailable &= df[grp].ne("unavailable")
    if "reason" in df.columns:
        non_unavailable &= df["reason"].ne("price_only_warmup_or_missing")

    slot_idx = df["slot_idx"].fillna(-1).astype("int64")
    has_full_warmup = df["has_full_warmup"].fillna(False).astype(bool)
    non_warmup = (~has_full_warmup) | (slot_idx >= _WARMUP_SLOTS)
    vol_ok = df["causal_vol_tercile"].fillna(-1).astype("int64") >= 0
    df["_eligible"] = non_unavailable & non_warmup & vol_ok

    eligible_pool = df[df["_eligible"]].sort_values(["symbol", "open_ms"]).reset_index(drop=True)
    targets_sorted = targets.sort_values(["symbol", "open_ms"]).reset_index(drop=True)

    if targets_sorted["causal_vol_tercile"].fillna(-1).astype("int64").lt(0).any():
        raise ValueError("target_mask includes bars without valid causal_vol_tercile")

    rng = np.random.default_rng(seed)
    used_keys: set[tuple[str, int]] = set()
    used_open_by_sym: dict[str, list[int]] = {}
    sampled_rows: list[dict[str, Any]] = []
    n_requested = int(len(targets_sorted))

    group_cols = ["symbol", "direction", "ny_session_bucket", "causal_vol_tercile"]
    for (sym, direction, ny_bucket, vol_tercile), grp in targets_sorted.groupby(group_cols, sort=True):
        sym_str = str(sym)
        need = int(len(grp))
        sym_pool = eligible_pool[eligible_pool["symbol"] == sym_str]
        if sym_pool.empty:
            raise ValueError(f"No eligible non-warmup, non-unavailable bars available for symbol {sym_str!r}")

        stratum = sym_pool[
            (sym_pool["ny_session_bucket"] == ny_bucket)
            & (sym_pool["causal_vol_tercile"] == vol_tercile)
        ]
        # Prefer unused, non-target bars in the exact stratum; relax progressively only if the stratum is smaller than need.
        tiers = [
            ("exact_non_target", stratum[~stratum["_is_target"]]),
            ("exact_any", stratum),
            ("session_only", sym_pool[sym_pool["ny_session_bucket"] == ny_bucket]),
            ("symbol_only", sym_pool),
        ]
        chosen_records: list[tuple[str, pd.Series]] = []
        sym_used_opens = used_open_by_sym.setdefault(sym_str, [])

        for tier_name, tier in tiers:
            if len(chosen_records) >= need:
                break
            if tier.empty:
                continue
            remaining = need - len(chosen_records)
            tier_opens = tier["open_ms"].to_numpy(dtype=np.int64)
            if min_gap_ms > 0 and sym_used_opens:
                used_arr = np.asarray(sym_used_opens, dtype=np.int64)
                conflict = np.any(np.abs(tier_opens[:, None] - used_arr[None, :]) < min_gap_ms, axis=1)
                avail = tier[~conflict]
            else:
                avail_mask = [(sym_str, int(o)) not in used_keys for o in tier_opens]
                avail = tier[avail_mask]
            if avail.empty:
                continue

            if min_gap_ms == 0:
                take = min(remaining, len(avail))
                picks = rng.choice(len(avail), size=take, replace=False)
                for idx_pick in np.sort(picks):
                    rec = avail.iloc[int(idx_pick)]
                    o_int = int(rec["open_ms"])
                    used_keys.add((sym_str, o_int))
                    sym_used_opens.append(o_int)
                    chosen_records.append((tier_name, rec))
            else:
                avail_opens = avail["open_ms"].to_numpy(dtype=np.int64)
                perm = rng.permutation(len(avail))
                for idx_pick in perm:
                    if len(chosen_records) >= need:
                        break
                    o_int = int(avail_opens[int(idx_pick)])
                    if any(abs(o_int - prev_o) < min_gap_ms for prev_o in sym_used_opens):
                        continue
                    rec = avail.iloc[int(idx_pick)]
                    used_keys.add((sym_str, o_int))
                    sym_used_opens.append(o_int)
                    chosen_records.append((tier_name, rec))

        if len(chosen_records) < need and allow_replacement:
            remaining = need - len(chosen_records)
            fallback_pool = stratum if not stratum.empty else sym_pool
            picks = rng.choice(len(fallback_pool), size=remaining, replace=True)
            for idx_pick in picks:
                chosen_records.append(("replaced", fallback_pool.iloc[int(idx_pick)]))

        for tier_name, rec in chosen_records:
            tier_counts[tier_name] += 1
            open_ms = int(rec["open_ms"])
            end_ms = int(rec["end_ms"]) if "end_ms" in rec.index and pd.notna(rec["end_ms"]) else open_ms + _STEP_MS
            avail_ms = (
                int(rec["model_available_ms"])
                if "model_available_ms" in rec.index and pd.notna(rec["model_available_ms"])
                else end_ms + _MODEL_DELAY_MS
            )
            sampled_rows.append(
                {
                    "open_ms": open_ms,
                    "end_ms": end_ms,
                    "model_available_ms": avail_ms,
                    "symbol": sym_str,
                    "direction": str(direction),
                    "votes": 1,
                    "bucket": "single",
                    "two_plus": False,
                    "event": True,
                    "reason": "matched_random",
                    "ny_session_bucket": str(rec["ny_session_bucket"]),
                    "causal_vol_tercile": int(rec["causal_vol_tercile"]),
                    "match_tier": tier_name,
                    "target_ny_session_bucket": str(ny_bucket),
                    "target_vol_tercile": int(vol_tercile),
                }
            )

    out_df = pd.DataFrame(sampled_rows, columns=out_cols)
    if not out_df.empty:
        out_df = out_df.sort_values(["open_ms", "symbol"]).reset_index(drop=True)
    out_df.attrs["match_diagnostics"] = {
        "requested": n_requested,
        "sampled": int(len(out_df)),
        "tier_counts": tier_counts,
        "n_relaxed": int(tier_counts["session_only"] + tier_counts["symbol_only"]),
        "n_replaced": int(tier_counts["replaced"]),
    }
    return out_df
