"""Offline unit tests for Candidate D statistical inference, controls, and overfitting gates."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from ml_bot.d_stats import (
    adjust_pvalues,
    build_leave_one_group_out_events,
    build_price_only_events,
    compute_cscv_pbo,
    compute_dsr,
    decluster_episodes,
    paired_block_bootstrap,
    portfolio_metrics,
    sample_matched_random_events,
)

_STEP_MS = 1_800_000
_HOUR_MS = 3_600_000
_DAY_MS = 86_400_000


def _make_bars(symbol_seed: int, n_bars: int, start_ms: int = 1_640_995_200_000) -> pd.DataFrame:
    rng = np.random.default_rng(symbol_seed)
    opens = start_ms + np.arange(n_bars, dtype=np.int64) * _STEP_MS
    rets = rng.normal(0.0, 0.004, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(rets))
    spread = np.abs(rng.normal(0.002, 0.001, size=n_bars)) + 0.0005
    high = close * (1.0 + spread)
    low = close * (1.0 - spread)
    return pd.DataFrame({"open_ms": opens, "high": high, "low": low, "close": close})


def _neutral_events(bars_by_sym: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for sym, bars in bars_by_sym.items():
        for i, open_ms in enumerate(bars["open_ms"]):
            state = "unavailable" if i < 2880 else "neutral"  # warmup
            rows.append(
                {
                    "open_ms": int(open_ms),
                    "end_ms": int(open_ms) + _STEP_MS,
                    "model_available_ms": int(open_ms) + _STEP_MS + 300_000,
                    "symbol": sym,
                    "direction": state,
                    "votes": 0,
                    "bucket": state,
                    "two_plus": False,
                    "event": False,
                    "reason": state,
                    "flow_group": state,
                    "positioning": state,
                    "cross": state,
                }
            )
    return pd.DataFrame(rows)


def test_decluster_episodes_overlapping_separated_and_inconclusive() -> None:
    base = 1_650_000_000_000
    rows = [
        # Cluster 1: BTC at 0h, ETH at +2h, BTC at +23h59m59s (all within 24h of 0h)
        {
            "open_ms": base,
            "symbol": "BTCUSDT",
            "direction": "long",
            "bucket": "pair",
            "event": True,
            "flow_group": "long",
            "positioning": "long",
            "cross": "neutral",
        },
        {
            "open_ms": base + 2 * _HOUR_MS,
            "symbol": "ETHUSDT",
            "direction": "long",
            "bucket": "pair",
            "event": True,
            "flow_group": "long",
            "positioning": "neutral",
            "cross": "long",
        },
        {
            "open_ms": base + 24 * _HOUR_MS - 1,
            "symbol": "BTCUSDT",
            "direction": "long",
            "bucket": "triple",
            "event": True,
            "flow_group": "long",
            "positioning": "long",
            "cross": "long",
        },
        # Cluster 2: exact +24h boundary starts a new joint episode
        {
            "open_ms": base + 24 * _HOUR_MS,
            "symbol": "ETHUSDT",
            "direction": "short",
            "bucket": "single",
            "event": True,
            "flow_group": "neutral",
            "positioning": "short",
            "cross": "neutral",
        },
        # Non-event repeat row should be ignored
        {
            "open_ms": base + 48 * _HOUR_MS,
            "symbol": "BTCUSDT",
            "direction": "long",
            "bucket": "single",
            "event": False,
            "flow_group": "long",
            "positioning": "neutral",
            "cross": "neutral",
        },
    ]
    df = pd.DataFrame(rows)
    res = decluster_episodes(df, horizon_ms=24 * _HOUR_MS, min_episodes=100)

    assert res["raw_triggers"] == 4
    assert res["joint_episodes"] == 2
    # BTC: 0h and 24h-1ms -> 1 episode; ETH: 2h and 24h -> 1 episode => sum = 2.
    assert res["per_symbol_episodes"] == 2
    assert res["overlap_rate"] == pytest.approx(1.0 - 2 / 4)
    assert res["inconclusive_sample"] is True

    two_plus = res["buckets"]["two_plus"]
    assert two_plus["raw_triggers"] == 3
    assert two_plus["joint_episodes"] == 1
    assert two_plus["by_symbol_direction"] == {"BTCUSDT:long": 2, "ETHUSDT:long": 1}
    assert two_plus["by_group_combo"]["flow_group+positioning"] == 1
    assert two_plus["by_group_combo"]["flow_group+cross"] == 1
    assert two_plus["by_group_combo"]["triple"] == 1

    # Separated episodes >= 100 clear inconclusive flag
    sep_rows = [
        {
            "open_ms": base + i * 30 * _HOUR_MS,
            "symbol": "BTCUSDT" if i % 2 == 0 else "ETHUSDT",
            "direction": "long",
            "bucket": "pair",
            "event": True,
        }
        for i in range(105)
    ]
    sep_res = decluster_episodes(pd.DataFrame(sep_rows), horizon_ms=24 * _HOUR_MS, min_episodes=100)
    assert sep_res["raw_triggers"] == 105
    assert sep_res["joint_episodes"] == 105
    assert sep_res["overlap_rate"] == pytest.approx(0.0)
    assert sep_res["inconclusive_sample"] is False

    # L9: zero joint episodes is always inconclusive even when min_episodes == 0
    empty_res = decluster_episodes(df.iloc[0:0], horizon_ms=24 * _HOUR_MS, min_episodes=0)
    assert empty_res["joint_episodes"] == 0
    assert empty_res["inconclusive_sample"] is True


def test_paired_block_bootstrap_behavior_and_edge_cases() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(0.0002, 0.01, size=240)

    # Identical series -> inconclusive with None CIs and p-values
    ident = paired_block_bootstrap(base, base, block_len=10, n_boot=500, seed=42)
    assert ident["status"] == "inconclusive"
    assert ident["ann_log_diff"] == pytest.approx(0.0)
    assert ident["wealth_ratio"] == pytest.approx(1.0)
    assert ident["ann_log_diff_ci"] == (None, None)
    assert ident["total_log_diff_ci"] == (None, None)
    assert ident["wealth_ratio_ci"] == (None, None)
    assert ident["se_ann_log_diff"] is None
    assert ident["p_value_two_sided"] is None
    assert ident["p_value_greater"] is None

    # Strong alpha (with realistic noise) -> positive CI strictly > 0 and deterministic
    strong_a = base + rng.normal(0.004, 0.003, size=240)
    res1 = paired_block_bootstrap(strong_a, base, block_len=10, n_boot=1000, seed=42)
    res2 = paired_block_bootstrap(strong_a, base, block_len=10, n_boot=1000, seed=42)
    assert res1["status"] == "ok"
    assert res1 == res2
    assert res1["ann_log_diff_ci"][0] > 0.0
    assert res1["total_log_diff_ci"][0] > 0.0
    assert res1["wealth_ratio_ci"][0] > 1.0
    assert res1["p_value_two_sided"] < 0.01
    assert res1["p_value_greater"] < 0.01

    # Too short -> inconclusive
    short = paired_block_bootstrap(np.array([0.01]), np.array([0.0]), n_boot=100)
    assert short["status"] == "inconclusive"

    # Errors on mismatch or non-finite
    with pytest.raises(ValueError, match="length mismatch"):
        paired_block_bootstrap(np.zeros(10), np.zeros(11))
    with pytest.raises(ValueError, match="NaN/inf"):
        paired_block_bootstrap(np.array([0.0, np.nan]), np.array([0.0, 0.0]))


def test_paired_block_bootstrap_floor_large_block_and_h0_calibration() -> None:
    # H3: perfect-win series with positive variance has finite-sample p-value floor 1 / (n_boot + 1) > 0
    n_boot = 250
    perfect_a = np.linspace(0.02, 0.05, 80)
    perfect_b = np.zeros(80)
    perf = paired_block_bootstrap(perfect_a, perfect_b, block_len=5, n_boot=n_boot, seed=7)
    assert perf["status"] == "ok"
    assert perf["p_value_two_sided"] > 0.0
    assert perf["p_value_greater"] > 0.0
    assert perf["p_value_two_sided"] == pytest.approx(1.0 / (n_boot + 1))
    assert perf["p_value_greater"] == pytest.approx(1.0 / (n_boot + 1))

    # block_len > T handles circular full-length shifts cleanly
    rng = np.random.default_rng(99)
    a_short = rng.normal(0.002, 0.01, size=20)
    b_short = rng.normal(0.0, 0.01, size=20)
    big_blk = paired_block_bootstrap(a_short, b_short, block_len=35, n_boot=100, seed=11)
    assert big_blk["status"] == "ok"
    assert big_blk["block_len"] == 35
    assert big_blk["n_obs"] == 20
    assert 0.0 < big_blk["p_value_two_sided"] <= 1.0

    # H0 calibration check: under matched null draws, false positives at 5% are controlled
    pvals_h0 = []
    for s in range(40):
        trial_rng = np.random.default_rng(1000 + s)
        x = trial_rng.normal(0.0, 0.01, size=120)
        y = trial_rng.normal(0.0, 0.01, size=120)
        out = paired_block_bootstrap(x, y, block_len=5, n_boot=200, seed=s)
        assert out["status"] == "ok"
        pvals_h0.append(out["p_value_two_sided"])
    reject_rate = float(np.mean(np.asarray(pvals_h0) < 0.05))
    mean_p = float(np.mean(pvals_h0))
    assert reject_rate <= 0.15
    assert 0.25 <= mean_p <= 0.75


def test_portfolio_metrics_cagr_drawdown_spy_and_concentration() -> None:
    t0 = int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000)
    t_mid = int(datetime(2022, 12, 31, 21, 0, tzinfo=UTC).timestamp() * 1000)
    t_end = int(datetime(2023, 12, 31, 21, 0, tzinfo=UTC).timestamp() * 1000)
    ts = np.array(
        [
            t0,
            t0 + 10 * _DAY_MS,
            t0 + 25 * _DAY_MS,
            t0 + 34 * _DAY_MS,
            t0 + 35 * _DAY_MS,
            t_mid,
            t_mid + 180 * _DAY_MS,
            t_end,
        ],
        dtype=np.int64,
    )
    # Peak 120 at day 10, trough 90 at day 25 (-25% DD), still underwater at day 34 (24 days),
    # recovers to 120 at day 35; ends 2022 at 180 (+80%), ends 2023 at 198 (+10%).
    eq = pd.Series([100.0, 120.0, 90.0, 119.0, 120.0, 180.0, 189.0, 198.0])
    spy = pd.Series([100.0, 102.0, 101.0, 104.0, 105.0, 110.0, 115.0, 120.0])
    exp = pd.Series([0.0, 0.5, 0.5, 0.5, 0.0, 0.5, 0.5, 0.0])

    # Top 5 trades account for > 50% of positive net gain
    trades_conc = pd.DataFrame(
        {
            "net_pnl": [40.0, 20.0, 10.0, 10.0, 10.0, 2.0, 2.0, 2.0, 2.0, 2.0, -5.0],
            "entry_ms": [t0 + i * _DAY_MS for i in range(11)],
        }
    )

    m = portfolio_metrics(
        eq,
        timestamps_ms=ts,
        spy_equity=spy,
        trades_df=trades_conc,
        exposure_series=exp,
        total_fees_usd=12.5,
    )
    expected_years = (t_end - t0) / (365.25 * _DAY_MS)
    expected_cagr = (198.0 / 100.0) ** (1.0 / expected_years) - 1.0

    assert m["cagr"] == pytest.approx(expected_cagr)
    assert m["max_drawdown"] == pytest.approx(-0.25)
    assert m["max_underwater_days"] == 24
    assert m["spy_total_return"] == pytest.approx(0.20)
    assert m["total_return_gap_pp"] == pytest.approx((0.98 - 0.20) * 100.0)
    assert m["terminal_wealth_ratio"] == pytest.approx(1.98 / 1.20)
    assert m["sharpe_annualized"] is not None
    assert m["n_trades"] == 11
    assert m["top1_trade_share"] == pytest.approx(0.40)
    assert m["top5_trade_share"] == pytest.approx(0.90)
    assert m["concentrated_trades"] is True
    assert m["yearly_returns"]["2022"] == pytest.approx(0.80)
    assert m["yearly_returns"]["2023"] == pytest.approx(0.10)
    assert m["single_year_dominated"] is True

    # Balanced across 2 years + flat <5 obs Sharpe None + empty trades_df + exposure_series=None
    ts_short = np.array([t0, t_mid, t_end], dtype=np.int64)
    eq_bal = pd.Series([100.0, 120.0, 144.0])
    m_bal = portfolio_metrics(eq_bal, timestamps_ms=ts_short, trades_df=pd.DataFrame())
    assert m_bal["sharpe_annualized"] is None
    assert m_bal["single_year_dominated"] is False
    assert m_bal["n_trades"] == 0
    assert m_bal["avg_exposure"] is None
    assert m_bal["pct_time_in_market"] is None

    # Aligned spy_timestamps_ms succeeds; misaligned raises ValueError
    m_aligned = portfolio_metrics(
        eq, timestamps_ms=ts, spy_equity=spy, spy_timestamps_ms=ts, exposure_series=exp,
    )
    assert m_aligned["spy_total_return"] == pytest.approx(0.20)
    with pytest.raises(ValueError, match="spy_timestamps_ms"):
        portfolio_metrics(
            eq, timestamps_ms=ts, spy_equity=spy, spy_timestamps_ms=ts + 1000,
        )


def test_compute_dsr_monotonicity_dispersion_and_inconclusive() -> None:
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 0.01, size=250)

    low_sr = compute_dsr(noise + 0.0005, n_trials=20)
    high_sr = compute_dsr(noise + 0.0030, n_trials=20)
    assert low_sr["status"] == "ok" and high_sr["status"] == "ok"
    assert high_sr["dsr"] > low_sr["dsr"]

    # Monotonicity in n_trials
    few_trials = compute_dsr(noise + 0.0020, n_trials=5)
    many_trials = compute_dsr(noise + 0.0020, n_trials=200)
    assert few_trials["dsr"] > many_trials["dsr"]

    # Monotonicity in sample length T
    long_noise = rng.normal(0.0, 0.01, size=1000)
    short_res = compute_dsr((long_noise + 0.002)[:100], n_trials=50)
    long_res = compute_dsr(long_noise + 0.002, n_trials=50)
    assert long_res["dsr"] > short_res["dsr"]

    # Measured dispersion vs null fallback
    trial_sharpes = [0.01, 0.05, 0.08, 0.12, 0.15]
    measured = compute_dsr(noise + 0.0025, trial_sharpes=trial_sharpes)
    fallback = compute_dsr(noise + 0.0025, trial_sharpes=[0.05], n_trials=5)
    assert measured["dispersion_source"] == "measured"
    assert fallback["dispersion_source"] == "null_fallback"
    assert measured["expected_max_sr_per_bar"] != fallback["expected_max_sr_per_bar"]

    # Gate check
    strong = compute_dsr(long_noise + 0.0035, n_trials=10, sensitivity_trials=100)
    assert strong["passes_dsr_100_gate"] == (strong["dsr_100"] >= 0.85)

    # Degenerate -> inconclusive
    assert compute_dsr(np.zeros(100))["status"] == "inconclusive"
    too_short = compute_dsr(rng.normal(0.0, 0.01, size=15))
    assert too_short["status"] == "inconclusive"
    assert too_short["dsr"] is None and too_short["dsr_100"] is None


def test_compute_dsr_annualized_trials_kurtosis_autocorr_and_nonfinite() -> None:
    rng = np.random.default_rng(321)
    returns = rng.normal(0.0008, 0.01, size=4000)

    # M1: trial_sharpes_annualized=True vs False matches when scaled by sqrt(periods_per_year)
    per_bar_ts = [0.01, 0.03, 0.06, 0.09, 0.12]
    ann_ts = [s * np.sqrt(252.0) for s in per_bar_ts]
    res_bar = compute_dsr(returns, trial_sharpes=per_bar_ts, trial_sharpes_annualized=False, periods_per_year=252.0)
    res_ann = compute_dsr(returns, trial_sharpes=ann_ts, trial_sharpes_annualized=True, periods_per_year=252.0)
    assert res_bar["status"] == "ok" and res_ann["status"] == "ok"
    assert res_bar["dsr"] == pytest.approx(res_ann["dsr"])
    assert res_bar["dsr_100"] == pytest.approx(res_ann["dsr_100"])
    assert res_bar["expected_max_sr_per_bar"] == pytest.approx(res_ann["expected_max_sr_per_bar"])

    # Pearson kurtosis ~ 3.0 on normal draws and no iid warning on iid white noise
    assert 2.7 < res_bar["kurtosis"] < 3.3
    assert abs(res_bar["autocorr_lag1"]) < 0.1
    assert res_bar["iid_warning"] is False
    assert res_bar["n_non_finite_dropped"] == 0

    # L8: n_non_finite_dropped reported when NaN/inf filtered out
    dirty = np.concatenate([returns[:100], np.array([np.nan, np.inf, -np.inf])])
    res_dirty = compute_dsr(dirty)
    assert res_dirty["n_obs"] == 100
    assert res_dirty["n_non_finite_dropped"] == 3

    # M2: AR(1) returns trigger autocorr_lag1, iid_warning, and Lo (2002) shrinkage
    ar1 = np.empty(400, dtype=np.float64)
    ar1[0] = 0.002
    eps = rng.normal(0.001, 0.005, size=400)
    for idx in range(1, len(ar1)):
        ar1[idx] = 0.65 * ar1[idx - 1] + eps[idx]
    res_ar = compute_dsr(ar1)
    assert res_ar["status"] == "ok"
    assert res_ar["autocorr_lag1"] > 0.3
    assert res_ar["iid_warning"] is True
    assert res_ar["q_lo"] == pytest.approx(1.0 + 2.0 * res_ar["autocorr_lag1"])
    assert res_ar["sharpe_lo2002_annualized"] == pytest.approx(
        res_ar["sharpe_annualized"] / np.sqrt(res_ar["q_lo"])
    )
    assert abs(res_ar["sharpe_lo2002_annualized"]) < abs(res_ar["sharpe_annualized"])

    # Invalid denominator -> inconclusive with reason="invalid_denom"
    bad_denom = np.array([10.0] * 10 + [11.0] * 10)
    res_bad = compute_dsr(bad_denom)
    assert res_bad["status"] == "inconclusive"
    assert res_bad["reason"] == "invalid_denom"
    assert res_bad["dsr"] is None


def test_compute_cscv_pbo_noise_strong_and_inconclusive() -> None:
    rng = np.random.default_rng(42)
    noise_mat = rng.normal(0.0, 0.01, size=(320, 16))
    noise_pbo = compute_cscv_pbo(noise_mat, n_splits=8, objective="sharpe")
    assert noise_pbo["status"] == "ok"
    assert noise_pbo["n_combinations"] == 70
    assert 0.25 <= noise_pbo["pbo"] <= 0.85
    assert noise_pbo["passes_pbo_gate"] is False

    # Column 0 has a persistent positive edge across every split
    strong_mat = rng.normal(0.0, 0.01, size=(320, 6))
    strong_mat[:, 0] += 0.006
    for obj in ("sharpe", "log_growth"):
        strong_pbo = compute_cscv_pbo(strong_mat, n_splits=8, objective=obj)
        assert strong_pbo["status"] == "ok"
        assert strong_pbo["pbo"] < 0.25
        assert strong_pbo["passes_pbo_gate"] is True

    # Degenerate cases -> inconclusive
    assert compute_cscv_pbo(np.zeros((160, 4)))["status"] == "inconclusive"
    const_col = np.column_stack([np.full(160, 0.001), rng.normal(0.0, 0.01, size=160)])
    assert compute_cscv_pbo(const_col)["status"] == "inconclusive"
    assert compute_cscv_pbo(noise_mat[:, :1])["status"] == "inconclusive"
    assert compute_cscv_pbo(noise_mat, n_splits=7)["status"] == "inconclusive"
    bad = noise_mat.copy()
    bad[10, 2] = np.nan
    assert compute_cscv_pbo(bad)["status"] == "inconclusive"


def test_compute_cscv_pbo_tail_drop_dedup_and_ties() -> None:
    rng = np.random.default_rng(77)
    # T % S != 0 -> reports n_tail_rows_dropped
    base_mat = rng.normal(0.0, 0.01, size=(83, 4))  # 83 % 8 = 3 dropped
    res_tail = compute_cscv_pbo(base_mat, n_splits=8)
    assert res_tail["status"] == "ok"
    assert res_tail["n_tail_rows_dropped"] == 3
    assert res_tail["n_duplicate_cols_dropped"] == 0

    # Duplicate columns dropped cleanly
    dup_mat = np.column_stack([base_mat[:, 0], base_mat[:, 0], base_mat[:, 1], base_mat[:, 2]])
    res_dup = compute_cscv_pbo(dup_mat, n_splits=8)
    assert res_dup["status"] == "ok"
    assert res_dup["n_duplicate_cols_dropped"] == 1
    assert res_dup["n_strategies"] == 3

    # < 2 unique columns after dedup -> inconclusive with reason="fewer_than_2_unique_strategies"
    all_dup = np.column_stack([base_mat[:, 0], base_mat[:, 0], base_mat[:, 0]])
    res_all_dup = compute_cscv_pbo(all_dup, n_splits=8)
    assert res_all_dup["status"] == "inconclusive"
    assert res_all_dup["reason"] == "fewer_than_2_unique_strategies"
    assert res_all_dup["n_duplicate_cols_dropped"] == 2

    # Tied IS and OOS scores: two distinct columns with identical block means/SDs outperforming col_c
    block = np.linspace(0.01, 0.03, 10)
    col_a = np.tile(block, 8)
    col_b = np.tile(block[::-1], 8)  # distinct array, identical mean and std on every block -> exact IS & OOS ties
    col_c = rng.normal(-0.02, 0.005, size=80)
    tie_mat = np.column_stack([col_a, col_b, col_c])
    res_tie = compute_cscv_pbo(tie_mat, n_splits=8, objective="sharpe")
    assert res_tie["status"] == "ok"
    assert res_tie["n_is_ties"] == res_tie["n_combinations"]


def test_adjust_pvalues_manual_holm_bh_and_none() -> None:
    pvals = {"a": 0.01, "b": 0.04, "c": 0.03, "d": None}
    adj = adjust_pvalues(pvals)

    # H4: preserves prespecified family size m=4 even when d is None
    assert adj["d"] == {"p_value": None, "holm": None, "bh": None}
    assert adj["a"]["holm"] == pytest.approx(0.04)
    assert adj["c"]["holm"] == pytest.approx(0.09)
    assert adj["b"]["holm"] == pytest.approx(0.09)

    assert adj["a"]["bh"] == pytest.approx(0.04)
    assert adj["c"]["bh"] == pytest.approx(0.04 * 4.0 / 3.0)
    assert adj["b"]["bh"] == pytest.approx(0.04 * 4.0 / 3.0)

    # Preserves m=4 when 2 of 4 entries are None
    pvals_half_none = {"a": 0.01, "b": 0.04, "c": None, "d": None}
    adj_half = adjust_pvalues(pvals_half_none)
    assert adj_half["c"] == {"p_value": None, "holm": None, "bh": None}
    assert adj_half["d"] == {"p_value": None, "holm": None, "bh": None}
    assert adj_half["a"]["holm"] == pytest.approx(0.04)
    assert adj_half["b"]["holm"] == pytest.approx(0.12)
    assert adj_half["a"]["bh"] == pytest.approx(0.04)
    assert adj_half["b"]["bh"] == pytest.approx(0.08)

    # Explicit family_size smaller than valid count raises ValueError
    with pytest.raises(ValueError, match="family_size"):
        adjust_pvalues(pvals, family_size=2)

    # Tied p-values and boundary p=0, p=1
    adj_ties = adjust_pvalues({"z": 0.0, "t1": 0.02, "t2": 0.02, "one": 1.0})
    assert adj_ties["z"]["holm"] == pytest.approx(0.0)
    assert adj_ties["z"]["bh"] == pytest.approx(0.0)
    assert adj_ties["t1"]["holm"] == pytest.approx(0.06)
    assert adj_ties["t2"]["holm"] == pytest.approx(0.06)
    assert adj_ties["t1"]["bh"] == pytest.approx(0.02 * 4.0 / 3.0)
    assert adj_ties["t2"]["bh"] == pytest.approx(0.02 * 4.0 / 3.0)
    assert adj_ties["one"]["holm"] == pytest.approx(1.0)
    assert adj_ties["one"]["bh"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="finite and in \\[0, 1\\]"):
        adjust_pvalues({"bad": 1.2})


def test_build_price_only_events_warmup_transitions_and_causality() -> None:
    bars_btc = _make_bars(11, 2950)
    # Force a clean sweep-and-reclaim long at slot 2890, repeat at 2891, neutral at 2892, and new long at 2893.
    prior_low = bars_btc.loc[2890 - 48 : 2890 - 1, "low"].min()
    prior_high = bars_btc.loc[2890 - 48 : 2890 - 1, "high"].max()
    mid = (prior_low + prior_high) / 2.0

    # Also put a sweep inside warmup (slot 100) to confirm suppression.
    bars_btc.loc[100, "low"] = bars_btc.loc[52:99, "low"].min() * 0.9
    bars_btc.loc[100, "close"] = bars_btc.loc[52:99, "high"].max() * 0.99

    bars_btc.loc[2890, "low"] = prior_low * 0.98
    bars_btc.loc[2890, "high"] = mid * 1.01
    bars_btc.loc[2890, "close"] = mid
    bars_btc.loc[2891, "low"] = prior_low * 0.97
    bars_btc.loc[2891, "high"] = mid * 1.01
    bars_btc.loc[2891, "close"] = mid
    bars_btc.loc[2892, "low"] = mid * 0.999
    bars_btc.loc[2892, "high"] = mid * 1.001
    bars_btc.loc[2892, "close"] = mid
    bars_btc.loc[2893, "low"] = prior_low * 0.96
    bars_btc.loc[2893, "high"] = mid * 1.01
    bars_btc.loc[2893, "close"] = mid

    out = build_price_only_events({"BTCUSDT": bars_btc})
    assert {"open_ms", "end_ms", "model_available_ms", "symbol", "direction", "votes", "bucket", "two_plus", "event", "reason"}.issubset(out.columns)
    assert not out.iloc[:2880]["event"].any()

    assert out.loc[2890, "direction"] == "long"
    assert bool(out.loc[2890, "event"]) is True
    assert out.loc[2891, "direction"] == "long"
    assert bool(out.loc[2891, "event"]) is False  # repeat suppressed
    assert out.loc[2892, "direction"] == "neutral"
    assert bool(out.loc[2892, "event"]) is False
    assert out.loc[2893, "direction"] == "long"
    assert bool(out.loc[2893, "event"]) is True  # re-triggered after neutral

    # Causality: modifying bar 2894 must not alter anything <= 2893
    bars_mut = bars_btc.copy()
    bars_mut.loc[2894, "high"] *= 10.0
    out_mut = build_price_only_events({"BTCUSDT": bars_mut})
    pd.testing.assert_frame_equal(out.iloc[:2894], out_mut.iloc[:2894])


def test_build_leave_one_group_out_events_preserves_unavailable_and_recomputes() -> None:
    base = 1_650_000_000_000
    events = pd.DataFrame(
        [
            # Row 0: unavailable cross -> must remain unavailable when dropping flow_group
            {
                "open_ms": base,
                "end_ms": base + _STEP_MS,
                "model_available_ms": base + _STEP_MS + 300_000,
                "symbol": "BTCUSDT",
                "flow_group": "long",
                "positioning": "neutral",
                "cross": "unavailable",
            },
            # Row 1: flow_group + positioning long -> becomes single (positioning only) when dropping flow_group
            {
                "open_ms": base + _STEP_MS,
                "end_ms": base + 2 * _STEP_MS,
                "model_available_ms": base + 2 * _STEP_MS + 300_000,
                "symbol": "BTCUSDT",
                "flow_group": "long",
                "positioning": "long",
                "cross": "neutral",
            },
            # Row 2: flow_group only -> becomes neutral when dropping flow_group
            {
                "open_ms": base + 2 * _STEP_MS,
                "end_ms": base + 3 * _STEP_MS,
                "model_available_ms": base + 3 * _STEP_MS + 300_000,
                "symbol": "BTCUSDT",
                "flow_group": "long",
                "positioning": "neutral",
                "cross": "neutral",
            },
        ]
    )

    dropped = build_leave_one_group_out_events(events, "flow_group")
    assert dropped.loc[0, "flow_group"] == "neutral"
    assert dropped.loc[0, "cross"] == "unavailable"
    assert dropped.loc[0, "direction"] == "unavailable"
    assert bool(dropped.loc[0, "event"]) is False

    assert dropped.loc[1, "direction"] == "long"
    assert int(dropped.loc[1, "votes"]) == 1
    assert dropped.loc[1, "bucket"] == "single"
    assert bool(dropped.loc[1, "two_plus"]) is False
    assert bool(dropped.loc[1, "event"]) is True

    assert dropped.loc[2, "direction"] == "neutral"
    assert int(dropped.loc[2, "votes"]) == 0
    assert bool(dropped.loc[2, "event"]) is False


def test_sample_matched_random_events_stratified_causal_and_deterministic() -> None:
    bars_btc = _make_bars(21, 3200)
    bars_eth = _make_bars(22, 3200)
    bars_by_sym = {"BTCUSDT": bars_btc, "ETHUSDT": bars_eth}

    events_df = _neutral_events(bars_by_sym)

    # Plant 6 directional target events across both symbols well after warmup
    target_slots = [
        ("BTCUSDT", 2950, "long"),
        ("BTCUSDT", 3000, "long"),
        ("BTCUSDT", 3050, "short"),
        ("ETHUSDT", 2960, "short"),
        ("ETHUSDT", 3020, "long"),
        ("ETHUSDT", 3100, "short"),
    ]
    target_mask = pd.Series(False, index=events_df.index)
    for sym, slot_i, direction in target_slots:
        open_ms = int(bars_by_sym[sym].loc[slot_i, "open_ms"])
        idx = events_df.index[(events_df["symbol"] == sym) & (events_df["open_ms"] == open_ms)]
        events_df.loc[idx, "direction"] = direction
        events_df.loc[idx, "votes"] = 2
        events_df.loc[idx, "bucket"] = "pair"
        events_df.loc[idx, "two_plus"] = True
        events_df.loc[idx, "event"] = True
        events_df.loc[idx, "reason"] = "trigger"
        target_mask.loc[idx] = True

    s1 = sample_matched_random_events(events_df, target_mask, bars_by_sym, seed=42)
    s2 = sample_matched_random_events(events_df, target_mask, bars_by_sym, seed=42)
    pd.testing.assert_frame_equal(s1, s2)

    assert len(s1) == len(target_slots)
    assert s1["event"].all()
    assert (s1["reason"] == "matched_random").all()

    # None of the sampled open_ms may fall in the first 2,880 warmup bars
    for sym in ("BTCUSDT", "ETHUSDT"):
        warmup_end_open = int(bars_by_sym[sym].loc[2880, "open_ms"])
        sym_sampled = s1[s1["symbol"] == sym]
        assert (sym_sampled["open_ms"] >= warmup_end_open).all()

    # Verify matched counts by (symbol, direction)
    expected_counts = (
        events_df[target_mask].groupby(["symbol", "direction"]).size().to_dict()
    )
    sampled_counts = s1.groupby(["symbol", "direction"]).size().to_dict()
    assert sampled_counts == expected_counts

    # Verify exact (symbol, direction, ny_session_bucket, causal_vol_tercile) stratum counts match
    from ml_bot.d_stats import _causal_vol_tercile_frame, _ny_session_buckets

    target_df = events_df[target_mask].copy()
    target_df["ny_session_bucket"] = _ny_session_buckets(target_df["open_ms"])
    vol_all = pd.concat(
        [_causal_vol_tercile_frame(b).assign(symbol=sym) for sym, b in bars_by_sym.items()],
        ignore_index=True,
    )
    target_df = target_df.merge(vol_all, on=["symbol", "open_ms"], how="left")
    strat_cols = ["symbol", "direction", "ny_session_bucket", "causal_vol_tercile"]
    assert s1.groupby(strat_cols).size().to_dict() == target_df.groupby(strat_cols).size().to_dict()
    assert {"match_tier", "target_ny_session_bucket", "target_vol_tercile"}.issubset(s1.columns)
    assert s1.attrs["match_diagnostics"]["requested"] == len(target_slots)
    assert s1.attrs["match_diagnostics"]["sampled"] == len(s1)


def test_sample_matched_random_events_non_overlap_relaxation_and_no_replacement() -> None:
    # Build 2,950 bars (~70 post-warmup bars = 35 hours) for BTCUSDT
    bars_btc = _make_bars(55, 2950)
    bars_by_sym = {"BTCUSDT": bars_btc}
    # Runs without the optional group columns
    events_df = _neutral_events(bars_by_sym).drop(columns=["flow_group", "positioning", "cross"])

    # Plant 8 targets in post-warmup window (70 bars = 35h total, so with min_gap_ms=24h at most 2-3 non-overlapping fit!)
    target_slots = [2890, 2892, 2894, 2896, 2898, 2900, 2902, 2904]
    target_mask = pd.Series(False, index=events_df.index)
    for slot_i in target_slots:
        events_df.loc[slot_i, "direction"] = "long"
        events_df.loc[slot_i, "votes"] = 2
        events_df.loc[slot_i, "bucket"] = "pair"
        events_df.loc[slot_i, "two_plus"] = True
        events_df.loc[slot_i, "event"] = True
        events_df.loc[slot_i, "reason"] = "trigger"
        target_mask.loc[slot_i] = True

    min_gap = 24 * _HOUR_MS

    # allow_replacement=False: enforces min_gap_ms and stops cleanly without duplicating bars
    no_rep = sample_matched_random_events(
        events_df, target_mask, bars_by_sym, seed=42, min_gap_ms=min_gap, allow_replacement=False,
    )
    assert len(no_rep) < len(target_slots)
    assert no_rep["open_ms"].is_unique
    opens = np.sort(no_rep["open_ms"].to_numpy(dtype=np.int64))
    assert np.all(np.diff(opens) >= min_gap)
    diag = no_rep.attrs["match_diagnostics"]
    assert diag["requested"] == len(target_slots)
    assert diag["sampled"] == len(no_rep)
    assert diag["n_replaced"] == 0
    assert (no_rep["match_tier"] != "replaced").all()

    # Check relaxation tracking when stratum has fewer non-overlapping bars than needed
    assert sum(diag["tier_counts"].values()) == len(no_rep)

    # allow_replacement=True: fills remaining requested targets and labels them "replaced"
    with_rep = sample_matched_random_events(
        events_df, target_mask, bars_by_sym, seed=42, min_gap_ms=min_gap, allow_replacement=True,
    )
    assert len(with_rep) == len(target_slots)
    rep_diag = with_rep.attrs["match_diagnostics"]
    assert rep_diag["n_replaced"] == len(target_slots) - len(no_rep)
    assert rep_diag["tier_counts"]["replaced"] == rep_diag["n_replaced"]
    assert (with_rep["match_tier"] == "replaced").sum() == rep_diag["n_replaced"]

    # Force stratum exhaustion with min_gap_ms=6h on 4 clustered ny_regular targets so relaxation ("symbol_only") fires
    clustered_mask = pd.Series(False, index=events_df.index)
    for slot_i in (2910, 2911, 2912, 2913):
        events_df.loc[slot_i, "direction"] = "long"
        events_df.loc[slot_i, "event"] = True
        clustered_mask.loc[slot_i] = True
    relaxed_df = sample_matched_random_events(
        events_df, clustered_mask, bars_by_sym, seed=42, min_gap_ms=6 * _HOUR_MS, allow_replacement=False,
    )
    r_diag = relaxed_df.attrs["match_diagnostics"]
    assert r_diag["requested"] == 4
    assert r_diag["sampled"] == 4
    assert r_diag["n_relaxed"] > 0
    assert r_diag["tier_counts"]["symbol_only"] > 0
    assert relaxed_df["match_tier"].isin(["exact_non_target", "exact_any", "session_only", "symbol_only"]).all()
