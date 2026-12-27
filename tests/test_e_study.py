"""Fast offline synthetic unit tests for Candidate E study orchestrator."""
from __future__ import annotations

import copy
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_bot import d_archive, d_study, e_bars, e_overlays, e_study

EXPECTED_POLICY_NAMES: tuple[str, ...] = (
    # Block 1 · Overlay A (3)
    "e_ovA1_haircut__slps",
    "e_ovA2_gate__slps",
    "e_ovA1_haircut__long_spot",
    # Block 2 · Overlay B (4)
    "e_ovB1_lock_k20__slps",
    "e_ovB1_lock_k25__slps",
    "e_ovB2_staged_k20__slps",
    "e_ovB2_staged_k20__long_spot",
    # Block 3 · Overlay C (4)
    "e_ovC1_tighten_twoplus__slps",
    "e_ovC2_exit_twoplus__slps",
    "e_ovC3_exit_flowcross__slps",
    "e_ovC1_tighten_twoplus__long_spot",
    # Block 4 · Overlay D (5)
    "e_ovD1_tp20_nobe__slps",
    "e_ovD2_tp20_be__slps",
    "e_ovD3_tp15_nobe__slps",
    "e_ovD4_tp15_be__slps",
    "e_ovD5_runner30__slps",
    # Block 5 · Pre-Committed Orthogonal Combinations (2)
    "e_combo_AB__slps",
    "e_combo_ABC__slps",
    # Block 6 · Stress Tests on #18 (2)
    "e_combo_ABC__slps__friction_2x",
    "e_combo_ABC__slps__delay_1h",
)


def _utc_ms(d: date, hour: int = 0) -> int:
    return int(datetime(d.year, d.month, d.day, hour, 0, tzinfo=UTC).timestamp() * 1000)


def _build_synthetic_dataset(start: date, end: date, *, seed: int = 7):
    """Build a realistic ~150-day synthetic 5m perp/spot + OI + funding + SPY + events_v2 dataset."""
    rng = np.random.default_rng(seed)
    n_days = (end - start).days + 1
    start_ms = _utc_ms(start)
    n_5m = n_days * 288
    ts_5m = start_ms + np.arange(n_5m, dtype=np.int64) * e_bars.FIVE_MIN_MS

    bars_5m: dict[tuple[str, str], pd.DataFrame] = {}
    oi_by_sym: dict[str, pd.Series] = {}
    funding: dict[str, pd.DataFrame] = {}
    htf_raw: dict[str, pd.DataFrame] = {}

    for sym, base_px, phase in (("BTCUSDT", 30_000.0, 0.0), ("ETHUSDT", 2_000.0, 0.6)):
        t = np.linspace(0.0, 10.0 * math.pi, n_5m)
        trend = 0.25 * np.sin(t * 0.5 + phase) - 0.10 * np.cos(t * 0.9 + phase)
        noise = rng.normal(0.0, 0.0014, size=n_5m)
        close = base_px * np.exp(trend + np.cumsum(noise) * 0.25)
        open_px = np.concatenate(([base_px], close[:-1]))
        spread = np.abs(rng.normal(0.0012, 0.0005, size=n_5m))
        high = np.maximum(open_px, close) * (1.0 + spread)
        low = np.minimum(open_px, close) * (1.0 - spread)
        vol = rng.uniform(50.0, 200.0, size=n_5m)
        tbuy = vol * rng.uniform(0.35, 0.65, size=n_5m)

        perp_df = pd.DataFrame(
            {
                "end_ms": ts_5m + e_bars.FIVE_MIN_MS,
                "open": open_px,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol,
                "taker_buy": tbuy,
            },
            index=pd.Index(ts_5m, dtype="int64", name="event_ms"),
        )
        spot_df = perp_df.copy()
        bars_5m[(sym, "perp")] = perp_df
        bars_5m[(sym, "spot")] = spot_df

        oi_wave = 10_000.0 * (1.0 + 0.15 * np.sin(t * 1.2 + phase))
        oi_by_sym[sym] = pd.Series(oi_wave, index=pd.Index(ts_5m, dtype="int64", name="event_ms"), name="oi")

        n_8h = n_days * 3
        slots = start_ms + np.arange(n_8h, dtype=np.int64) * e_bars.EIGHT_HOURS_MS
        rates = 0.0002 * np.sin(np.linspace(0.0, 8.0 * math.pi, n_8h) + phase) + 0.00008
        funding[sym] = pd.DataFrame(
            {"event_ms": slots, "rate": rates},
            index=pd.Index(slots, dtype="int64", name="slot_ms"),
        )

        b12 = e_bars.aggregate_12h_bars(perp_df, start, end, oi_5m=oi_by_sym[sym])
        b1d = e_bars.aggregate_1d_bars(perp_df, start, end)
        htf_raw[sym] = e_bars.compute_base_features(b12, b1d)

    htf_frames = e_overlays.enrich_htf_frames(htf_raw, funding)

    spy_rows: list[dict] = []
    cur = start
    tr_idx = 100.0
    while cur <= end:
        if cur.weekday() < 5:
            tr_idx *= float(1.0 + rng.normal(0.0003, 0.008))
            spy_rows.append({
                "date": cur.isoformat(),
                "event_ms": _utc_ms(cur, hour=21),
                "tr_index": tr_idx,
            })
        cur += timedelta(days=1)

    ev_rows: list[dict] = []
    half_hour_ms = 1_800_000
    for sym in ("BTCUSDT", "ETHUSDT"):
        for d_off in range(65, n_days - 2, 3):
            open_ms = start_ms + d_off * e_bars.DAY_MS + 6 * 3_600_000
            end_ms = open_ms + half_hour_ms
            avail_ms = end_ms + e_bars.FIVE_MIN_MS
            direction = "short" if (d_off % 6 == 0) else "long"
            is_fc = (d_off % 9 == 0)
            ev_rows.append({
                "symbol": sym,
                "open_ms": open_ms,
                "end_ms": end_ms,
                "model_available_ms": avail_ms,
                "event": True,
                "direction": direction,
                "votes": 2,
                "two_plus": True,
                "flow_group": direction if is_fc else "neutral",
                "positioning": direction,
                "cross": direction if is_fc else "neutral",
            })
    events_v2_df = pd.DataFrame(ev_rows)
    ovc_triggers = e_overlays.extract_overlay_c_triggers(events_v2_df)

    return htf_frames, bars_5m, funding, spy_rows, events_v2_df, ovc_triggers


def _make_passing_study_fixture() -> dict:
    """Construct a complete study dict where all 9 gates pass for #18 (e_combo_ABC__slps)."""
    portfolios: dict[str, dict] = {
        "spy_buy_hold": {
            "terminal_equity": 109_000.0,
            "total_return": 0.09,
            "cagr": 0.045,
            "max_drawdown": -0.22,
            "sharpe_annualized": 0.40,
            "calmar": 0.20,
            "yearly_returns": {"2022": -0.136, "2023": 0.26},
            "yearly_max_drawdown": {"2022": -0.22, "2023": -0.10},
        },
        "passive_btc_eth": {
            "terminal_equity": 97_500.0,
            "total_return": -0.025,
            "cagr": -0.013,
            "max_drawdown": -0.674,
            "sharpe_annualized": 0.05,
            "calmar": -0.02,
            "yearly_returns": {"2022": -0.64, "2023": 1.20},
            "yearly_max_drawdown": {"2022": -0.674, "2023": -0.20},
        },
        "htf_trend_only__slps": {
            "terminal_equity": 120_000.0,
            "total_return": 0.20,
            "cagr": 0.10,
            "max_drawdown": -0.25,
            "sharpe_annualized": 0.90,
            "calmar": 0.40,
        },
        "htf_trend_only__long_spot": {
            "terminal_equity": 115_000.0,
            "total_return": 0.15,
            "cagr": 0.075,
            "max_drawdown": -0.25,
            "sharpe_annualized": 0.80,
            "calmar": 0.30,
        },
        "matched_random_htf__slps": {
            "terminal_equity": 102_000.0,
            "total_return": 0.02,
            "max_drawdown": -0.30,
            "sharpe_annualized": 0.15,
        },
        "matched_random_htf__long_spot": {
            "terminal_equity": 101_000.0,
            "total_return": 0.01,
            "max_drawdown": -0.29,
            "sharpe_annualized": 0.10,
        },
        "e_combo_ABC__slps__friction_2x": {
            "terminal_equity": 125_000.0,
            "total_return": 0.25,
            "max_drawdown": -0.18,
            "sharpe_annualized": 1.15,
        },
        "e_combo_ABC__slps__delay_1h": {
            "terminal_equity": 124_000.0,
            "total_return": 0.24,
            "max_drawdown": -0.19,
            "sharpe_annualized": 1.10,
        },
    }
    for pl_name in e_study.OVERLAY_C_PLACEBO_POLICIES:
        portfolios[pl_name] = {
            "terminal_equity": 118_000.0,
            "total_return": 0.18,
            "max_drawdown": -0.24,
            "sharpe_annualized": 0.85,
            "placebo_match_diagnostics": {
                "total_target": 10,
                "total_achieved": 10,
                "achieved_ratio": 1.0,
            },
        }

    vs_spy: dict[str, dict] = {}
    vs_base: dict[str, dict] = {}
    mult_spy_g: dict[str, dict] = {}
    mult_base_g: dict[str, dict] = {}
    dsr_20: dict[str, dict] = {}
    dsr_68: dict[str, dict] = {}
    per_pol_wf_sr: dict[str, float] = {}
    rand_pcts: dict[str, float] = {}

    for pname in e_study.E_NON_STRESS_POLICIES:
        # Make #18 strictly stronger than e_combo_AB__slps so #18 passes Gate 4 vs AB!
        is_abc = pname == "e_combo_ABC__slps"
        eq = 142_000.0 if is_abc else 135_000.0
        ret = 0.42 if is_abc else 0.35
        portfolios[pname] = {
            "n_base_campaigns": 35,
            "overlay_activations": 14,
            "terminal_equity": eq,
            "total_return": ret,
            "cagr": 0.19 if is_abc else 0.17,
            "max_drawdown": -0.16 if is_abc else -0.18,
            "sharpe_annualized": 1.50 if is_abc else 1.35,
            "calmar": 1.18 if is_abc else 0.94,
            "single_year_dominated": False,
            "yearly_returns": {"2022": 0.14 if is_abc else 0.12, "2023": 0.245 if is_abc else 0.205},
            "yearly_max_drawdown": {"2022": -0.16 if is_abc else -0.18, "2023": -0.11 if is_abc else -0.12},
            "total_missing_funding_slots": 0,
            "total_missing_funding_marks": 0,
            "n_spot_fallback_funding_marks": 0,
            "n_causal_violations": 0,
            "top5_campaign_share": 0.45,
            "gross_pnl_usd": 49_000.0 if is_abc else 42_000.0,
            "total_fees_usd": 3_500.0,
            "total_slippage_usd": 3_500.0,
            "fee_plus_slip_share_of_gross": 7_000.0 / (49_000.0 if is_abc else 42_000.0),
        }
        vs_spy[pname] = {
            "total_log_diff": 0.26 if is_abc else 0.21,
            "wealth_ratio_ci": [1.05, 1.55],
            "p_value_greater": 0.01,
        }
        vs_base[pname] = {
            "total_log_diff": 0.16 if is_abc else 0.11,
            "wealth_ratio_ci": [1.01, 1.30],
            "p_value_greater": 0.02,
        }
        mult_spy_g[pname] = {"holm": 0.05, "bh": 0.03}
        mult_base_g[pname] = {"holm": 0.08, "bh": 0.04}
        dsr_20[pname] = {"status": "ok", "dispersion_source": "measured", "dsr": 0.96, "dsr_100": 0.92}
        dsr_68[pname] = {"status": "ok", "dispersion_source": "measured", "dsr": 0.93, "dsr_100": 0.89}
        per_pol_wf_sr[pname] = 0.95 if is_abc else 0.75
        rand_pcts[pname] = 95.0

    return {
        "portfolios": portfolios,
        "random_null_distributions": {
            "spot_long_perp_short": {"n_seeds": 50, "median_total_return": 0.03, "p90_total_return": 0.12},
            "long_spot": {"n_seeds": 50, "median_total_return": 0.02, "p90_total_return": 0.10},
        },
        "policy_random_percentiles": rand_pcts,
        "comparisons": {
            "vs_spy": vs_spy,
            "vs_base_anchor": vs_base,
            "multiplicity": {
                "vs_spy_non_stress_greater": mult_spy_g,
                "vs_base_anchor_non_stress_greater": mult_base_g,
            },
        },
        "purged_walk_forward": {
            "status": "ok",
            "oos_sharpe": 0.85,
            "per_policy_f2_f4_oos_sharpe": per_pol_wf_sr,
        },
        "overfitting": {
            "within_e_20": {
                "cscv_pbo": {
                    "sharpe": {"status": "ok", "pbo": 0.12},
                    "log_growth": {"status": "ok", "pbo": 0.14},
                },
                "dsr": dsr_20,
            },
            "cross_program_68": {
                "status": "ok",
                "n_trials": 68,
                "dsr": dsr_68,
            },
        },
    }


def test_frozen_20_policy_grid_matches_registry():
    assert len(e_study.E_POLICY_CONFIGS) == 20
    assert e_study.E_TRIAL_POLICIES == EXPECTED_POLICY_NAMES
    assert e_study.E_NON_STRESS_POLICIES == EXPECTED_POLICY_NAMES[:18]
    assert len(e_study.OVERLAY_C_PLACEBO_MAP) == 5

    by_name = {c.name: c for c in e_study.E_POLICY_CONFIGS}
    assert by_name["e_ovA1_haircut__long_spot"].arm == "long_spot"
    assert by_name["e_ovB2_staged_k20__long_spot"].arm == "long_spot"
    assert by_name["e_ovC1_tighten_twoplus__long_spot"].arm == "long_spot"
    assert by_name["e_combo_AB__slps"].overlay_a == "haircut"
    assert by_name["e_combo_AB__slps"].overlay_b == "lock_k20"
    assert by_name["e_combo_ABC__slps"].overlay_c == "tighten_twoplus"
    assert by_name["e_combo_ABC__slps__friction_2x"].fee_bps == 10.0
    assert by_name["e_combo_ABC__slps__friction_2x"].slippage_bps == 10.0
    # L1: MODEL_DELAY_MS (300_000) + extra_delay_ms (3_300_000) == 3_600_000 (+60m from bar close)
    assert by_name["e_combo_ABC__slps__delay_1h"].extra_delay_ms == 3_300_000


def test_holdout_firewall_blocks_2024_plus():
    start = date(2023, 10, 1)
    end = date(2024, 1, 1)
    with pytest.raises(ValueError, match="allow_eval"):
        e_study.run_e_study({"BTCUSDT": pd.DataFrame()}, {}, {}, [], start=start, end=end, allow_eval=False)


def test_campaign_concentration_not_diluted_by_partials():
    # Campaign 1 earns $1000 split across 2 partial fills ($500 each).
    trades = pd.DataFrame([
        {"campaign_id": 1, "net_pnl": 500.0},
        {"campaign_id": 1, "net_pnl": 500.0},
        {"campaign_id": 2, "net_pnl": 25.0},
        {"campaign_id": 3, "net_pnl": 25.0},
        {"campaign_id": 4, "net_pnl": 25.0},
        {"campaign_id": 5, "net_pnl": 25.0},
        {"campaign_id": 6, "net_pnl": 100.0},
        {"campaign_id": 7, "net_pnl": 100.0},
        {"campaign_id": 8, "net_pnl": 100.0},
        {"campaign_id": 9, "net_pnl": 100.0},
        {"campaign_id": 10, "net_pnl": 100.0},
    ])
    conc = e_study._campaign_concentration(trades)
    assert conc["n_campaigns_closed"] == 10
    assert math.isclose(conc["top1_campaign_share"], 1000.0 / 1600.0, rel_tol=1e-9)
    assert math.isclose(conc["top5_campaign_share"], 1400.0 / 1600.0, rel_tol=1e-9)


def test_end_to_end_synthetic_pipeline_and_report():
    start = date(2022, 1, 1)
    end = date(2022, 5, 30)
    htf_frames, bars_5m, funding, spy_rows, _, ovc_triggers = _build_synthetic_dataset(start, end)

    # Returns start at the second SPY session after the 60-day warmup.
    first_eligible_ms = int(datetime(2022, 3, 2, tzinfo=UTC).timestamp()) * 1000
    spy_active, _ = d_study._normalize_spy_active(spy_rows, start, end, first_eligible_ms)
    ret_idx = pd.Index([int(r["event_ms"]) for r in spy_active[1:]], dtype="int64", name="timestamp_ms")
    rng = np.random.default_rng(123)
    prior_d_df = pd.DataFrame(
        rng.normal(-0.0005, 0.01, size=(len(ret_idx), 48)),
        index=ret_idx,
        columns=[f"d_{i}" for i in range(48)],
    )

    study = e_study.run_e_study(
        htf_frames,
        bars_5m,
        funding,
        spy_rows,
        overlay_c_triggers=ovc_triggers,
        start=start,
        end=end,
        prior_d_returns_df=prior_d_df,
        allow_eval=False,
        seed=42,
        n_boot=100,
        block_len=5,
        n_random_seeds=5,
    )

    frames = study.pop("_frames")
    serialized = json.dumps(study, allow_nan=False)
    assert isinstance(serialized, str) and len(serialized) > 1000

    # All 20 policies + both arm-matched random nulls + all 5 like-for-like Overlay C placebos
    for name in (*e_study.E_TRIAL_POLICIES, *e_study.CONTROL_POLICIES):
        assert name in study["portfolios"]
        assert name in study["quarterly_returns"]
        assert name in frames["returns_matrix_df"].columns
        assert name in frames["equity_curves_df"].columns

    assert not frames["equity_daily_utc_df"].empty
    assert "spot_long_perp_short" in study["random_null_distributions"]
    assert "long_spot" in study["random_null_distributions"]
    assert study["random_null_distributions"]["spot_long_perp_short"]["n_seeds"] == 5
    assert study["random_null_distributions"]["long_spot"]["n_seeds"] == 5
    assert "mean_drawn_ratio" in study["random_null_distributions"]["spot_long_perp_short"]
    assert "min_drawn_ratio" in study["random_null_distributions"]["spot_long_perp_short"]
    assert "mean_drawn_ratio" in study["random_null_distributions"]["long_spot"]
    assert "min_drawn_ratio" in study["random_null_distributions"]["long_spot"]
    assert set(e_study.E_TRIAL_POLICIES) == set(study["policy_random_percentiles"].keys())

    # Campaign concentration and spot-fallback funding marks present
    for name in e_study.E_TRIAL_POLICIES:
        p = study["portfolios"][name]
        assert "top5_campaign_share" in p
        assert "n_spot_fallback_funding_marks" in p
        assert "n_causal_violations" in p

    # Like-for-like Overlay C placebos mapped 1:1
    comps = study["comparisons"]
    assert set(e_study.OVERLAY_C_PLACEBO_MAP.keys()) == set(comps["vs_ovc_placebo"].keys())
    for pol, pl in e_study.OVERLAY_C_PLACEBO_MAP.items():
        assert comps["vs_ovc_placebo"][pol]["placebo_control"] == pl
        assert "placebo_match_diagnostics" in study["portfolios"][pl]

    # Arm-matched random comparisons
    assert comps["vs_matched_random"]["e_ovA1_haircut__long_spot"]["control"] == "matched_random_htf__long_spot"
    assert comps["vs_matched_random"]["e_ovA1_haircut__slps"]["control"] == "matched_random_htf__slps"

    assert comps["multiplicity"]["family_size"] == 18
    assert set(comps["overlay_d_be_ablation"].keys()) == {"tp20_be_vs_nobe", "tp15_be_vs_nobe"}

    # Purged walk-forward + per-policy F2-F4 OOS Sharpe
    wf = study["purged_walk_forward"]
    assert wf["purge_embargo_days"] == 7
    assert wf["status"] == "ok"
    assert set(e_study.E_NON_STRESS_POLICIES) == set(wf["per_policy_f2_f4_oos_sharpe"].keys())
    for f in wf["folds"]:
        if f["status"] == "ok":
            assert f["purge_gap_days"] >= 7.0
            assert f["oos_start_ms"] - f["train_end_ms"] >= e_study.PURGE_EMBARGO_MS

    # Overfitting gates: non-degenerate dispersion count + cross-program 68
    ovf = study["overfitting"]
    assert ovf["within_e_20"]["n_trials"] == 20
    assert "n_non_degenerate_dispersion_cols" in ovf["within_e_20"]
    assert ovf["non_stress_18"]["n_trials"] == 18
    assert ovf["cross_program_68"]["status"] == "ok"
    assert ovf["cross_program_68"]["n_trials"] == 68
    assert "n_non_degenerate_dispersion_cols" in ovf["cross_program_68"]

    # Report renders all new sections cleanly
    report_md = e_study.render_dev_report(study, study_dir=Path("/tmp/fake_study_dir"))
    assert "# Candidate E Development Study Report (v1)" in report_md
    assert "Multi-Seed Arm-Matched Random Null Distributions" in report_md
    assert "Mean Drawn | Min Drawn" in report_md
    assert "Ablation Deltas & Paired Bootstrap Transparency" in report_md
    assert "F2–F4 SR" in report_md
    assert "e_combo_ABC__slps" in report_md


def test_purged_walk_forward_enforces_7_day_gap_canonical():
    b_dates = pd.bdate_range("2022-02-01", "2023-12-29", tz="UTC")
    ts_ms = np.array([int(d.timestamp() * 1000) for d in b_dates], dtype=np.int64)
    rng = np.random.default_rng(99)
    data = {p: rng.normal(0.0004, 0.01, size=len(ts_ms)) for p in e_study.E_NON_STRESS_POLICIES}
    data["htf_trend_only__slps"] = rng.normal(0.0002, 0.01, size=len(ts_ms))
    data["spy_buy_hold"] = rng.normal(0.0001, 0.01, size=len(ts_ms))
    ret_df = pd.DataFrame(data, index=pd.Index(ts_ms, dtype="int64", name="timestamp_ms"))

    wf = e_study._run_purged_walk_forward(ret_df, e_study.E_NON_STRESS_POLICIES)
    assert wf["fold_mode"] == "canonical_2022_2023"
    assert wf["status"] == "ok"
    assert [f["fold"] for f in wf["folds"]] == ["F2", "F3", "F4"]
    assert set(e_study.E_NON_STRESS_POLICIES) == set(wf["per_policy_f2_f4_oos_sharpe"].keys())
    for f in wf["folds"]:
        assert f["status"] == "ok"
        assert f["oos_start_ms"] - f["train_end_ms"] >= 7 * 86_400_000
        assert f["purge_gap_days"] >= 7.0
        assert f["train_end_date"] < f["oos_start_date"]


def test_evaluate_promotion_gates_positive_and_fail_closed():
    base = _make_passing_study_fixture()
    res_ok = e_study.evaluate_promotion_gates(base)
    # H1: ONLY #18 passes Gate 8 & overall; #1-#17 fail Gate 8 closed with no_stress_evidence!
    assert res_ok["verdict"] == "PROMOTE_TO_PROPOSAL"
    assert res_ok["passing_policies"] == ["e_combo_ABC__slps"]
    assert res_ok["n_passing"] == 1
    assert len(res_ok["policies_passing_gates_1_7_9_needing_dedicated_stress"]) == 17
    for p in e_study.E_NON_STRESS_POLICIES[:17]:
        rec = res_ok["per_policy"][p]
        assert not rec["gates"]["gate_8_stress_survival"]
        assert rec["gate_reasons"]["gate_8_stress_survival"] == "no_stress_evidence"

    # Bootstrap transparency present in Gate 2 & Gate 4
    abc = res_ok["per_policy"]["e_combo_ABC__slps"]
    assert abc["gate_2_vs_spy_boot"]["statistically_significant_holm_10"] is True
    assert abc["gate_4_vs_base_boot"]["statistically_significant_holm_10"] is True

    # Gate 1: sample floor
    s1 = copy.deepcopy(base)
    s1["portfolios"]["e_combo_ABC__slps"]["n_base_campaigns"] = 24
    assert not e_study.evaluate_promotion_gates(s1)["per_policy"]["e_combo_ABC__slps"]["gates"]["gate_1_min_sample"]

    # Gate 3: fails multi-seed median random null even when beating single seed
    s3 = copy.deepcopy(base)
    s3["random_null_distributions"]["spot_long_perp_short"]["median_total_return"] = 0.50
    assert not e_study.evaluate_promotion_gates(s3)["per_policy"]["e_combo_ABC__slps"]["gates"]["gate_3_vs_passive_and_random"]

    # Gate 4: Overlay C placebo achieved_ratio < 0.90 fails closed
    s4r = copy.deepcopy(base)
    s4r["portfolios"]["overlay_c_placebo_ABC__slps"]["placebo_match_diagnostics"]["achieved_ratio"] = 0.85
    assert not e_study.evaluate_promotion_gates(s4r)["per_policy"]["e_combo_ABC__slps"]["gates"]["gate_4_overlay_value"]

    # Gate 4: #18 must beat e_combo_AB__slps incrementally
    s4ab = copy.deepcopy(base)
    s4ab["portfolios"]["e_combo_AB__slps"]["terminal_equity"] = 145_000.0
    s4ab["portfolios"]["e_combo_AB__slps"]["total_return"] = 0.45
    s4ab["portfolios"]["e_combo_AB__slps"]["sharpe_annualized"] = 1.60
    s4ab["portfolios"]["e_combo_AB__slps"]["calmar"] = 1.30
    assert not e_study.evaluate_promotion_gates(s4ab)["per_policy"]["e_combo_ABC__slps"]["gates"]["gate_4_overlay_value"]

    # Gate 5: CSCV PBO >= 25%
    s5 = copy.deepcopy(base)
    s5["overfitting"]["within_e_20"]["cscv_pbo"]["log_growth"]["pbo"] = 0.25
    assert e_study.evaluate_promotion_gates(s5)["verdict"] == "REJECT_IN_DEVELOPMENT"

    # Gate 6 (M2): fails closed when cross_program_68 is missing
    s6_miss = copy.deepcopy(base)
    s6_miss["overfitting"]["cross_program_68"] = {"status": "not_provided"}
    r6_miss = e_study.evaluate_promotion_gates(s6_miss)
    assert r6_miss["verdict"] == "REJECT_IN_DEVELOPMENT"
    assert r6_miss["per_policy"]["e_combo_ABC__slps"]["gate_reasons"]["gate_6_dsr_100"] == "missing_cross_program_68_prior_d_returns"

    # Gate 6 (M2): fails closed when dispersion_source != "measured"
    s6_src = copy.deepcopy(base)
    s6_src["overfitting"]["cross_program_68"]["dsr"]["e_combo_ABC__slps"]["dispersion_source"] = "null_fallback"
    r6_src = e_study.evaluate_promotion_gates(s6_src)
    assert r6_src["verdict"] == "REJECT_IN_DEVELOPMENT"
    assert r6_src["per_policy"]["e_combo_ABC__slps"]["gate_reasons"]["gate_6_dsr_100"] == "dispersion_source_not_measured"

    # Gate 7 (M1): global WF OOS Sharpe > 0 but policy's own F2-F4 OOS Sharpe <= 0
    s7_pol = copy.deepcopy(base)
    s7_pol["purged_walk_forward"]["per_policy_f2_f4_oos_sharpe"]["e_combo_ABC__slps"] = -0.05
    r7_pol = e_study.evaluate_promotion_gates(s7_pol)
    assert r7_pol["verdict"] == "REJECT_IN_DEVELOPMENT"
    assert not r7_pol["per_policy"]["e_combo_ABC__slps"]["gates"]["gate_7_regime_stability"]

    # Gate 8: stress #19 fails benchmark Sharpe
    s8 = copy.deepcopy(base)
    s8["portfolios"]["e_combo_ABC__slps__friction_2x"]["sharpe_annualized"] = 0.30
    assert e_study.evaluate_promotion_gates(s8)["verdict"] == "REJECT_IN_DEVELOPMENT"

    # Gate 9 (M4): fails closed when top5_campaign_share is None, > 0.65, or causal violation > 0
    s9_none = copy.deepcopy(base)
    s9_none["portfolios"]["e_combo_ABC__slps"]["top5_campaign_share"] = None
    assert not e_study.evaluate_promotion_gates(s9_none)["per_policy"]["e_combo_ABC__slps"]["gates"]["gate_9_data_and_accounting"]

    s9_hi = copy.deepcopy(base)
    s9_hi["portfolios"]["e_combo_ABC__slps"]["top5_campaign_share"] = 0.66
    assert not e_study.evaluate_promotion_gates(s9_hi)["per_policy"]["e_combo_ABC__slps"]["gates"]["gate_9_data_and_accounting"]

    s9_cv = copy.deepcopy(base)
    s9_cv["portfolios"]["e_combo_ABC__slps"]["n_causal_violations"] = 1
    assert not e_study.evaluate_promotion_gates(s9_cv)["per_policy"]["e_combo_ABC__slps"]["gates"]["gate_9_data_and_accounting"]

    s9_fund = copy.deepcopy(base)
    s9_fund["portfolios"]["e_combo_ABC__slps"]["total_missing_funding_slots"] = 1
    assert not e_study.evaluate_promotion_gates(s9_fund)["per_policy"]["e_combo_ABC__slps"]["gates"]["gate_9_data_and_accounting"]


def test_run_e_and_save_atomic_and_manifest_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    start = date(2022, 1, 1)
    end = date(2022, 5, 30)
    htf_frames, bars_5m, funding, spy_rows, events_v2_df, _ = _build_synthetic_dataset(start, end)

    ev_dir = tmp_path / "events_v2_run"
    ev_dir.mkdir(parents=True)
    ev_path = ev_dir / "events.parquet"
    events_v2_df.to_parquet(ev_path, index=False)
    ev_hash = d_archive.digest(ev_path.read_bytes())
    (ev_dir / "manifest.json").write_text(json.dumps({
        "start": start.isoformat(),
        "end": end.isoformat(),
        "archive_cutoff_ms": e_bars.ARCHIVE_CUTOFF_MS,
        "output_hash": ev_hash,
    }))

    monkeypatch.setattr(
        e_bars,
        "build_htf_frames",
        lambda root, s, e, cutoff, allow_eval=False: (htf_frames, bars_5m, funding, {"diagnostics": {}, "sources": {}}),
    )
    monkeypatch.setattr(
        e_study.d_spy,
        "load_spy",
        lambda root, s, e, cutoff, allow_eval=False: (spy_rows, {"source": "synthetic"}),
    )

    out_dir = tmp_path / "candidate_e_out"
    saved = e_study.run_e_and_save(
        tmp_path,
        ev_dir,
        out_dir=out_dir,
        spy_cutoff_ms=e_bars.ARCHIVE_CUTOFF_MS,
        n_boot=50,
        block_len=5,
        n_random_seeds=5,
        seed=42,
    )
    assert saved == out_dir

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["track"] == "candidate_e"
    assert manifest["input_hashes"]["events_v2_parquet"] == ev_hash
    # L10: all 16 files hashed
    expected_hashed_files = {
        "e_bars.py", "e_overlays.py", "e_sim.py", "e_study.py",
        "d_sim.py", "d_stats.py", "d_spy.py", "d_archive.py",
        "d_study.py", "d_v2_study.py", "d_events.py", "d_funding.py",
        "d_bars.py", "d_coverage.py", "d_votes.py",
        "candidate_e_htf_overlay_registry.md",
    }
    assert expected_hashed_files.issubset(manifest["files"].keys())
    for out_name in ("study_results.json", "returns_matrix.csv", "equity_curves.csv", "equity_daily_utc.csv"):
        fp = out_dir / out_name
        assert fp.is_file()
        assert manifest["outputs"][out_name] == d_archive.digest(fp.read_bytes())

    ev_path.write_bytes(ev_path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checksum mismatch"):
        e_study.run_e_and_save(tmp_path, ev_dir, out_dir=tmp_path / "bad_out", n_boot=10, n_random_seeds=2)
