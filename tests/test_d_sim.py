"""Offline synthetic tests for Candidate D's causal 5m simulator (d_sim.py)."""
from __future__ import annotations

import io
import zipfile
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from ml_bot.d_archive import SYMBOLS, commit
from ml_bot.d_funding import parse_funding
from ml_bot.d_sim import (
    EIGHT_HOURS_MS,
    HALF_HOUR_MS,
    STEP_MS,
    SimConfig,
    _latest_completed_close,
    evaluate_delayed_confirmation,
    evaluate_events,
    evaluate_symmetric_barrier,
    funding_cashflows,
    load_market_data,
    simulate_passive_btc_eth,
    simulate_portfolio,
)
from ml_bot.d_spy import nyse_close_ms

BASE_MS = int(datetime(2023, 6, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)


def _make_bars(
    start_ms: int,
    n_bars: int,
    prices: list[float] | np.ndarray,
    *,
    spread_pct: float = 0.001,
    missing_indices: set[int] | None = None,
) -> pd.DataFrame:
    """Create synthetic 5-minute OHLCV DataFrame indexed by event_ms."""
    missing = missing_indices or set()
    rows = []
    for i in range(n_bars):
        if i in missing:
            continue
        p = float(prices[i])
        p_next = float(prices[min(i + 1, len(prices) - 1)])
        ts = start_ms + i * STEP_MS
        hi = max(p, p_next) * (1.0 + spread_pct)
        lo = min(p, p_next) * (1.0 - spread_pct)
        rows.append({
            "event_ms": ts,
            "end_ms": ts + STEP_MS,
            "open": p,
            "high": hi,
            "low": lo,
            "close": p_next,
            "volume": 100.0,
            "taker_buy": 50.0,
        })
    df = pd.DataFrame(rows).set_index("event_ms")
    df.index = df.index.astype("int64")
    df.index.name = "event_ms"
    return df


def _make_market(n_bars: int, btc: list[float] | np.ndarray, eth: list[float] | np.ndarray) -> dict:
    return {
        (sym, market): _make_bars(BASE_MS, n_bars, prices)
        for sym, prices in (("BTCUSDT", btc), ("ETHUSDT", eth))
        for market in ("spot", "perp")
    }


def _make_funding(
    start_ms: int,
    end_ms: int,
    rate_fn=None,
    *,
    jitter_ms: int = 0,
) -> pd.DataFrame:
    """Create synthetic 8h funding DataFrame indexed by slot_ms."""
    first_slot = ((start_ms + EIGHT_HOURS_MS - 1) // EIGHT_HOURS_MS) * EIGHT_HOURS_MS
    rows = []
    slot = first_slot
    while slot <= end_ms:
        rate = float(rate_fn(slot)) if rate_fn else 0.0001
        rows.append({"slot_ms": slot, "event_ms": slot + jitter_ms, "rate": rate})
        slot += EIGHT_HOURS_MS
    df = pd.DataFrame(rows).set_index("slot_ms")
    df.index = df.index.astype("int64")
    df.index.name = "slot_ms"
    return df


def _make_event_row(
    open_ms: int,
    symbol: str = "BTCUSDT",
    direction: str = "long",
    *,
    event: bool = True,
    votes: int = 2,
    bucket: str | None = None,
) -> dict:
    end_ms = open_ms + HALF_HOUR_MS
    avail_ms = end_ms + STEP_MS
    if bucket is None:
        bucket = {1: "single", 2: "pair", 3: "triple"}.get(votes, "neutral")
    return {
        "open_ms": open_ms,
        "end_ms": end_ms,
        "model_available_ms": avail_ms,
        "symbol": symbol,
        "direction": direction,
        "votes": votes,
        "bucket": bucket,
        "two_plus": votes >= 2,
        "event": event,
        "flow": direction if votes >= 1 else "neutral",
        "absorption": "neutral",
        "buildup": "neutral",
        "release": direction if votes >= 2 else "neutral",
        "sequence": "neutral",
        "cross": direction if votes >= 3 else "neutral",
        "flow_group": direction if votes >= 1 else "neutral",
        "positioning": direction if votes >= 2 else "neutral",
    }


def test_sim_config_validation():
    cfg = SimConfig()
    assert cfg.arm == "spot_long_perp_short"

    bad_kwargs = [
        {"initial_capital": 0.0},
        {"initial_capital": -100.0},
        {"initial_capital": float("nan")},
        {"arm": "invalid_arm"},
        {"hold_ms": 0},
        {"hold_ms": 100_000},
        {"hold_ms": True},
        {"extra_delay_ms": -300_000},
        {"extra_delay_ms": 150_000},
        {"fee_bps": -1.0},
        {"slippage_bps": -0.1},
        {"spot_fee_bps": -1.0},
        {"perp_fee_bps": float("inf")},
        {"per_asset_cap": 0.0},
        {"per_asset_cap": 1.2},
        {"max_gross_leverage": 0.0},
        {"max_gross_leverage": 1.1},
        {"cash_yield_annual": -0.01},
        {"charge_terminal_liquidation": 1},
    ]
    for kw in bad_kwargs:
        with pytest.raises(ValueError):
            SimConfig(**kw)


def test_future_perturbation_leaves_past_bit_identical():
    n_bars = 600
    t_cutoff = BASE_MS + 100 * STEP_MS  # 100 bars in
    prices_btc = np.linspace(20_000.0, 22_000.0, n_bars + 1)
    prices_eth = np.linspace(1_500.0, 1_650.0, n_bars + 1)

    bars_orig = _make_market(n_bars, prices_btc, prices_eth)
    bars_pert = {k: v.copy() for k, v in bars_orig.items()}
    # Perturb every bar strictly after t_cutoff with wild spikes
    for k, df in bars_pert.items():
        future_mask = df.index > t_cutoff
        df.loc[future_mask, ["open", "high", "low", "close"]] *= 3.5

    funding = {
        "BTCUSDT": _make_funding(BASE_MS, BASE_MS + n_bars * STEP_MS, lambda s: 0.0002),
        "ETHUSDT": _make_funding(BASE_MS, BASE_MS + n_bars * STEP_MS, lambda s: -0.0001),
    }
    events_df = pd.DataFrame([
        _make_event_row(BASE_MS + 12 * STEP_MS, "BTCUSDT", "long", votes=2),
        _make_event_row(BASE_MS + 48 * STEP_MS, "ETHUSDT", "short", votes=2),
        _make_event_row(BASE_MS + 120 * STEP_MS, "BTCUSDT", "long", votes=2),
    ])

    cfg = SimConfig(hold_ms=12 * STEP_MS)
    marks = [BASE_MS + i * STEP_MS for i in range(0, 200, 6)]
    win_start = BASE_MS
    win_end = BASE_MS + 250 * STEP_MS

    res_orig = simulate_portfolio(
        events_df, bars_orig, funding, cfg,
        mark_timestamps_ms=marks, window_start_ms=win_start, window_end_ms=win_end,
    )
    res_pert = simulate_portfolio(
        events_df, bars_pert, funding, cfg,
        mark_timestamps_ms=marks, window_start_ms=win_start, window_end_ms=win_end,
    )

    eq_orig = res_orig["equity_marked"].loc[res_orig["equity_marked"].index <= t_cutoff]
    eq_pert = res_pert["equity_marked"].loc[res_pert["equity_marked"].index <= t_cutoff]
    pd.testing.assert_frame_equal(eq_orig, eq_pert)

    tr_orig = res_orig["trades"][res_orig["trades"]["exit_ms"] <= t_cutoff]
    tr_pert = res_pert["trades"][res_pert["trades"]["exit_ms"] <= t_cutoff]
    pd.testing.assert_frame_equal(tr_orig, tr_pert)

    # Also test passive BTC/ETH bit-identity <= t_cutoff
    pass_orig = simulate_passive_btc_eth(bars_orig, 100_000.0, marks, win_start, win_end)
    pass_pert = simulate_passive_btc_eth(bars_pert, 100_000.0, marks, win_start, win_end)
    pd.testing.assert_frame_equal(
        pass_orig["equity_marked"].loc[pass_orig["equity_marked"].index <= t_cutoff],
        pass_pert["equity_marked"].loc[pass_pert["equity_marked"].index <= t_cutoff],
    )


def test_funding_sign_convention_jitter_and_fallback():
    # Create 8h window: BASE_MS is 00:00 UTC. Slots at 00:00, 08:00, 16:00.
    n_bars = 250  # > 20h
    prices = [100.0] * (n_bars + 1)
    # Remove bar at 08:00 - 300s (slot 08:00 = BASE_MS + 96*STEP_MS; prev bar = idx 95)
    # to test fallback to open of slot 08:00, and remove BOTH prev & at-bar for 16:00 (idx 191, 192)
    # to test latest completed bar fallback within 10m max_mark_age_ms (idx 190 end_ms is 5m old).
    bars_perp = _make_bars(BASE_MS, n_bars, prices, missing_indices={95, 191, 192})
    funding_df = _make_funding(
        BASE_MS,
        BASE_MS + n_bars * STEP_MS,
        rate_fn=lambda s: 0.001 if s == BASE_MS + EIGHT_HOURS_MS else -0.002,
        jitter_ms=17_500,
    )

    # Entry AT 00:00 (BASE_MS) -> 00:00 slot excluded (entry_ms < slot_ms),
    # Exit AT 16:00 (BASE_MS + 2*EIGHT_HOURS_MS) -> 16:00 slot included (slot_ms <= exit_ms).
    entry_ms = BASE_MS
    exit_ms = BASE_MS + 2 * EIGHT_HOURS_MS
    qty = 10.0  # notional = 10 * 100 = $1,000

    # Long: pays +0.001 at 08:00 (-$1.00) and receives -0.002 at 16:00 (+$2.00) => +$1.00
    f_long, n_long, miss_marks_long, miss_slots_long = funding_cashflows(
        "BTCUSDT", +1, qty, entry_ms, exit_ms, bars_perp, funding_df,
    )
    assert n_long == 2
    assert miss_marks_long == 0
    assert miss_slots_long == 0
    assert f_long == pytest.approx(1.0)

    # Short: exact opposite (-$1.00)
    f_short, n_short, miss_marks_short, miss_slots_short = funding_cashflows(
        "BTCUSDT", -1, qty, entry_ms, exit_ms, bars_perp, funding_df,
    )
    assert n_short == 2
    assert miss_marks_short == 0
    assert miss_slots_short == 0
    assert f_short == pytest.approx(-1.0)

    # Entry AT 08:00, exit AT 08:00 + 5m -> 08:00 NOT settled (strictly entry_ms < slot_ms)
    f_zero, n_zero, mm_zero, ms_zero = funding_cashflows(
        "BTCUSDT", +1, qty, BASE_MS + EIGHT_HOURS_MS, BASE_MS + EIGHT_HOURS_MS + STEP_MS, bars_perp, funding_df
    )
    assert (f_zero, n_zero, mm_zero, ms_zero) == (0.0, 0, 0, 0)


def test_simultaneous_btc_eth_equal_and_prorata_cap():
    n_bars = 100
    bars_5m = _make_market(n_bars, [20_000.0] * (n_bars + 1), [2_000.0] * (n_bars + 1))
    funding = {"BTCUSDT": pd.DataFrame(), "ETHUSDT": pd.DataFrame()}
    open_ms = BASE_MS
    events_df = pd.DataFrame([
        _make_event_row(open_ms, "BTCUSDT", "long", votes=2),
        _make_event_row(open_ms, "ETHUSDT", "long", votes=2),
    ])

    # Case A: per_asset_cap=0.5, max_gross_leverage=1.0, zero fees => exact 50k / 50k
    cfg_a = SimConfig(initial_capital=100_000.0, hold_ms=12 * STEP_MS, fee_bps=0.0, slippage_bps=0.0,
                      per_asset_cap=0.5, max_gross_leverage=1.0)
    res_a = simulate_portfolio(events_df, bars_5m, funding, cfg_a)
    assert len(res_a["trades"]) == 2
    assert res_a["trades"]["notional"].tolist() == pytest.approx([50_000.0, 50_000.0])

    # Case B: per_asset_cap=0.8 (total requested 160k) > max_gross_leverage=1.0 => pro-rata scaled to 50k each (minus fees so cash >= 0)
    cfg_b = SimConfig(initial_capital=100_000.0, hold_ms=12 * STEP_MS, fee_bps=5.0, slippage_bps=5.0,
                      per_asset_cap=0.8, max_gross_leverage=1.0)
    res_b = simulate_portfolio(events_df, bars_5m, funding, cfg_b)
    assert len(res_b["trades"]) == 2
    n0, n1 = res_b["trades"]["notional"].tolist()
    assert n0 == pytest.approx(n1)
    assert n0 + n1 < 100_000.0
    assert (res_b["equity_marked"]["cash"] >= -1e-9).all()


def test_no_pyramiding_blocked_already_open():
    n_bars = 120
    bars_5m = _make_market(n_bars, [100.0] * (n_bars + 1), [100.0] * (n_bars + 1))
    funding = {"BTCUSDT": pd.DataFrame(), "ETHUSDT": pd.DataFrame()}
    # Trigger 1 at slot 0 (enters at 35m, exits at 35m + 6h = 6h35m)
    # Trigger 2 at slot 2 (enters at 1h35m -> blocked!)
    # Trigger 3 at slot 14 (7h -> enters at 7h35m -> allowed!)
    events_df = pd.DataFrame([
        _make_event_row(BASE_MS, "BTCUSDT", "long", votes=2),
        _make_event_row(BASE_MS + 2 * HALF_HOUR_MS, "BTCUSDT", "long", votes=2),
        _make_event_row(BASE_MS + 14 * HALF_HOUR_MS, "BTCUSDT", "long", votes=2),
    ])
    cfg = SimConfig(hold_ms=6 * 3_600_000, fee_bps=0.0, slippage_bps=0.0)
    res = simulate_portfolio(events_df, bars_5m, funding, cfg)
    assert len(res["trades"]) == 2
    assert len(res["skipped"]) == 1
    assert res["skipped"].iloc[0]["reason"] == "blocked_already_open"


def test_missing_entry_and_missing_exit_handling():
    n_bars = 120
    # Event 1 enters at idx 7 (35m): delete idx 7 -> missed_missing_entry
    # Event 2 enters at idx 13 (65m): 1h horizon exits at idx 25 -> delete idx 25 -> delayed at idx 26;
    #                                  48h horizon has no bars within 24h -> unclosed_missing_exit
    bars_5m = _make_market(n_bars, [100.0] * (n_bars + 1), [100.0] * (n_bars + 1))
    bars_5m["BTCUSDT", "spot"] = _make_bars(BASE_MS, n_bars, [100.0 + i for i in range(n_bars + 1)], missing_indices={7, 25})
    funding = {"BTCUSDT": pd.DataFrame(), "ETHUSDT": pd.DataFrame()}
    events_df = pd.DataFrame([
        _make_event_row(BASE_MS, "BTCUSDT", "long", votes=2),
        _make_event_row(BASE_MS + HALF_HOUR_MS, "BTCUSDT", "long", votes=2),
    ])
    cfg = SimConfig(hold_ms=3_600_000, fee_bps=0.0, slippage_bps=0.0)
    study = evaluate_events(
        events_df, bars_5m, funding, cfg,
        horizons_ms=(3_600_000, 48 * 3_600_000),
    )
    assert len(study) == 4
    ev1 = study[study["open_ms"] == BASE_MS]
    assert (ev1["status"] == "missed_missing_entry").all()
    assert ev1["net_ret"].isna().all()

    ev2 = study[study["open_ms"] == BASE_MS + HALF_HOUR_MS].sort_values("horizon_ms")
    assert ev2.iloc[0]["status"] == "delayed_exit_missing_data"
    assert ev2.iloc[0]["exit_ms"] == BASE_MS + 26 * STEP_MS
    assert np.isfinite(ev2.iloc[0]["net_ret"])
    assert ev2.iloc[1]["status"] == "unclosed_missing_exit"
    assert np.isnan(ev2.iloc[1]["net_ret"])


def test_doubled_friction_strictly_lowers_net_pnl():
    n_bars = 120
    prices = np.linspace(100.0, 112.0, n_bars + 1)
    bars_5m = _make_market(n_bars, prices, prices * 0.5)
    funding = {"BTCUSDT": pd.DataFrame(), "ETHUSDT": pd.DataFrame()}
    events_df = pd.DataFrame([
        _make_event_row(BASE_MS, "BTCUSDT", "long", votes=2),
        _make_event_row(BASE_MS, "ETHUSDT", "short", votes=2),
    ])

    cfg_1x = SimConfig(hold_ms=12 * STEP_MS, fee_bps=5.0, slippage_bps=5.0)
    cfg_2x = SimConfig(hold_ms=12 * STEP_MS, fee_bps=10.0, slippage_bps=10.0)

    ev_1x = evaluate_events(events_df, bars_5m, funding, cfg_1x, horizons_ms=(12 * STEP_MS,))
    ev_2x = evaluate_events(events_df, bars_5m, funding, cfg_2x, horizons_ms=(12 * STEP_MS,))
    assert (ev_2x["net_ret"] < ev_1x["net_ret"]).all()

    pf_1x = simulate_portfolio(events_df, bars_5m, funding, cfg_1x)
    pf_2x = simulate_portfolio(events_df, bars_5m, funding, cfg_2x)
    assert pf_2x["summary"]["terminal_equity"] < pf_1x["summary"]["terminal_equity"]
    assert (pf_2x["trades"]["net_pnl"] < pf_1x["trades"]["net_pnl"]).all()


def test_delayed_confirmation_confirmed_vs_unconfirmed():
    n_bars = 200
    prices = [100.0 + 0.5 * i for i in range(n_bars + 1)]
    bars_5m = {
        ("BTCUSDT", "spot"): _make_bars(BASE_MS, n_bars, prices),
        ("BTCUSDT", "perp"): _make_bars(BASE_MS, n_bars, prices),
    }
    funding = {"BTCUSDT": pd.DataFrame()}
    # Single 1 at t=0, confirmed by two_plus event=True at t=2*30m (wait_bars=2)
    # Single 2 at t=10*30m, NOT confirmed within 4 bars (late confirmation at +5 bars)
    # Single 3 at t=20*30m, followed by votes=2 with event=False (must NOT confirm!)
    events_df = pd.DataFrame([
        _make_event_row(BASE_MS, "BTCUSDT", "long", event=True, votes=1, bucket="single"),
        _make_event_row(BASE_MS + HALF_HOUR_MS, "BTCUSDT", "neutral", event=False, votes=0),
        _make_event_row(BASE_MS + 2 * HALF_HOUR_MS, "BTCUSDT", "long", event=True, votes=2, bucket="pair"),
        _make_event_row(BASE_MS + 10 * HALF_HOUR_MS, "BTCUSDT", "long", event=True, votes=1, bucket="single"),
        _make_event_row(BASE_MS + 11 * HALF_HOUR_MS, "BTCUSDT", "neutral", event=False, votes=0),
        # Confirmation arrives too late (at +5 bars > max_wait_bars=4)
        _make_event_row(BASE_MS + 15 * HALF_HOUR_MS, "BTCUSDT", "long", event=True, votes=2, bucket="pair"),
        _make_event_row(BASE_MS + 20 * HALF_HOUR_MS, "BTCUSDT", "long", event=True, votes=1, bucket="single"),
        _make_event_row(BASE_MS + 21 * HALF_HOUR_MS, "BTCUSDT", "long", event=False, votes=2, bucket="pair"),
    ])

    cfg = SimConfig(hold_ms=6 * STEP_MS, fee_bps=0.0, slippage_bps=0.0)
    dc = evaluate_delayed_confirmation(events_df, bars_5m, funding, cfg, max_wait_bars=4)
    assert len(dc) == 3

    c1 = dc.iloc[0]
    assert bool(c1["confirmed"]) is True
    assert c1["wait_bars"] == 2
    assert c1["wait_status"] == "ok"
    assert np.isfinite(c1["wait_net_ret"]) and c1["wait_net_ret"] > 0.0
    assert c1["wait_policy_net_ret"] == pytest.approx(c1["wait_net_ret"])
    assert c1["wait_conditional_net_ret"] == pytest.approx(c1["wait_net_ret"])
    assert c1["diff_cond_wait_minus_imm"] == pytest.approx(c1["diff_policy_wait_minus_imm"])

    for idx in (1, 2):
        cu = dc.iloc[idx]
        assert bool(cu["confirmed"]) is False
        assert pd.isna(cu["wait_bars"])
        assert cu["wait_status"] == "unconfirmed"
        assert cu["wait_net_ret"] == 0.0
        assert cu["wait_policy_net_ret"] == 0.0
        assert pd.isna(cu["wait_conditional_net_ret"])
        assert pd.isna(cu["diff_cond_wait_minus_imm"])
        assert np.isfinite(cu["diff_policy_wait_minus_imm"])


def test_symmetric_barrier_outcomes():
    n_bars = 50
    entry_idx = 7  # BASE_MS + HALF_HOUR_MS + STEP_MS = 35m

    def make_flat_bars(override_bar: dict[int, tuple[float, float, float, float]]) -> pd.DataFrame:
        df = _make_bars(BASE_MS, n_bars, [100.0] * (n_bars + 1), spread_pct=0.0)
        for idx, (o, h, l, c) in override_bar.items():
            ts = BASE_MS + idx * STEP_MS
            df.loc[ts, ["open", "high", "low", "close"]] = [o, h, l, c]
        return df

    # Barrier = 2% (TP=102, SL=98 for long)
    bars_target = make_flat_bars({entry_idx + 2: (100.0, 102.5, 99.5, 102.0)})
    bars_stop = make_flat_bars({entry_idx + 2: (100.0, 100.5, 97.5, 98.0)})
    bars_ambig = make_flat_bars({entry_idx + 2: (100.0, 103.0, 97.0, 100.0)})
    bars_timeout = make_flat_bars({entry_idx + 6: (101.0, 101.0, 101.0, 101.0)})  # timeout bar open at +6*5m

    events_df = pd.DataFrame([_make_event_row(BASE_MS, "BTCUSDT", "long", votes=2)])
    funding = {"BTCUSDT": pd.DataFrame()}
    cfg = SimConfig(hold_ms=6 * STEP_MS, fee_bps=0.0, slippage_bps=0.0)

    for b_df, expected_outcome, expected_ret in [
        (bars_target, "target", 0.02),
        (bars_stop, "stop", -0.02),
        (bars_ambig, "ambiguous", -0.02),  # adverse resolution at SL
        (bars_timeout, "timeout", 0.01),
    ]:
        out = evaluate_symmetric_barrier(
            events_df, {("BTCUSDT", "spot"): b_df}, funding, cfg,
            barrier_pct=0.02, max_hold_ms=6 * STEP_MS,
        )
        assert len(out) == 1
        assert out.iloc[0]["outcome"] == expected_outcome
        assert out.iloc[0]["net_ret"] == pytest.approx(expected_ret)


def test_terminal_liquidation_and_strict_causal_marking():
    # Entry at 35m (idx 7). hold_ms = 24h (so position still open at window_end_ms = 60m = idx 12).
    # Bar idx 11 covers [55m, 60m) -> end_ms = 60m <= window_end_ms (close = 120.0).
    # Bar idx 12 covers [60m, 65m) -> end_ms = 65m > window_end_ms (poison price = 999.0!).
    n_bars = 20
    prices = [100.0] * (n_bars + 1)
    prices[11] = 110.0
    prices[12] = 120.0  # bar 11 close = 120.0, bar 12 open = 120.0; poison bar 12 close = 999.0
    bars_spot = _make_bars(BASE_MS, n_bars, prices, spread_pct=0.0)
    bars_spot.loc[BASE_MS + 12 * STEP_MS, ["open", "high", "low", "close"]] = [999.0, 999.0, 999.0, 999.0]

    bars_5m = {("BTCUSDT", "spot"): bars_spot, ("ETHUSDT", "spot"): bars_spot}
    funding = {"BTCUSDT": pd.DataFrame(), "ETHUSDT": pd.DataFrame()}
    events_df = pd.DataFrame([_make_event_row(BASE_MS, "BTCUSDT", "long", votes=2)])

    win_end = BASE_MS + 12 * STEP_MS
    marks = [BASE_MS + 10 * STEP_MS, BASE_MS + 11 * STEP_MS, win_end]

    cfg_liq = SimConfig(hold_ms=24 * 3_600_000, fee_bps=5.0, slippage_bps=5.0, charge_terminal_liquidation=True)
    res_liq = simulate_portfolio(
        events_df, bars_5m, funding, cfg_liq,
        mark_timestamps_ms=marks, window_start_ms=BASE_MS, window_end_ms=win_end,
    )
    assert len(res_liq["trades"]) == 1
    tr = res_liq["trades"].iloc[0]
    assert tr["status"] == "terminal_liquidation"
    assert tr["exit_open"] == pytest.approx(120.0)  # Used bar 11 close, NOT poison bar 12!
    assert tr["fee_usd"] > 0 and tr["slippage_usd"] > 0
    assert res_liq["summary"]["total_fees_usd"] == pytest.approx(tr["fee_usd"])
    assert res_liq["summary"]["total_slippage_usd"] == pytest.approx(tr["slippage_usd"])
    assert res_liq["summary"]["terminal_equity"] == pytest.approx(cfg_liq.initial_capital + tr["net_pnl"])

    # Also verify mark at win_end reflects terminal liquidation (not poison 999)
    assert res_liq["equity_marked"].loc[win_end, "equity"] == pytest.approx(res_liq["summary"]["terminal_equity"])
    assert res_liq["equity_marked"].loc[win_end, "n_positions"] == 0

    # With charge_terminal_liquidation=False: stays open without exit costs
    cfg_noliq = SimConfig(hold_ms=24 * 3_600_000, fee_bps=5.0, slippage_bps=5.0, charge_terminal_liquidation=False)
    res_noliq = simulate_portfolio(
        events_df, bars_5m, funding, cfg_noliq,
        mark_timestamps_ms=marks, window_start_ms=BASE_MS, window_end_ms=win_end,
    )
    assert len(res_noliq["trades"]) == 0
    assert res_noliq["summary"]["n_open_at_end"] == 1
    assert res_noliq["summary"]["terminal_equity"] > res_liq["summary"]["terminal_equity"]


def test_mirrored_direction_symmetry_zero_funding():
    n_bars = 40
    funding_zero = {"BTCUSDT": _make_funding(BASE_MS, BASE_MS + n_bars * STEP_MS, lambda s: 0.0)}

    ev_long = pd.DataFrame([_make_event_row(BASE_MS, "BTCUSDT", "long", votes=2)])
    ev_short = pd.DataFrame([_make_event_row(BASE_MS, "BTCUSDT", "short", votes=2)])

    cfg_zero = SimConfig(arm="perp_both", hold_ms=12 * STEP_MS, fee_bps=0.0, slippage_bps=0.0)
    p_single_up = [100.0] * 7 + [100.0] * 12 + [110.0] * 22
    p_single_dn = [100.0] * 7 + [100.0] * 12 + [90.0] * 22
    b_up = {("BTCUSDT", "perp"): _make_bars(BASE_MS, n_bars, p_single_up, spread_pct=0.0)}
    b_dn = {("BTCUSDT", "perp"): _make_bars(BASE_MS, n_bars, p_single_dn, spread_pct=0.0)}

    res_l = simulate_portfolio(ev_long, b_up, funding_zero, cfg_zero)
    res_s = simulate_portfolio(ev_short, b_dn, funding_zero, cfg_zero)
    assert res_l["trades"].iloc[0]["net_pnl"] == pytest.approx(res_s["trades"].iloc[0]["net_pnl"], rel=1e-12)
    assert res_l["summary"]["terminal_equity"] == pytest.approx(res_s["summary"]["terminal_equity"], rel=1e-12)

    ev_study_l = evaluate_events(ev_long, b_up, funding_zero, cfg_zero, horizons_ms=(12 * STEP_MS,))
    ev_study_s = evaluate_events(ev_short, b_dn, funding_zero, cfg_zero, horizons_ms=(12 * STEP_MS,))
    assert ev_study_l.iloc[0]["net_ret"] == pytest.approx(ev_study_s.iloc[0]["net_ret"], rel=1e-12)


def _write_day_snapshot(root, symbol: str, kind: str, day: date, receipt_ms: int, *, corrupt_ref: bool = False):
    day_start = int(datetime.combine(day, datetime.min.time(), UTC).timestamp()) * 1000
    folder = root / "binance" / symbol / kind / str(day)
    rows = [
        {
            "event_ms": day_start + i * STEP_MS,
            "end_ms": day_start + (i + 1) * STEP_MS,
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 10.0,
            "taker_buy": 5.0,
        }
        for i in range(288)
    ]
    commit(folder, f"{symbol}-{kind}-{day}".encode(), rows, receipt_ms, symbol=symbol, venue="binance")

    lines = []
    for h in range(48):
        ts = day_start + h * HALF_HOUR_MS
        vol = 61.0 if (corrupt_ref and h == 0) else 60.0
        lines.append(f"{ts},100.0,101.0,99.0,100.0,{vol},0,0,0,30.0,0,0")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr("ref.csv", "\n".join(lines) + "\n")
    commit(folder / "reference", stream.getvalue(), [rows[0]], receipt_ms)


def _write_funding_snapshot(root, symbol: str, month: str, receipt_ms: int, *, rate: float = 0.0001):
    year, month_num = map(int, month.split("-"))
    start = datetime(year, month_num, 1, tzinfo=UTC)
    end = datetime(year + (month_num // 12), (month_num % 12) + 1, 1, tzinfo=UTC)
    cur = start
    lines = ["calc_time,funding_interval_hours,last_funding_rate"]
    while cur < end:
        for h in (0, 8, 16):
            slot = int((cur + timedelta(hours=h)).timestamp() * 1000)
            lines.append(f"{slot + 123},8,{rate}")  # 123ms jitter
        cur += timedelta(days=1)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr("f.csv", "\n".join(lines) + "\n")
    raw = stream.getvalue()
    parsed = parse_funding(raw, month)
    folder = root / "binance" / symbol / "funding" / month
    commit(folder, raw, parsed, receipt_ms, symbol=symbol, venue="binance")


def test_load_market_data_guardrail_and_archive(tmp_path):
    # Development-only guardrail rejects >= 2024-01-01 unless allow_eval=True
    with pytest.raises(ValueError, match="development dates through 2023"):
        load_market_data(tmp_path, date(2023, 12, 31), date(2024, 1, 1), 1_700_000_000_000)

    # Cutoff validation rejects bool and future timestamps
    with pytest.raises(ValueError, match="cutoff_ms"):
        load_market_data(tmp_path, date(2023, 6, 1), date(2023, 6, 1), True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cutoff_ms"):
        load_market_data(tmp_path, date(2023, 6, 1), date(2023, 6, 1), 9_999_999_999_999)

    day1 = date(2023, 6, 1)
    day2 = date(2023, 6, 2)
    receipt = int(datetime(2023, 6, 3, tzinfo=UTC).timestamp() * 1000)

    for sym in SYMBOLS:
        for kind in ("spot", "perp"):
            _write_day_snapshot(tmp_path, sym, kind, day1, receipt, corrupt_ref=(sym == "ETHUSDT" and kind == "perp"))
            _write_day_snapshot(tmp_path, sym, kind, day2, receipt)
        _write_funding_snapshot(tmp_path, sym, "2023-06", receipt, rate=0.0002)

    bars_5m, funding, info = load_market_data(tmp_path, day1, day2, receipt)

    # BTC spot & perp have 2 * 288 = 576 5m bars; ETH perp day1 was excluded (288 bars only, zero imputation!)
    assert len(bars_5m[("BTCUSDT", "spot")]) == 576
    assert len(bars_5m[("BTCUSDT", "perp")]) == 576
    assert len(bars_5m[("ETHUSDT", "spot")]) == 576
    assert len(bars_5m[("ETHUSDT", "perp")]) == 288
    assert "ETHUSDT/perp/2023-06-01" in info["diagnostics"]

    # Funding indexed by slot_ms (int64 sorted unique) while preserving jittered event_ms
    btc_f = funding["BTCUSDT"]
    assert btc_f.index.name == "slot_ms"
    assert btc_f.index.is_monotonic_increasing and btc_f.index.is_unique
    assert (btc_f["event_ms"] - btc_f.index == 123).all()
    assert len(btc_f) == 90  # 30 days * 3 slots in June

    # allow_eval=True permits >= 2024-01-01 without raising
    bars_eval, _, _ = load_market_data(tmp_path, date(2024, 1, 1), date(2024, 1, 1), receipt, allow_eval=True)
    assert bars_eval[("BTCUSDT", "spot")].empty


def test_arm_routing_funding_accounting_and_delayed_exit_blocking():
    n_bars = 250
    prices = [100.0] * (n_bars + 1)
    # Remove bar at idx 19 (95m = 35m + 1h) so delayed exit happens at idx 20 (100m);
    # trigger at idx 10 (open_ms=50m -> entry_ms=85m) must be blocked_already_open while waiting!
    bars_spot = _make_bars(BASE_MS, n_bars, prices, spread_pct=0.0, missing_indices={19})
    bars_perp = _make_bars(BASE_MS, n_bars, prices, spread_pct=0.0)
    bars_5m = {
        ("BTCUSDT", "spot"): bars_spot,
        ("BTCUSDT", "perp"): bars_perp,
        ("ETHUSDT", "spot"): bars_perp,
        ("ETHUSDT", "perp"): bars_perp,
    }
    funding = {
        "BTCUSDT": _make_funding(BASE_MS, BASE_MS + n_bars * STEP_MS, lambda s: 0.001),
        "ETHUSDT": _make_funding(BASE_MS, BASE_MS + n_bars * STEP_MS, lambda s: 0.001),
    }
    events_df = pd.DataFrame([
        _make_event_row(BASE_MS, "BTCUSDT", "long", votes=2),
        _make_event_row(BASE_MS + 5 * STEP_MS, "BTCUSDT", "long", votes=2),  # avail at 85m, while exit delayed to 100m
        _make_event_row(BASE_MS, "ETHUSDT", "short", votes=2),
    ])

    # long_spot: skips ETH short, BTC long blocked at 85m while exit delayed from 95m to 100m
    cfg_spot = SimConfig(arm="long_spot", hold_ms=12 * STEP_MS, fee_bps=5.0, slippage_bps=5.0)
    res_spot = simulate_portfolio(events_df, bars_5m, funding, cfg_spot)
    assert len(res_spot["trades"]) == 1
    assert res_spot["trades"].iloc[0]["status"] == "delayed_exit_missing_data"
    assert res_spot["trades"].iloc[0]["exit_ms"] == BASE_MS + 20 * STEP_MS
    assert set(res_spot["skipped"]["reason"]) == {"skipped_arm", "blocked_already_open"}
    assert res_spot["summary"]["total_funding_usd"] == 0.0

    # spot_long_perp_short with 16h hold crosses 08:00 UTC slot -> ETH short receives +0.001 funding
    cfg_slps = SimConfig(arm="spot_long_perp_short", hold_ms=16 * 3_600_000, fee_bps=5.0, slippage_bps=5.0)
    res_slps = simulate_portfolio(
        events_df[events_df["open_ms"] == BASE_MS], bars_5m, funding, cfg_slps,
        mark_timestamps_ms=[BASE_MS + 4 * 3_600_000, BASE_MS + 10 * 3_600_000, BASE_MS + 24 * 3_600_000],
    )
    eth_tr = res_slps["trades"][res_slps["trades"]["symbol"] == "ETHUSDT"].iloc[0]
    btc_tr = res_slps["trades"][res_slps["trades"]["symbol"] == "BTCUSDT"].iloc[0]
    assert btc_tr["market"] == "spot" and btc_tr["funding_usd"] == 0.0
    assert eth_tr["market"] == "perp" and eth_tr["funding_usd"] > 0.0
    assert res_slps["summary"]["total_funding_usd"] == pytest.approx(eth_tr["funding_usd"])
    assert res_slps["summary"]["terminal_equity"] == pytest.approx(
        cfg_slps.initial_capital + res_slps["trades"]["net_pnl"].sum()
    )
    # Mark at 04:00 UTC has 0 funding; mark at 10:00 UTC has 08:00 UTC (half of 08:00 + 16:00); mark at 24:00 UTC has full funding
    assert res_slps["equity_marked"].iloc[0]["cum_funding"] == 0.0
    assert res_slps["equity_marked"].iloc[1]["cum_funding"] == pytest.approx(0.5 * eth_tr["funding_usd"])
    assert res_slps["equity_marked"].iloc[2]["cum_funding"] == pytest.approx(eth_tr["funding_usd"])


def test_passive_btc_eth_accounting_and_marks():
    n_bars = 100
    btc_prices = np.linspace(20_000.0, 22_000.0, n_bars + 1)
    eth_prices = np.linspace(1_000.0, 1_100.0, n_bars + 1)
    bars_5m = {
        ("BTCUSDT", "spot"): _make_bars(BASE_MS, n_bars, btc_prices, spread_pct=0.0),
        ("ETHUSDT", "spot"): _make_bars(BASE_MS, n_bars, eth_prices, spread_pct=0.0),
    }
    win_start = BASE_MS
    win_end = BASE_MS + 50 * STEP_MS
    marks = [BASE_MS, BASE_MS + 25 * STEP_MS, win_end]
    res = simulate_passive_btc_eth(bars_5m, 100_000.0, marks, win_start, win_end, fee_bps=5.0, slippage_bps=5.0)
    assert list(res["equity_marked"].index) == marks
    assert res["summary"]["n_trades"] == 2
    assert res["summary"]["terminal_equity"] == pytest.approx(100_000.0 + res["trades"]["net_pnl"].sum())
    assert res["equity_marked"].loc[win_end, "n_positions"] == 0
    assert res["equity_marked"].loc[win_end, "equity"] == pytest.approx(res["summary"]["terminal_equity"])


def test_missing_funding_and_non_finite_rate_never_silent_zero():
    n_bars = 250  # covers > 20h (08:00 and 16:00 slots)
    bars_perp = _make_bars(BASE_MS, n_bars, [100.0] * (n_bars + 1), spread_pct=0.0)
    bars_5m = {("BTCUSDT", "perp"): bars_perp}

    # Case 1: Empty funding DataFrame across 08:00 & 16:00 slots -> missing_funding_slots == 2
    empty_funding = {"BTCUSDT": pd.DataFrame()}
    f_usd, n_settle, miss_marks, miss_slots = funding_cashflows(
        "BTCUSDT", -1, 10.0, BASE_MS, BASE_MS + 2 * EIGHT_HOURS_MS, bars_perp, empty_funding["BTCUSDT"],
    )
    assert f_usd == 0.0
    assert n_settle == 0
    assert miss_marks == 0
    assert miss_slots == 2

    # Case 2: Non-finite rate at 08:00, missing row at 16:00 -> both counted as missing_funding_slots
    partial_funding_df = pd.DataFrame(
        [{"slot_ms": BASE_MS + EIGHT_HOURS_MS, "event_ms": BASE_MS + EIGHT_HOURS_MS, "rate": float("nan")}],
    ).set_index("slot_ms")
    partial_funding_df.index = partial_funding_df.index.astype("int64")
    f2, n2, mm2, ms2 = funding_cashflows(
        "BTCUSDT", +1, 10.0, BASE_MS, BASE_MS + 2 * EIGHT_HOURS_MS, bars_perp, partial_funding_df,
    )
    assert (f2, n2, mm2, ms2) == (0.0, 0, 0, 2)

    # Case 3: evaluate_events, evaluate_symmetric_barrier, simulate_portfolio on perp with missing funding
    events_df = pd.DataFrame([_make_event_row(BASE_MS, "BTCUSDT", "short", votes=2)])
    cfg = SimConfig(arm="spot_long_perp_short", hold_ms=16 * 3_600_000, fee_bps=0.0, slippage_bps=0.0)

    ev = evaluate_events(events_df, bars_5m, empty_funding, cfg, horizons_ms=(16 * 3_600_000,))
    assert len(ev) == 1
    assert ev.iloc[0]["status"] == "missing_funding"
    assert ev.iloc[0]["missing_funding_slots"] == 2
    assert pd.isna(ev.iloc[0]["funding_ret"])
    assert pd.isna(ev.iloc[0]["net_ret"])

    bar = evaluate_symmetric_barrier(
        events_df, bars_5m, empty_funding, cfg, barrier_pct=0.5, max_hold_ms=16 * 3_600_000,
    )
    assert len(bar) == 1
    assert bar.iloc[0]["outcome"] == "missing_funding"
    assert bar.iloc[0]["missing_funding_slots"] == 2
    assert pd.isna(bar.iloc[0]["net_ret"])

    pf = simulate_portfolio(events_df, bars_5m, empty_funding, cfg)
    assert pf["summary"]["total_missing_funding_slots"] == 2
    assert pf["summary"]["total_missing_funding_marks"] == 0
    tr = pf["trades"].iloc[0]
    assert tr["missing_funding_slots"] == 2
    assert tr["missing_funding_marks"] == 0
    assert bool(tr["has_missing_funding"]) is True


def test_stale_funding_mark_over_10min():
    n_bars = 250
    # At 16:00 (idx 192), remove idx 189, 190, 191, 192 -> latest completed bar is idx 188 (end_ms = 16:00 - 15m)
    # Age = 900_000 ms > 600_000 ms -> missing_marks == 1
    bars_perp = _make_bars(BASE_MS, n_bars, [100.0] * (n_bars + 1), spread_pct=0.0, missing_indices={189, 190, 191, 192})
    funding_df = _make_funding(BASE_MS, BASE_MS + n_bars * STEP_MS, lambda s: 0.001)
    bars_5m = {("BTCUSDT", "perp"): bars_perp}
    funding = {"BTCUSDT": funding_df}

    f_usd, n_settle, miss_marks, miss_slots = funding_cashflows(
        "BTCUSDT", -1, 10.0, BASE_MS, BASE_MS + 2 * EIGHT_HOURS_MS, bars_perp, funding_df,
    )
    assert n_settle == 1  # only 08:00 settled; 16:00 rejected as stale
    assert miss_marks == 1
    assert miss_slots == 0
    assert f_usd == pytest.approx(1.0)

    events_df = pd.DataFrame([_make_event_row(BASE_MS, "BTCUSDT", "short", votes=2)])
    cfg = SimConfig(arm="perp_both", hold_ms=16 * 3_600_000, fee_bps=0.0, slippage_bps=0.0)
    ev = evaluate_events(events_df, bars_5m, funding, cfg, horizons_ms=(16 * 3_600_000,))
    assert ev.iloc[0]["status"] == "stale_funding_mark"
    assert ev.iloc[0]["missing_marks"] == 1
    assert pd.isna(ev.iloc[0]["funding_ret"])
    assert pd.isna(ev.iloc[0]["net_ret"])

    pf = simulate_portfolio(events_df, bars_5m, funding, cfg)
    assert pf["summary"]["total_missing_funding_marks"] == 1
    assert bool(pf["trades"].iloc[0]["has_missing_funding"]) is True


def test_stale_equity_mark_over_1h_gap():
    n_bars = 120  # 10 hours
    # Entry at 35m (idx 7). Remove bars 24..48 (2h00m to 4h05m) so at 4h00m (idx 48),
    # latest completed bar is idx 23 (end_ms = 2h00m), age = 2h = 7_200_000 > 3_600_000!
    missing = set(range(24, 49))
    bars_spot = _make_bars(BASE_MS, n_bars, [100.0] * (n_bars + 1), spread_pct=0.0, missing_indices=missing)
    bars_5m = {("BTCUSDT", "spot"): bars_spot, ("ETHUSDT", "spot"): bars_spot}
    funding = {"BTCUSDT": pd.DataFrame(), "ETHUSDT": pd.DataFrame()}
    events_df = pd.DataFrame([_make_event_row(BASE_MS, "BTCUSDT", "long", votes=2)])

    mark_fresh = BASE_MS + 10 * STEP_MS  # 50m (bar 9 end_ms = 50m -> age 0)
    mark_stale = BASE_MS + 48 * STEP_MS  # 4h00m (latest completed bar 23 end_ms = 2h00m -> age 2h)
    mark_flat = BASE_MS + 100 * STEP_MS  # after exit -> flat (age 0, stale False)
    marks = [mark_fresh, mark_stale, mark_flat]

    cfg = SimConfig(arm="long_spot", hold_ms=6 * 3_600_000, fee_bps=0.0, slippage_bps=0.0)
    pf = simulate_portfolio(
        events_df, bars_5m, funding, cfg,
        mark_timestamps_ms=marks, window_start_ms=BASE_MS, window_end_ms=mark_flat,
    )
    eq = pf["equity_marked"]
    assert bool(eq.loc[mark_fresh, "stale_mark"]) is False
    assert eq.loc[mark_fresh, "max_mark_age_ms"] == 0
    assert bool(eq.loc[mark_stale, "stale_mark"]) is True
    assert eq.loc[mark_stale, "max_mark_age_ms"] == 7_200_000
    assert bool(eq.loc[mark_flat, "stale_mark"]) is False
    assert eq.loc[mark_flat, "max_mark_age_ms"] == 0
    assert pf["summary"]["stale_mark_count"] == 1
    assert pf["summary"]["max_mark_age_ms"] == 7_200_000

    # Same gap check on passive BTC/ETH benchmark
    pass_res = simulate_passive_btc_eth(
        bars_5m, 100_000.0, [BASE_MS + 2 * STEP_MS, mark_stale], BASE_MS, mark_flat,
    )
    assert bool(pass_res["equity_marked"].loc[BASE_MS + 2 * STEP_MS, "stale_mark"]) is False
    assert bool(pass_res["equity_marked"].loc[mark_stale, "stale_mark"]) is True
    assert pass_res["summary"]["stale_mark_count"] == 1
    assert pass_res["summary"]["max_mark_age_ms"] == 7_200_000


def test_perp_short_bankruptcy_guard():
    n_bars = 60
    # Entry at idx 7 (35m) at 100.0. At idx 15 (75m) price jumps to 250.0 (short loses 150% > 100% collateral!).
    prices = [100.0] * 15 + [250.0] * (n_bars + 1 - 15)
    bars_perp = _make_bars(BASE_MS, n_bars, prices, spread_pct=0.0)
    bars_5m = {("BTCUSDT", "perp"): bars_perp}
    funding = {"BTCUSDT": _make_funding(BASE_MS, BASE_MS + n_bars * STEP_MS, lambda s: 0.0)}

    # Event 1 at t=0 (enters 35m), Event 2 at t=10*30m (5h -> after bankruptcy!)
    events_df = pd.DataFrame([
        _make_event_row(BASE_MS, "BTCUSDT", "short", votes=2),
        _make_event_row(BASE_MS + 10 * HALF_HOUR_MS, "BTCUSDT", "short", votes=2),
    ])
    cfg = SimConfig(
        arm="perp_both", hold_ms=12 * 3_600_000, fee_bps=0.0, slippage_bps=0.0,
        per_asset_cap=1.0, max_gross_leverage=1.0,
    )
    marks = [BASE_MS + 10 * STEP_MS, BASE_MS + 20 * STEP_MS, BASE_MS + 40 * STEP_MS]
    pf = simulate_portfolio(
        events_df, bars_5m, funding, cfg,
        mark_timestamps_ms=marks, window_start_ms=BASE_MS, window_end_ms=BASE_MS + 45 * STEP_MS,
    )
    assert pf["summary"]["bankrupt"] is True
    assert pf["summary"]["terminal_equity"] == 0.0
    assert pf["summary"]["n_open_at_end"] == 0
    assert len(pf["trades"]) == 1
    assert pf["trades"].iloc[0]["status"] == "bankrupt_liquidation"
    assert (pf["equity_marked"].loc[BASE_MS + 20 * STEP_MS:, "equity"] == 0.0).all()
    assert (pf["skipped"]["reason"] == "blocked_bankrupt").all()


def test_barrier_gap_through_stop_and_missing_bar_gaps():
    n_bars = 50
    entry_idx = 7
    events_long = pd.DataFrame([_make_event_row(BASE_MS, "BTCUSDT", "long", votes=2)])
    events_short = pd.DataFrame([_make_event_row(BASE_MS, "BTCUSDT", "short", votes=2)])
    funding = {"BTCUSDT": pd.DataFrame()}

    # Long: entry_open=100, SL=98, bar idx 11 gaps down open=94 (high=95, low=93).
    # Remove bars 9 and 10 to test missing_bar_gaps == 2.
    b_long = _make_bars(BASE_MS, n_bars, [100.0] * (n_bars + 1), spread_pct=0.0, missing_indices={9, 10})
    b_long.loc[BASE_MS + 11 * STEP_MS, ["open", "high", "low", "close"]] = [94.0, 95.0, 93.0, 94.0]
    cfg_long = SimConfig(arm="long_spot", hold_ms=10 * STEP_MS, fee_bps=5.0, slippage_bps=10.0)
    out_long = evaluate_symmetric_barrier(
        events_long, {("BTCUSDT", "spot"): b_long}, funding, cfg_long,
        barrier_pct=0.02, max_hold_ms=10 * STEP_MS,
    )
    row_l = out_long.iloc[0]
    assert row_l["outcome"] == "stop"
    assert row_l["exit_price"] == pytest.approx(94.0)  # gap-through min(94, 98) = 94
    assert row_l["missing_bar_gaps"] == 2
    assert row_l["gross_ret"] == pytest.approx(-0.06)
    assert row_l["net_ret"] < -0.06  # slippage & fee applied on top

    # Short: entry_open=100, SL=102, bar idx 9 gaps up open=106 (high=107, low=105)
    b_short = _make_bars(BASE_MS, n_bars, [100.0] * (n_bars + 1), spread_pct=0.0)
    b_short.loc[BASE_MS + 9 * STEP_MS, ["open", "high", "low", "close"]] = [106.0, 107.0, 105.0, 106.0]
    cfg_short = SimConfig(arm="perp_both", hold_ms=6 * STEP_MS, fee_bps=5.0, slippage_bps=10.0)
    out_short = evaluate_symmetric_barrier(
        events_short, {("BTCUSDT", "perp"): b_short}, {"BTCUSDT": _make_funding(BASE_MS, BASE_MS + n_bars * STEP_MS)},
        cfg_short, barrier_pct=0.02, max_hold_ms=6 * STEP_MS,
    )
    row_s = out_short.iloc[0]
    assert row_s["outcome"] == "stop"
    assert row_s["exit_price"] == pytest.approx(106.0)  # gap-through max(106, 102) = 106
    assert row_s["missing_bar_gaps"] == 0
    assert row_s["gross_ret"] == pytest.approx(-0.06)
    assert row_s["net_ret"] < -0.06

    # Ambiguous long bar that also gaps through SL (open=95 < 98, high=105 >= 102) -> adverse fill at 95.0
    b_amb = _make_bars(BASE_MS, n_bars, [100.0] * (n_bars + 1), spread_pct=0.0)
    b_amb.loc[BASE_MS + (entry_idx + 1) * STEP_MS, ["open", "high", "low", "close"]] = [95.0, 105.0, 94.0, 100.0]
    out_amb = evaluate_symmetric_barrier(
        events_long, {("BTCUSDT", "spot"): b_amb}, funding,
        SimConfig(arm="long_spot", hold_ms=6 * STEP_MS, fee_bps=0.0, slippage_bps=0.0),
        barrier_pct=0.02, max_hold_ms=6 * STEP_MS,
    )
    assert out_amb.iloc[0]["outcome"] == "ambiguous"
    assert out_amb.iloc[0]["exit_price"] == pytest.approx(95.0)


def test_signal_mask_misaligned_index_raises():
    n_bars = 40
    bars_5m = {("BTCUSDT", "spot"): _make_bars(BASE_MS, n_bars, [100.0] * (n_bars + 1))}
    funding = {"BTCUSDT": pd.DataFrame()}
    events_df = pd.DataFrame([_make_event_row(BASE_MS, "BTCUSDT", "long", votes=2)])
    bad_mask = pd.Series([True], index=[99])
    with pytest.raises(ValueError, match="signal_mask index must match events_df index"):
        simulate_portfolio(events_df, bars_5m, funding, SimConfig(), signal_mask=bad_mask)


def test_passive_entry_delay_strict_start_and_stale_terminal():
    n_bars = 60
    # Start BTC bars 15 minutes (3 bars) after BASE_MS -> entry_delay_ms = 900_000
    btc_bars = _make_bars(BASE_MS + 3 * STEP_MS, n_bars, [100.0] * (n_bars + 1), spread_pct=0.0)
    eth_bars = _make_bars(BASE_MS, n_bars, [100.0] * (n_bars + 1), spread_pct=0.0)
    bars_5m = {("BTCUSDT", "spot"): btc_bars, ("ETHUSDT", "spot"): eth_bars}

    win_start = BASE_MS
    win_end = BASE_MS + 30 * STEP_MS

    with pytest.raises(ValueError, match="Passive benchmark entry delayed"):
        simulate_passive_btc_eth(bars_5m, 100_000.0, None, win_start, win_end, strict_start=True)

    # Also test stale terminal mark: drop all bars in final 2 hours before window_end_ms
    win_end_stale = BASE_MS + 50 * STEP_MS
    stale_eth = _make_bars(BASE_MS, 55, [100.0] * 56, spread_pct=0.0, missing_indices=set(range(25, 55)))
    res = simulate_passive_btc_eth(
        {("BTCUSDT", "spot"): btc_bars, ("ETHUSDT", "spot"): stale_eth},
        100_000.0, None, win_start, win_end_stale, strict_start=False,
    )
    assert res["summary"]["entry_delay_ms"]["BTCUSDT"] == 900_000
    assert res["summary"]["entry_delay_ms"]["ETHUSDT"] == 0
    assert res["summary"]["stale_terminal_mark"] is True


def test_latest_completed_close_unsorted_index():
    bars = _make_bars(BASE_MS, 10, [100.0 + i for i in range(11)], spread_pct=0.0)
    shuffled = bars.iloc[[5, 1, 8, 0, 9, 3, 2, 7, 4, 6]]
    assert not shuffled.index.is_monotonic_increasing
    # At BASE_MS + 6*STEP_MS, latest completed bar is index 5 (event_ms=5*STEP_MS, end_ms=6*STEP_MS, close=106.0)
    assert _latest_completed_close(shuffled, BASE_MS + 6 * STEP_MS) == pytest.approx(106.0)


def test_nyse_close_ms_alignment_integration():
    sessions = [date(2023, 6, 1), date(2023, 6, 2), date(2023, 6, 5)]
    spy_rows = []
    for d in sessions:
        close_ms, is_early = nyse_close_ms(d)
        spy_rows.append({"date": d.isoformat(), "end_ms": close_ms, "is_early_close": is_early})

    # Cover June 1 00:00 UTC through June 6 00:00 UTC (5 days = 1440 5m bars)
    n_bars = 5 * 288
    bars_spot = _make_bars(BASE_MS, n_bars, np.linspace(20_000.0, 21_000.0, n_bars + 1), spread_pct=0.0)
    bars_perp = _make_bars(BASE_MS, n_bars, np.linspace(1_500.0, 1_550.0, n_bars + 1), spread_pct=0.0)
    bars_5m = {
        ("BTCUSDT", "spot"): bars_spot,
        ("ETHUSDT", "perp"): bars_perp,
    }
    funding = {"ETHUSDT": _make_funding(BASE_MS, BASE_MS + n_bars * STEP_MS, lambda s: 0.0001)}
    events_df = pd.DataFrame([
        _make_event_row(spy_rows[0]["end_ms"] + HALF_HOUR_MS, "BTCUSDT", "long", votes=2),
        _make_event_row(spy_rows[0]["end_ms"] + HALF_HOUR_MS, "ETHUSDT", "short", votes=2),
    ])

    marks = [r["end_ms"] for r in spy_rows]
    res = simulate_portfolio(
        events_df,
        bars_5m,
        funding,
        SimConfig(arm="spot_long_perp_short", hold_ms=12 * 3_600_000),
        mark_timestamps_ms=marks,
        window_start_ms=marks[0],
        window_end_ms=marks[-1],
    )
    assert res["equity_marked"].index[0] == spy_rows[0]["end_ms"]
    assert list(res["equity_marked"].index) == marks
    assert res["summary"]["stale_mark_count"] == 0
    assert res["summary"]["bankrupt"] is False


