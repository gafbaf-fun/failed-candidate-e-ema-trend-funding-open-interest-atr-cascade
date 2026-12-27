"""Offline synthetic unit tests for Candidate E causal HTF portfolio simulator (e_sim.py)."""
from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from ml_bot import d_sim
from ml_bot.e_sim import (
    COOLDOWN_MS,
    EPolicyConfig,
    HOLDOUT_START_MS,
    TWELVE_H_MS,
    simulate_candidate_e,
    simulate_matched_random_htf,
    simulate_overlay_c_random_placebo,
)

STEP_MS = d_sim.STEP_MS
HALF_HOUR_MS = d_sim.HALF_HOUR_MS
EIGHT_H_MS = d_sim.EIGHT_HOURS_MS
DAY_MS = d_sim.DAY_MS


def _ts(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=UTC).timestamp() * 1000)


def _make_bars_5m(
    start_ms: int,
    n_bars: int,
    price: float = 20_000.0,
    overrides: dict[int, tuple[float, float, float, float]] | None = None,
    drop_ms: set[int] | None = None,
) -> pd.DataFrame:
    """Create contiguous 5m bars indexed by event_ms with optional OHLC overrides and drops."""
    overrides = overrides or {}
    drop_ms = drop_ms or set()
    rows = []
    for i in range(n_bars):
        ev = start_ms + i * STEP_MS
        if ev in drop_ms:
            continue
        o, h, l, c = overrides.get(ev, (price, price, price, price))
        rows.append({
            "event_ms": ev,
            "end_ms": ev + STEP_MS,
            "open": float(o),
            "high": float(h),
            "low": float(l),
            "close": float(c),
            "volume": 10.0,
            "taker_buy": 5.0,
        })
    df = pd.DataFrame(rows).set_index("event_ms")
    df.index = df.index.astype("int64")
    df["end_ms"] = df["end_ms"].astype("int64")
    return df


def _btc_bars(*args, make=_make_bars_5m, **kw) -> dict[tuple[str, str], pd.DataFrame]:
    return {("BTCUSDT", market): make(*args, **kw) for market in ("spot", "perp")}


def _make_funding(start_ms: int, n_slots: int, rate: float = 0.0) -> pd.DataFrame:
    first_slot = (start_ms // EIGHT_H_MS) * EIGHT_H_MS
    rows = [
        {"slot_ms": first_slot + i * EIGHT_H_MS, "event_ms": first_slot + i * EIGHT_H_MS, "rate": float(rate)}
        for i in range(n_slots)
    ]
    df = pd.DataFrame(rows).set_index("slot_ms")
    df.index = df.index.astype("int64")
    df["event_ms"] = df["event_ms"].astype("int64")
    return df


def _make_htf_row(
    open_ms: int,
    *,
    close: float = 20_000.0,
    atr_14: float = 400.0,
    sigma_hat: float = 0.35,
    base_dir: str = "neutral",
    cost_hurdle_ok: bool = True,
    ova_available: bool = True,
    ova_long: bool = False,
    ova_short: bool = False,
    ovb_state_k20: str = "NORMAL",
    ovb_range_low_k20: float = np.nan,
    ovb_block_k20: bool = False,
    ovb_s1_k20: bool = False,
    ovb_s2_k20: bool = False,
    ovb_s3_k20: bool = False,
    ovd_bull_flip_2bar: bool = False,
    model_available_ms: int | None = None,
) -> dict:
    end_ms = open_ms + TWELVE_H_MS
    avail = end_ms + STEP_MS if model_available_ms is None else model_available_ms
    return {
        "open_ms": open_ms,
        "end_ms": end_ms,
        "model_available_ms": avail,
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "volume": 1000.0,
        "bar_valid": True,
        "is_warmup": False,
        "atr_14": atr_14,
        "sigma_hat": sigma_hat,
        "ema_fast": close,
        "ema_slow": close,
        "r1_dist": 2.5 * atr_14,
        "cost_hurdle_ok": cost_hurdle_ok,
        "base_dir": base_dir,
        "ovA_available": ova_available,
        "ovA_crowded_unflushed_long": ova_long,
        "ovA_crowded_unflushed_short": ova_short,
        "ovB_state_k20": ovb_state_k20,
        "ovB_range_low_k20": ovb_range_low_k20,
        "ovB_long_blocked_k20": ovb_block_k20,
        "ovB_stage1_trigger_k20": ovb_s1_k20,
        "ovB_stage2_trigger_k20": ovb_s2_k20,
        "ovB_stage3_trigger_k20": ovb_s3_k20,
        "ovB_state_k25": "NORMAL",
        "ovB_range_low_k25": np.nan,
        "ovB_long_blocked_k25": False,
        "ovB_stage1_trigger_k25": False,
        "ovB_stage2_trigger_k25": False,
        "ovB_stage3_trigger_k25": False,
        "ovD_bull_flip_2bar": ovd_bull_flip_2bar,
    }


def _make_htf_df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).set_index("open_ms")
    df.index = df.index.astype("int64")
    df["end_ms"] = df["end_ms"].astype("int64")
    df["model_available_ms"] = df["model_available_ms"].astype("int64")
    return df.sort_index()


def _make_ovc_df(items: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(items).set_index("model_available_ms")
    df.index = df.index.astype("int64")
    df.index.name = "model_available_ms"
    return df.sort_index()


def _empty_htf() -> pd.DataFrame:
    return pd.DataFrame(columns=["end_ms", "model_available_ms", "close", "atr_14", "sigma_hat", "base_dir", "bar_valid", "is_warmup", "cost_hurdle_ok"])


def test_config_validation_and_guards() -> None:
    with pytest.raises(ValueError):
        EPolicyConfig(name="")
    with pytest.raises(ValueError):
        EPolicyConfig(name="bad_arm", arm="perp_both")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EPolicyConfig(name="bad_delay", extra_delay_ms=1000)
    with pytest.raises(ValueError):
        EPolicyConfig(name="bad_cap", per_asset_cap=1.5)

    t0 = _ts(2022, 2, 1, 0, 0)
    bars = {
        ("BTCUSDT", "spot"): _make_bars_5m(t0, 600, 20_000.0),
        ("BTCUSDT", "perp"): _make_bars_5m(t0, 600, 20_000.0),
        ("ETHUSDT", "spot"): _make_bars_5m(t0, 600, 1_500.0),
        ("ETHUSDT", "perp"): _make_bars_5m(t0, 600, 1_500.0),
    }
    funding = {"BTCUSDT": _make_funding(t0, 10, 0.0), "ETHUSDT": _make_funding(t0, 10, 0.0)}

    # Causal violation: model_available_ms < end_ms + 300_000
    bad_htf = {
        "BTCUSDT": _make_htf_df([_make_htf_row(t0, base_dir="long", model_available_ms=t0 + TWELVE_H_MS)]),
        "ETHUSDT": _empty_htf(),
    }
    with pytest.raises(ValueError, match="causal violation"):
        simulate_candidate_e(
            bad_htf, bars, funding, EPolicyConfig(name="causal_test"),
            window_start_ms=t0, window_end_ms=t0 + 2 * DAY_MS,
        )

    # Holdout firewall: window_end_ms >= 2024-01-01
    good_htf = {"BTCUSDT": _make_htf_df([_make_htf_row(t0, base_dir="neutral")]), "ETHUSDT": _empty_htf()}
    with pytest.raises(ValueError, match="holdout firewall"):
        simulate_candidate_e(
            good_htf, bars, funding, EPolicyConfig(name="firewall_test"),
            window_start_ms=t0, window_end_ms=HOLDOUT_START_MS,
        )


def test_base_slps_vs_long_spot_accounting_funding_and_hurdle() -> None:
    t0 = _ts(2022, 2, 1, 0, 0)
    t_enter = t0 + TWELVE_H_MS + STEP_MS  # 12:05 UTC
    t_flip = t0 + 2 * TWELVE_H_MS + STEP_MS  # 2022-02-02 00:05 UTC
    t_end = t0 + 2 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10

    # Short perp enters at 20_000, settles 1 funding slot (16:00 UTC) at +0.001, closes at 19_000
    overrides_btc = {}
    for ev in range(t0, t_end + STEP_MS, STEP_MS):
        if ev < t_flip:
            overrides_btc[ev] = (20_000.0, 20_000.0, 20_000.0, 20_000.0)
        else:
            overrides_btc[ev] = (19_000.0, 19_000.0, 19_000.0, 19_000.0)

    bars = {
        ("BTCUSDT", "spot"): _make_bars_5m(t0, n_bars, 20_000.0, overrides_btc),
        ("BTCUSDT", "perp"): _make_bars_5m(t0, n_bars, 20_000.0, overrides_btc),
        ("ETHUSDT", "spot"): _make_bars_5m(t0, n_bars, 1_500.0),
        ("ETHUSDT", "perp"): _make_bars_5m(t0, n_bars, 1_500.0),
    }
    funding = {
        "BTCUSDT": _make_funding(t0, 10, rate=0.001),  # +10 bps => shorts RECEIVE funding
        "ETHUSDT": _make_funding(t0, 10, rate=0.0),
    }

    htf = {
        "BTCUSDT": _make_htf_df([
            # Bar 0: cost hurdle rejected (r1/close = 2.5*10/20000 = 0.00125 < 0.0060)
            _make_htf_row(t0 - TWELVE_H_MS, close=20_000.0, atr_14=10.0, base_dir="short", cost_hurdle_ok=False),
            # Bar 1: valid short signal (r1/close = 2.5*400/20000 = 0.05 => w_risk = 0.025/0.05 = 0.50)
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, sigma_hat=0.35, base_dir="short", cost_hurdle_ok=True),
            # Bar 2: trend flip to long triggers close of short (at t_flip = 2022-02-02 00:05)
            _make_htf_row(t0 + TWELVE_H_MS, close=19_000.0, atr_14=400.0, sigma_hat=0.35, base_dir="long", cost_hurdle_ok=True),
        ]),
        "ETHUSDT": _empty_htf(),
    }

    res_slps = simulate_candidate_e(
        htf, bars, funding,
        EPolicyConfig(name="base_slps", arm="spot_long_perp_short"),
        window_start_ms=t0 - STEP_MS, window_end_ms=t_end,
    )
    assert list(res_slps["equity_marked"].columns) == d_sim._EQUITY_COLS
    assert list(res_slps["equity_daily_utc"].columns) == d_sim._EQUITY_COLS

    # Cost hurdle rejection recorded
    assert "cost_hurdle" in set(res_slps["skipped"]["reason"])

    trades = res_slps["trades"]
    assert len(trades) == 2  # short perp closed + subsequent long spot liquidated at t_end
    short_t = trades.iloc[0]
    assert short_t["side"] == "short" and short_t["market"] == "perp"
    assert short_t["entry_ms"] == t_enter and short_t["exit_ms"] == t_flip
    assert short_t["exit_reason"] == "trend_flip"

    # Exact short execution math
    fee_r = 0.0005
    slip = 0.0005
    notional = 50_000.0
    entry_px = 20_000.0 * (1.0 - slip)
    exit_px = 19_000.0 * (1.0 + slip)
    qty = notional / entry_px
    expected_funding = 2 * qty * 20_000.0 * 0.001  # 16:00 UTC + 00:00 UTC both settled before 00:05 exit!
    expected_gross = -qty * (19_000.0 - 20_000.0)
    expected_fees = notional * fee_r + qty * exit_px * fee_r
    expected_slip = -qty * (entry_px - 20_000.0) - qty * (19_000.0 - exit_px)
    expected_net = expected_gross - expected_fees - expected_slip + expected_funding

    assert short_t["funding_usd"] == pytest.approx(expected_funding, abs=1e-6)
    assert short_t["gross_pnl"] == pytest.approx(expected_gross, abs=1e-6)
    assert short_t["fee_usd"] == pytest.approx(expected_fees, abs=1e-6)
    assert short_t["slippage_usd"] == pytest.approx(expected_slip, abs=1e-6)
    assert short_t["net_pnl"] == pytest.approx(expected_net, abs=1e-6)

    # Exact cash/equity conservation: sum(net_pnl) == terminal_equity - initial_capital
    assert trades["net_pnl"].sum() == pytest.approx(
        res_slps["summary"]["terminal_equity"] - res_slps["summary"]["initial_capital"], abs=1e-6,
    )
    assert res_slps["summary"]["n_base_campaigns"] == 2
    assert res_slps["summary"]["total_missing_funding_slots"] == 0

    # Long spot skips the short signal cleanly
    res_spot = simulate_candidate_e(
        htf, bars, funding,
        EPolicyConfig(name="base_spot", arm="long_spot"),
        window_start_ms=t0 - STEP_MS, window_end_ms=t_end,
    )
    assert "skipped_arm" in set(res_spot["skipped"]["reason"])
    assert (res_spot["trades"]["market"] == "spot").all()
    assert res_spot["summary"]["total_funding_usd"] == 0.0



def test_hard_stop_gap_fill_cooldown_and_soft_stop() -> None:
    t0 = _ts(2022, 3, 1, 0, 0)
    t_enter = t0 + TWELVE_H_MS + STEP_MS  # 12:05 UTC
    t_gap = t_enter + 10 * STEP_MS
    t_end = t0 + 3 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10

    # Long enters at 20_000, ATR=400 => hard_stop = 20_000 - 4*400 = 18_400
    # Gap down bar opens at 18_000 (below hard_stop 18_400) => fill at min(18_000, 18_400) = 18_000
    overrides = {
        t_gap: (18_000.0, 18_500.0, 17_900.0, 18_200.0),
    }
    bars = _btc_bars(t0, n_bars, 20_000.0, overrides)
    funding = {"BTCUSDT": _make_funding(t0, 15, 0.0)}

    # Next two 12H bars try to re-enter long: bar at t0+12H (exec t0+24H+5m < gap+24H) MUST be blocked by cooldown;
    # bar at t0+36H (exec t0+48H+5m >= gap+24H) is allowed!
    htf = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long"),
            _make_htf_row(t0 + TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long"),
            _make_htf_row(t0 + 2 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long"),
            _make_htf_row(t0 + 3 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long"),
        ]),
    }

    res = simulate_candidate_e(
        htf, bars, funding,
        EPolicyConfig(name="hard_stop_test", overlay_d="tp20_nobe"),  # also verifies stop beats TP on same bar
        window_start_ms=t0, window_end_ms=t_end,
    )
    trades = res["trades"]
    assert trades.iloc[0]["exit_reason"] == "hard_stop"
    assert trades.iloc[0]["exit_open"] == 18_000.0  # gap fill min(open, hard_stop)
    assert trades.iloc[0]["exit_ms"] == t_gap + STEP_MS
    assert res["summary"]["n_hard_stops"] == 1
    assert "blocked_cooldown" in set(res["skipped"]["reason"])
    # Second entry must be strictly >= hard_stop_exit_ms + 24H
    assert len(trades) == 2
    assert trades.iloc[1]["entry_ms"] >= trades.iloc[0]["exit_ms"] + COOLDOWN_MS

    # Soft stop test: intrabar wick below soft_stop (19_000) but above hard_stop (18_400) does NOT stop out;
    # 12H close below soft_stop DOES stop out!
    wick_t = t_enter + 5 * STEP_MS
    soft_close_t = t0 + TWELVE_H_MS
    overrides_soft = {wick_t: (20_000.0, 20_000.0, 18_600.0, 20_000.0)}
    bars_soft = _btc_bars(t0, n_bars, 20_000.0, overrides_soft)
    htf_soft = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long"),
            _make_htf_row(soft_close_t, close=18_900.0, atr_14=400.0, base_dir="long"),  # < 19_000 soft_stop
        ]),
    }
    res_soft = simulate_candidate_e(
        htf_soft, bars_soft, funding,
        EPolicyConfig(name="soft_stop_test"),
        window_start_ms=t0, window_end_ms=t_end,
    )
    assert res_soft["trades"].iloc[0]["exit_reason"] == "soft_stop"
    assert res_soft["trades"].iloc[0]["exit_ms"] == soft_close_t + TWELVE_H_MS + STEP_MS
    assert res_soft["summary"]["n_soft_stops"] == 1
    assert res_soft["summary"]["n_hard_stops"] == 0


def test_overlay_a_haircut_and_gate() -> None:
    t0 = _ts(2022, 4, 1, 0, 0)
    t_end = t0 + 2 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10
    bars = _btc_bars(t0, n_bars, 20_000.0)
    funding = {"BTCUSDT": _make_funding(t0, 10, 0.0)}
    htf = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long", ova_long=True),
        ]),
    }

    res_base = simulate_candidate_e(htf, bars, funding, EPolicyConfig(name="base", overlay_a="none"), window_start_ms=t0, window_end_ms=t_end)
    res_hair = simulate_candidate_e(htf, bars, funding, EPolicyConfig(name="a1", overlay_a="haircut"), window_start_ms=t0, window_end_ms=t_end)
    res_gate = simulate_candidate_e(htf, bars, funding, EPolicyConfig(name="a2", overlay_a="gate"), window_start_ms=t0, window_end_ms=t_end)

    assert res_hair["trades"].iloc[0]["notional"] == pytest.approx(0.50 * res_base["trades"].iloc[0]["notional"], abs=1e-4)
    assert res_hair["summary"]["overlay_activations"] == 1
    assert res_gate["trades"].empty
    assert "blocked_overlay" in set(res_gate["skipped"]["reason"])
    assert res_gate["summary"]["overlay_activations"] == 1


def test_overlay_b_lock_and_staged_reentry() -> None:
    t0 = _ts(2022, 5, 1, 0, 0)
    t_end = t0 + 4 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10
    bars = _btc_bars(t0, n_bars, 20_000.0)
    funding = {"BTCUSDT": _make_funding(t0, 20, 0.0)}

    # lock_k20 blocks long entry in CASCADE
    htf_lock = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long", ovb_state_k20="CASCADE", ovb_block_k20=True),
        ]),
    }
    res_lock = simulate_candidate_e(
        htf_lock, bars, funding,
        EPolicyConfig(name="b1_k20", overlay_b="lock_k20"),
        window_start_ms=t0, window_end_ms=t_end,
    )
    assert res_lock["trades"].empty
    assert "blocked_overlay" in set(res_lock["skipped"]["reason"])
    assert res_lock["summary"]["overlay_activations"] == 1

    # staged_k20: Stage 1 (1/3) + Stage 2 (1/3) + Stage 3 (1/3) = 1.0 * N_base (50k)
    htf_s3 = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="short", ovb_state_k20="RANGE_FORMING", ovb_range_low_k20=19_000.0, ovb_s1_k20=True),
            _make_htf_row(t0 + TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="short", ovb_state_k20="RANGE_FORMING", ovb_range_low_k20=19_000.0, ovb_s2_k20=True),
            _make_htf_row(t0 + 2 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long", ovb_state_k20="NORMAL", ovb_s3_k20=True),
        ]),
    }
    res_s3 = simulate_candidate_e(
        htf_s3, bars, funding,
        EPolicyConfig(name="b2_staged", overlay_b="staged_k20"),
        window_start_ms=t0, window_end_ms=t_end,
    )
    tr = res_s3["trades"]
    assert len(tr) == 3
    assert res_s3["summary"]["n_base_campaigns"] == 1
    assert res_s3["summary"]["overlay_activations"] == 3
    assert tr.iloc[0]["notional"] == pytest.approx(50_000.0 / 3.0, abs=10.0)
    assert tr.iloc[1]["notional"] == pytest.approx(50_000.0 / 3.0, abs=10.0)
    assert tr["notional"].sum() <= 50_000.0 + 1.0  # strictly capped at N_base

    # Missed Stage 2: Stage 1 (1/3) + Stage 3 (2/3) = 1.0 * N_base (zero fictional Stage 2 fill)
    htf_miss2 = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="short", ovb_state_k20="RANGE_FORMING", ovb_range_low_k20=19_000.0, ovb_s1_k20=True),
            _make_htf_row(t0 + 2 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long", ovb_state_k20="NORMAL", ovb_s3_k20=True),
        ]),
    }
    res_miss2 = simulate_candidate_e(
        htf_miss2, bars, funding,
        EPolicyConfig(name="b2_miss2", overlay_b="staged_k20"),
        window_start_ms=t0, window_end_ms=t_end,
    )
    tr2 = res_miss2["trades"]
    assert len(tr2) == 2
    assert tr2.iloc[0]["notional"] == pytest.approx(50_000.0 / 3.0, abs=10.0)
    assert tr2.iloc[1]["notional"] == pytest.approx(2.0 * 50_000.0 / 3.0, abs=50.0)


def _trig(avail_ms: int, direction: str, two_plus: bool, flow_cross: bool, flow_group: str | None = None) -> dict:
    return {
        "model_available_ms": avail_ms,
        "open_ms": avail_ms - STEP_MS - HALF_HOUR_MS,
        "end_ms": avail_ms - STEP_MS,
        "direction": direction,
        "votes": 2 if two_plus else 1,
        "two_plus": two_plus,
        "flow_group": flow_group or (direction if flow_cross else "neutral"),
        "positioning": "neutral",
        "cross": direction if flow_cross else "neutral",
        "is_two_plus": two_plus,
        "is_flow_cross": flow_cross,
    }


def test_overlay_c_triggers_and_guards() -> None:
    t0 = _ts(2022, 6, 1, 0, 0)
    t_enter = t0 + TWELVE_H_MS + STEP_MS  # 12:05
    t_too_early = t_enter + 6 * 3_600_000  # +6h (< 12H hold) -> IGNORED
    t_first = t_enter + TWELVE_H_MS + HALF_HOUR_MS  # +12.5h -> FIRES
    t_second_early = t_first + 6 * 3_600_000  # +6h after first (< 24H) -> IGNORED for C1
    t_second_ok = t_first + DAY_MS + HALF_HOUR_MS  # +24.5h after first -> CLOSES remaining 50%
    t_end = t0 + 4 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10

    bars = _btc_bars(t0, n_bars, 20_000.0)
    funding = {"BTCUSDT": _make_funding(t0, 20, 0.0)}
    htf = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long"),
        ]),
    }

    # Zero standalone entries when flat
    htf_flat = {"BTCUSDT": _make_htf_df([_make_htf_row(t0, base_dir="neutral")])}
    ovc_flat = {"BTCUSDT": _make_ovc_df([_trig(t_first, "short", True, True)])}
    res_flat = simulate_candidate_e(
        htf_flat, bars, funding,
        EPolicyConfig(name="c_flat", overlay_c="exit_twoplus"),
        overlay_c_triggers=ovc_flat, window_start_ms=t0, window_end_ms=t_end,
    )
    assert res_flat["trades"].empty and res_flat["summary"]["overlay_activations"] == 0

    # C1 tighten_twoplus: ignores <12H, closes 50% on t_first, ignores +6h, closes remaining 50% on t_second_ok
    ovc_c1 = {
        "BTCUSDT": _make_ovc_df([
            _trig(t_too_early, "short", True, False),
            _trig(t_first, "short", True, False),
            _trig(t_second_early, "short", True, False),
            _trig(t_second_ok, "short", True, False),
        ]),
    }
    res_c1 = simulate_candidate_e(
        htf, bars, funding,
        EPolicyConfig(name="c1", overlay_c="tighten_twoplus"),
        overlay_c_triggers=ovc_c1, window_start_ms=t0, window_end_ms=t_end,
    )
    tc1 = res_c1["trades"]
    assert len(tc1) == 2
    assert tc1.iloc[0]["exit_reason"] == "overlay_c_partial_1"
    assert tc1.iloc[0]["exit_ms"] == t_first
    assert tc1.iloc[0]["notional"] == pytest.approx(25_000.0, abs=1e-4)
    assert tc1.iloc[1]["exit_reason"] == "overlay_c_partial_2"
    assert tc1.iloc[1]["exit_ms"] == t_second_ok
    assert tc1.iloc[1]["notional"] == pytest.approx(25_000.0, abs=1e-4)
    assert res_c1["summary"]["overlay_activations"] == 2

    # C3 exit_flowcross ignores is_two_plus-only trigger, fires on is_flow_cross trigger
    ovc_c3 = {
        "BTCUSDT": _make_ovc_df([
            _trig(t_first, "short", True, False),
            _trig(t_second_ok, "short", True, True),
        ]),
    }
    res_c3 = simulate_candidate_e(
        htf, bars, funding,
        EPolicyConfig(name="c3", overlay_c="exit_flowcross"),
        overlay_c_triggers=ovc_c3, window_start_ms=t0, window_end_ms=t_end,
    )
    assert len(res_c3["trades"]) == 1
    assert res_c3["trades"].iloc[0]["exit_reason"] == "overlay_c_exit"
    assert res_c3["trades"].iloc[0]["exit_ms"] == t_second_ok
    assert res_c3["summary"]["overlay_activations"] == 1


def test_overlay_d_tp1_strict_fill_through_and_be_divergence() -> None:
    t0 = _ts(2022, 7, 1, 0, 0)
    t_enter = t0 + TWELVE_H_MS + STEP_MS
    t_touch = t_enter + 5 * STEP_MS
    t_through = t_enter + 10 * STEP_MS
    t_pullback = t_enter + 15 * STEP_MS
    t_end = t0 + 2 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10

    # Long enters 20_000, ATR=400 => r1=1000, r_pct=0.05, tp1(2.0R) = 22_000
    # Touch bar high == 22_000 MUST NOT fill!
    overrides_touch_only = {
        t_touch: (20_000.0, 22_000.0, 20_000.0, 20_500.0),
    }
    bars_touch = _btc_bars(t0, n_bars, 20_000.0, overrides_touch_only)
    funding = {"BTCUSDT": _make_funding(t0, 10, 0.0)}
    htf = {"BTCUSDT": _make_htf_df([_make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long")])}

    res_touch = simulate_candidate_e(
        htf, bars_touch, funding,
        EPolicyConfig(name="d1_touch", overlay_d="tp20_nobe"),
        window_start_ms=t0, window_end_ms=t_end,
    )
    assert res_touch["summary"]["n_partial_exits"] == 0
    assert res_touch["summary"]["overlay_activations"] == 0

    # Fill-through bar (high=22_001 > 22_000) fills f_net = clip((1 + 0.002/0.05)/3, 0.2, 0.6) = 1.04/3
    # Keep intermediate bars at 21_000 (> BE 20_040) so BE stop fires strictly on t_pullback!
    overrides_fill = {
        t_touch: (20_000.0, 22_000.0, 20_000.0, 20_500.0),
        t_through: (20_500.0, 22_001.0, 20_500.0, 21_500.0),
    }
    for ev in range(t_through + STEP_MS, t_pullback, STEP_MS):
        overrides_fill[ev] = (21_000.0, 21_000.0, 21_000.0, 21_000.0)
    overrides_fill[t_pullback] = (21_000.0, 21_000.0, 19_900.0, 20_000.0)
    bars_fill = _btc_bars(t0, n_bars, 20_000.0, overrides_fill)

    res_nobe = simulate_candidate_e(
        htf, bars_fill, funding,
        EPolicyConfig(name="d1_nobe", overlay_d="tp20_nobe"),
        window_start_ms=t0, window_end_ms=t_end,
    )
    res_be = simulate_candidate_e(
        htf, bars_fill, funding,
        EPolicyConfig(name="d2_be", overlay_d="tp20_be"),
        window_start_ms=t0, window_end_ms=t_end,
    )

    f_net_expected = (1.0 + 0.0020 / 0.05) / 3.0
    tp_row = res_nobe["trades"].iloc[0]
    assert tp_row["exit_reason"] == "tp1_partial"
    assert tp_row["exit_ms"] == t_through + STEP_MS
    assert tp_row["notional"] == pytest.approx(50_000.0 * f_net_expected, abs=1.0)
    assert res_nobe["trades"].iloc[1]["exit_reason"] == "terminal_liquidation"
    assert res_nobe["summary"]["n_be_stops"] == 0

    assert res_be["trades"].iloc[0]["exit_reason"] == "tp1_partial"
    assert res_be["trades"].iloc[1]["exit_reason"] == "be_stop"
    assert res_be["trades"].iloc[1]["exit_ms"] == t_pullback + STEP_MS
    assert res_be["summary"]["n_be_stops"] == 1


def test_overlay_d5_runner30_hedge_coexistence_and_leverage_cap() -> None:
    t0 = _ts(2022, 8, 1, 0, 0)
    t_b1 = t0 + TWELVE_H_MS
    t_b2 = t0 + 2 * TWELVE_H_MS
    t_b3 = t0 + 3 * TWELVE_H_MS
    t_end = t0 + 3 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10

    # Short enters at 20_000 (ATR=400, r1=1000). Drops to 17_500 (+2.5R >= 2.0R) at t_b1.
    # At t_b2, base_dir flips long => closes 70%, transfers 30% to hedge_positions, opens spot long!
    # At t_b3, ovD_bull_flip_2bar=True => closes 30% hedge runner!
    t_b2_exec = t_b2 + TWELVE_H_MS + STEP_MS
    t_b3_exec = t_b3 + TWELVE_H_MS + STEP_MS
    overrides = {}
    for ev in range(t0, t_end + STEP_MS, STEP_MS):
        if ev < t_b2_exec:
            overrides[ev] = (18_000.0, 18_000.0, 18_000.0, 18_000.0) if ev >= t0 + TWELVE_H_MS + 20 * STEP_MS else (20_000.0, 20_000.0, 20_000.0, 20_000.0)
        elif ev < t_b3_exec:
            overrides[ev] = (18_500.0, 18_500.0, 18_500.0, 18_500.0)
        else:
            overrides[ev] = (19_000.0, 19_000.0, 19_000.0, 19_000.0)

    bars = _btc_bars(t0, n_bars, 20_000.0, overrides)
    funding = {"BTCUSDT": _make_funding(t0, 20, rate=0.0005)}
    htf = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="short"),
            _make_htf_row(t_b1, close=17_500.0, atr_14=400.0, base_dir="short"),  # +2.5R
            _make_htf_row(t_b2, close=18_500.0, atr_14=400.0, base_dir="long"),   # flips long
            _make_htf_row(t_b3, close=19_000.0, atr_14=400.0, base_dir="long", ovd_bull_flip_2bar=True),
        ]),
    }

    res = simulate_candidate_e(
        htf, bars, funding,
        EPolicyConfig(name="d5_runner30", overlay_d="runner30"),
        window_start_ms=t0, window_end_ms=t_end,
    )
    tr = res["trades"]
    reasons = set(tr["exit_reason"])
    assert "runner30_transfer_close" in reasons
    assert "runner30_bull_flip" in reasons
    hedge_rows = tr[tr["sleeve"] == "hedge"]
    assert len(hedge_rows) == 1
    assert hedge_rows.iloc[0]["market"] == "perp"
    assert hedge_rows.iloc[0]["funding_usd"] != 0.0
    # Aggregate gross exposure never exceeds 1.0x equity (small tolerance for MTM tick noise)
    eq_df = res["equity_daily_utc"]
    assert (eq_df["gross_exposure"] <= eq_df["equity"] * 1.001).all()
    assert tr["net_pnl"].sum() == pytest.approx(res["summary"]["terminal_equity"] - 100_000.0, abs=1e-5)


def test_random_controls_determinism() -> None:
    t0 = _ts(2022, 9, 1, 0, 0)
    n_htf = 20
    t_end = t0 + (n_htf // 2 + 2) * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 20

    bars = _btc_bars(t0, n_bars, 20_000.0)
    funding = {"BTCUSDT": _make_funding(t0, 50, 0.0001)}
    rows = []
    for i in range(n_htf):
        op = t0 + i * TWELVE_H_MS
        rows.append(_make_htf_row(
            op,
            close=20_000.0 + 100.0 * (i % 3),
            atr_14=400.0 + 50.0 * (i % 4),
            sigma_hat=0.25 + 0.1 * (i % 3),
            base_dir="long" if i == 2 else ("short" if i == 10 else "neutral"),
        ))
    htf = {"BTCUSDT": _make_htf_df(rows)}

    base_cfg = EPolicyConfig(name="base_ctrl")
    base_res = simulate_candidate_e(htf, bars, funding, base_cfg, window_start_ms=t0, window_end_ms=t_end)

    r1 = simulate_matched_random_htf(htf, bars, funding, base_res["trades"], seed=42, window_start_ms=t0, window_end_ms=t_end)
    r2 = simulate_matched_random_htf(htf, bars, funding, base_res["trades"], seed=42, window_start_ms=t0, window_end_ms=t_end)
    assert r1["trades"].equals(r2["trades"])
    assert r1["summary"] == r2["summary"]

    # Overlay C placebo determinism
    target_ovc = pd.DataFrame([{
        "symbol": "BTCUSDT", "side": "long", "exit_ms": t0 + 5 * DAY_MS, "exit_reason": "overlay_c_partial_1",
    }])
    p1 = simulate_overlay_c_random_placebo(htf, bars, funding, base_cfg, target_ovc, mode="tighten", seed=42, window_start_ms=t0, window_end_ms=t_end)
    p2 = simulate_overlay_c_random_placebo(htf, bars, funding, base_cfg, target_ovc, mode="tighten", seed=42, window_start_ms=t0, window_end_ms=t_end)
    assert p1["trades"].equals(p2["trades"])
    assert p1["summary"] == p2["summary"]
    assert p1["summary"]["overlay_activations"] == 1


def test_missing_entry_and_delayed_exit() -> None:
    t0 = _ts(2022, 10, 1, 0, 0)
    t_miss_entry = t0 + TWELVE_H_MS + STEP_MS
    t_ok_entry = t0 + 2 * TWELVE_H_MS + STEP_MS
    t_miss_exit = t0 + 3 * TWELVE_H_MS + STEP_MS
    t_end = t0 + 3 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10

    drops = {t_miss_entry, t_miss_exit, t_miss_exit + STEP_MS}
    bars = _btc_bars(t0, n_bars, 20_000.0, drop_ms=drops)
    funding = {"BTCUSDT": _make_funding(t0, 15, 0.0)}
    htf = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long"),                  # entry missing!
            _make_htf_row(t0 + TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long"),    # enters cleanly
            _make_htf_row(t0 + 2 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="short"),  # exit bar missing -> delayed!
        ]),
    }

    res = simulate_candidate_e(
        htf, bars, funding, EPolicyConfig(name="missing_bars", arm="long_spot"),
        window_start_ms=t0, window_end_ms=t_end,
    )
    assert "missed_missing_entry" in set(res["skipped"]["reason"])
    tr = res["trades"]
    assert len(tr) == 1
    assert tr.iloc[0]["entry_ms"] == t_ok_entry
    assert tr.iloc[0]["exit_ms"] == t_miss_exit + 2 * STEP_MS
    assert tr.iloc[0]["status"] == "delayed_exit_missing_data"
    assert res["summary"]["n_open_at_end"] == 0


def _lifo_fixture(t0: int, t_end: int, t_s2_exec: int, t_trig: int) -> tuple[dict, dict]:
    """Staged short: 19_000 until Stage 2 fills at 20_500, then 20_000 from the opposing trigger on."""
    overrides = {}
    for ev in range(t0, t_end + STEP_MS, STEP_MS):
        if ev < t_s2_exec:
            overrides[ev] = (19_000.0, 19_000.0, 19_000.0, 19_000.0)
        elif ev < t_trig:
            overrides[ev] = (20_500.0, 20_500.0, 20_500.0, 20_500.0)
        else:
            overrides[ev] = (20_000.0, 20_000.0, 20_000.0, 20_000.0)
    htf = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=19_000.0, atr_14=400.0, base_dir="short", ovb_state_k20="RANGE_FORMING", ovb_range_low_k20=18_000.0, ovb_s1_k20=True),
            _make_htf_row(t0 + TWELVE_H_MS, close=20_500.0, atr_14=400.0, base_dir="short", ovb_state_k20="RANGE_FORMING", ovb_range_low_k20=18_000.0, ovb_s2_k20=True),
        ]),
    }
    return overrides, htf


def test_simultaneous_scaling_and_lifo_trim() -> None:
    t0 = _ts(2022, 11, 1, 0, 0)
    t_end = t0 + 4 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10

    bars = {
        ("BTCUSDT", "spot"): _make_bars_5m(t0, n_bars, 20_000.0),
        ("BTCUSDT", "perp"): _make_bars_5m(t0, n_bars, 20_000.0),
        ("ETHUSDT", "spot"): _make_bars_5m(t0, n_bars, 1_500.0),
        ("ETHUSDT", "perp"): _make_bars_5m(t0, n_bars, 1_500.0),
    }
    funding = {
        "BTCUSDT": _make_funding(t0, 20, 0.0),
        "ETHUSDT": _make_funding(t0, 20, 0.0),
    }
    htf_both = {
        "BTCUSDT": _make_htf_df([_make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long")]),
        "ETHUSDT": _make_htf_df([_make_htf_row(t0, close=1_500.0, atr_14=30.0, base_dir="long")]),
    }
    # Both request 0.50 * equity = $50k, max_gross_leverage = 0.80 => pro-rata $40k each!
    res_scale = simulate_candidate_e(
        htf_both, bars, funding,
        EPolicyConfig(name="scale_test", per_asset_cap=0.50, max_gross_leverage=0.80),
        window_start_ms=t0, window_end_ms=t_end,
    )
    assert res_scale["trades"]["notional"].sum() == pytest.approx(80_000.0, abs=1.0)
    assert res_scale["trades"].iloc[0]["notional"] == pytest.approx(40_000.0, abs=1.0)
    assert res_scale["trades"].iloc[1]["notional"] == pytest.approx(40_000.0, abs=1.0)

    # LIFO / most-vulnerable-first trim: Stage 1 entered at 19_000, Stage 2 entered at 20_500.
    # On opposing C1 trigger at 20_000, Stage 2 (negative unrealized_R, newer entry) MUST be trimmed first!
    t_s1_exec = t0 + TWELVE_H_MS + STEP_MS
    t_s2_exec = t0 + 2 * TWELVE_H_MS + STEP_MS
    t_trig = t_s1_exec + TWELVE_H_MS + HALF_HOUR_MS + TWELVE_H_MS  # >= 12H after Stage 1, after Stage 2
    overrides_lifo, htf_lifo = _lifo_fixture(t0, t_end, t_s2_exec, t_trig)
    bars_lifo = _btc_bars(t0, n_bars, 20_000.0, overrides_lifo)
    ovc_lifo = {
        "BTCUSDT": _make_ovc_df([_trig(t_trig, "short", True, False, flow_group="short")]),
    }
    res_lifo = simulate_candidate_e(
        htf_lifo, bars_lifo, {"BTCUSDT": _make_funding(t0, 20, 0.0)},
        EPolicyConfig(name="lifo_trim", overlay_b="staged_k20", overlay_c="tighten_twoplus"),
        overlay_c_triggers=ovc_lifo, window_start_ms=t0, window_end_ms=t_end,
    )
    partial_rows = res_lifo["trades"][res_lifo["trades"]["exit_reason"] == "overlay_c_partial_1"]
    assert len(partial_rows) >= 1
    assert partial_rows.iloc[0]["entry_open"] == 20_500.0  # Stage 2 trimmed FIRST!


# ---------------------------------------------------------------------------
# 10. Audit v1.1 Fixes: H3, H4/L6, M4, M5, M6, M7, M8, L2, L4
# ---------------------------------------------------------------------------

def test_h3_soft_stop_reentry_guard() -> None:
    t0 = _ts(2022, 11, 10, 0, 0)
    t_end = t0 + 6 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10
    bars = _btc_bars(t0, n_bars, 20_000.0)
    funding = {"BTCUSDT": _make_funding(t0, 30, 0.0)}

    # Scenario A: exit via soft_stop at b1 (peak=20_500), stays blocked on b1 (same bar),
    # b2 (+12h), b3 (+24h, close=20_200 <= 20_500), and re-enters on b4 (+36h, close=20_600 > 20_500)!
    htf_a = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long"),
            _make_htf_row(t0 + 1 * TWELVE_H_MS, close=20_500.0, atr_14=400.0, base_dir="long"),  # peak = 20_500
            _make_htf_row(t0 + 2 * TWELVE_H_MS, close=19_400.0, atr_14=400.0, base_dir="long"),  # < 19_500 soft_stop!
            _make_htf_row(t0 + 3 * TWELVE_H_MS, close=20_600.0, atr_14=400.0, base_dir="long"),  # < 24h elapsed -> blocked
            _make_htf_row(t0 + 4 * TWELVE_H_MS, close=20_200.0, atr_14=400.0, base_dir="long"),  # >= 24h but <= 20_500 -> blocked
            _make_htf_row(t0 + 5 * TWELVE_H_MS, close=20_600.0, atr_14=400.0, base_dir="long"),  # >= 24h AND > 20_500 -> ALLOWED!
        ]),
    }
    res_a = simulate_candidate_e(
        htf_a, bars, funding, EPolicyConfig(name="h3_breakout", arm="long_spot"),
        window_start_ms=t0, window_end_ms=t_end,
    )
    assert res_a["summary"]["n_soft_stops"] == 1
    assert "blocked_soft_stop_reentry" in set(res_a["skipped"]["reason"])
    tr_a = res_a["trades"]
    assert len(tr_a) == 2
    assert tr_a.iloc[1]["entry_ms"] == t0 + 6 * TWELVE_H_MS + STEP_MS
    assert tr_a.iloc[1]["entry_ms"] >= tr_a.iloc[0]["exit_ms"] + COOLDOWN_MS

    # Scenario B: base_dir resets to neutral on b3 => clears lock, re-entry allowed on b4 even below peak!
    htf_b = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long"),
            _make_htf_row(t0 + 1 * TWELVE_H_MS, close=20_500.0, atr_14=400.0, base_dir="long"),
            _make_htf_row(t0 + 2 * TWELVE_H_MS, close=19_400.0, atr_14=400.0, base_dir="long"),  # soft_stop
            _make_htf_row(t0 + 3 * TWELVE_H_MS, close=19_600.0, atr_14=400.0, base_dir="neutral"),  # reset!
            _make_htf_row(t0 + 4 * TWELVE_H_MS, close=19_800.0, atr_14=400.0, base_dir="long"),  # allowed even < 20_500!
        ]),
    }
    res_b = simulate_candidate_e(
        htf_b, bars, funding, EPolicyConfig(name="h3_reset", arm="long_spot"),
        window_start_ms=t0, window_end_ms=t_end,
    )
    assert len(res_b["trades"]) == 2
    assert res_b["trades"].iloc[1]["entry_ms"] == t0 + 5 * TWELVE_H_MS + STEP_MS
    assert res_b["summary"]["n_causal_violations"] == 0


def test_h4_l6_b2_short_cover_precedence_and_already_open() -> None:
    t0 = _ts(2022, 11, 20, 0, 0)
    t_end = t0 + 5 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10
    bars = _btc_bars(t0, n_bars, 20_000.0)
    funding = {"BTCUSDT": _make_funding(t0, 25, 0.0)}

    # Open short at t0; Stage 1 fires at t0+12H (covers short, opens Stage 1 long 1/3);
    # Stage 1 fires again at t0+24H while long is open => logs SKIPPED blocked_already_open;
    # Stage 2 AND Stage 3 both fire at t0+36H => Stage 3 takes precedence and fills remaining 2/3!
    htf = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="short"),
            _make_htf_row(t0 + TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="short", ovb_state_k20="RANGE_FORMING", ovb_range_low_k20=19_000.0, ovb_s1_k20=True),
            _make_htf_row(t0 + 2 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="short", ovb_state_k20="RANGE_FORMING", ovb_range_low_k20=19_000.0, ovb_s1_k20=True),
            _make_htf_row(t0 + 3 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long", ovb_state_k20="NORMAL", ovb_s2_k20=True, ovb_s3_k20=True),
        ]),
    }
    res = simulate_candidate_e(
        htf, bars, funding,
        EPolicyConfig(name="h4_l6", overlay_b="staged_k20"),
        window_start_ms=t0, window_end_ms=t_end,
    )
    tr = res["trades"]
    assert "ovB_stage1_short_cover" in set(tr["exit_reason"])
    assert "blocked_already_open" in set(res["skipped"]["reason"])
    assert "blocked_already_open" in set(res["audit_log"]["reason"])

    longs = tr[tr["side"] == "long"]
    assert len(longs) == 2  # Stage 1 (1/3) + Stage 3 (2/3) — Stage 2 NOT swallowed ahead of Stage 3!
    assert longs["campaign_id"].nunique() == 1
    assert longs.iloc[0]["notional"] == pytest.approx(50_000.0 / 3.0, abs=50.0)
    assert longs.iloc[1]["notional"] == pytest.approx(2.0 * 50_000.0 / 3.0, abs=100.0)
    assert tr["net_pnl"].sum() == pytest.approx(res["summary"]["terminal_equity"] - 100_000.0, abs=1e-6)


def test_m6_schema_validation_and_ova_unavailable_fail_closed() -> None:
    t0 = _ts(2022, 12, 1, 0, 0)
    t_end = t0 + 2 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10
    bars = _btc_bars(t0, n_bars, 20_000.0)
    funding = {"BTCUSDT": _make_funding(t0, 10, 0.0)}

    # Missing required overlay columns raise ValueError
    minimal_htf = {
        "BTCUSDT": _make_htf_df([_make_htf_row(t0, base_dir="long")]).drop(columns=["ovA_available"]),
    }
    with pytest.raises(ValueError, match="missing required columns"):
        simulate_candidate_e(minimal_htf, bars, funding, EPolicyConfig(name="miss_ova", overlay_a="gate"), window_start_ms=t0, window_end_ms=t_end)

    minimal_b = {
        "BTCUSDT": _make_htf_df([_make_htf_row(t0, base_dir="long")]).drop(columns=["ovB_stage2_trigger_k20"]),
    }
    with pytest.raises(ValueError, match="missing required columns"):
        simulate_candidate_e(minimal_b, bars, funding, EPolicyConfig(name="miss_ovb", overlay_b="staged_k20"), window_start_ms=t0, window_end_ms=t_end)

    minimal_d = {
        "BTCUSDT": _make_htf_df([_make_htf_row(t0, base_dir="long")]).drop(columns=["ovD_bull_flip_2bar"]),
    }
    with pytest.raises(ValueError, match="missing required columns"):
        simulate_candidate_e(minimal_d, bars, funding, EPolicyConfig(name="miss_ovd", overlay_d="runner30"), window_start_ms=t0, window_end_ms=t_end)

    # ovA_available == False fails closed
    htf_unavail = {
        "BTCUSDT": _make_htf_df([_make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long", ova_available=False)]),
    }
    res_gate = simulate_candidate_e(htf_unavail, bars, funding, EPolicyConfig(name="a_gate_unavail", overlay_a="gate"), window_start_ms=t0, window_end_ms=t_end)
    assert res_gate["trades"].empty
    assert "blocked_overlay_unavailable" in set(res_gate["skipped"]["reason"])
    assert res_gate["summary"]["overlay_activations"] == 1

    res_hair = simulate_candidate_e(htf_unavail, bars, funding, EPolicyConfig(name="a_hair_unavail", overlay_a="haircut"), window_start_ms=t0, window_end_ms=t_end)
    assert res_hair["trades"].iloc[0]["notional"] == pytest.approx(25_000.0, abs=1e-4)
    assert res_hair["summary"]["overlay_activations"] == 1


def test_m5_overlay_activations_streak_and_episode_dedup() -> None:
    t0 = _ts(2022, 12, 5, 0, 0)
    t_end = t0 + 4 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10
    bars = _btc_bars(t0, n_bars, 20_000.0)
    funding = {"BTCUSDT": _make_funding(t0, 20, 0.0)}

    # 3 consecutive bars blocked by Overlay A gate => MUST count as 1 activation, not 3!
    htf_a_streak = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0 + i * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long", ova_long=True)
            for i in range(3)
        ]),
    }
    res_a = simulate_candidate_e(htf_a_streak, bars, funding, EPolicyConfig(name="a_streak", overlay_a="gate"), window_start_ms=t0, window_end_ms=t_end)
    assert res_a["summary"]["overlay_activations"] == 1

    # 3 consecutive bars blocked by Overlay B CASCADE lock => MUST count as 1 episode!
    htf_b_ep = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0 + i * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long", ovb_state_k20="CASCADE", ovb_block_k20=True)
            for i in range(3)
        ]),
    }
    res_b = simulate_candidate_e(htf_b_ep, bars, funding, EPolicyConfig(name="b_ep", overlay_b="lock_k20"), window_start_ms=t0, window_end_ms=t_end)
    assert res_b["summary"]["overlay_activations"] == 1


def test_m8_spot_fallback_funding_mark() -> None:
    t0 = _ts(2022, 6, 22, 12, 0)
    t_slot = _ts(2022, 6, 23, 8, 0)  # excluded perp day slot
    t_end = _ts(2022, 6, 24, 12, 0)
    n_bars = (t_end - t0) // STEP_MS + 10

    # Drop ALL perp bars around t_slot (2022-06-23), keep spot intact!
    perp_drops = set(range(t_slot - 2 * 3_600_000, t_slot + 2 * 3_600_000, STEP_MS))
    bars = {
        ("BTCUSDT", "spot"): _make_bars_5m(t0, n_bars, 20_000.0),
        ("BTCUSDT", "perp"): _make_bars_5m(t0, n_bars, 20_000.0, drop_ms=perp_drops),
    }
    funding = {"BTCUSDT": _make_funding(t0, 12, rate=0.001)}
    htf = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="short"),
        ]),
    }
    res = simulate_candidate_e(htf, bars, funding, EPolicyConfig(name="m8_spot_fb"), window_start_ms=t0, window_end_ms=t_end)
    assert res["summary"]["total_missing_funding_marks"] == 0
    assert res["summary"]["total_missing_funding_slots"] == 0
    assert res["summary"]["n_spot_fallback_funding_marks"] == 1
    assert res["trades"].iloc[0]["n_spot_fallback_funding_marks"] == 1
    assert res["summary"]["total_funding_usd"] > 0.0
    assert res["trades"]["net_pnl"].sum() == pytest.approx(res["summary"]["terminal_equity"] - 100_000.0, abs=1e-6)


def test_l2_same_bar_tp1_be_ambiguity() -> None:
    t0 = _ts(2023, 1, 5, 0, 0)
    t_enter = t0 + TWELVE_H_MS + STEP_MS
    t_wild = t_enter + 5 * STEP_MS
    t_end = t0 + 2 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10

    # Long enters 20_000, tp1(2.0R)=22_000, be_px=20_040.
    # Wild bar shoots to 22_500 (> TP1) AND dips to 19_900 (<= BE) on the SAME 5m bar!
    overrides = {t_wild: (20_500.0, 22_500.0, 19_900.0, 21_000.0)}
    bars = _btc_bars(t0, n_bars, 20_000.0, overrides)
    htf = {"BTCUSDT": _make_htf_df([_make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long")])}

    res = simulate_candidate_e(
        htf, bars, {"BTCUSDT": _make_funding(t0, 10, 0.0)},
        EPolicyConfig(name="l2_ambig", overlay_d="tp20_be"),
        window_start_ms=t0, window_end_ms=t_end,
    )
    tr = res["trades"]
    assert len(tr) == 2
    assert tr.iloc[0]["exit_reason"] == "tp1_partial"
    assert tr.iloc[1]["exit_reason"] == "be_stop_same_bar_ambiguous"
    assert tr.iloc[1]["exit_ms"] == t_wild + STEP_MS
    assert res["summary"]["n_be_stops"] == 1
    assert tr["net_pnl"].sum() == pytest.approx(res["summary"]["terminal_equity"] - 100_000.0, abs=1e-6)


def test_l4_delayed_c2_cooldown_and_delayed_c1_lifo() -> None:
    t0 = _ts(2023, 2, 1, 0, 0)
    t_enter = t0 + TWELVE_H_MS + STEP_MS
    t_trig = t_enter + TWELVE_H_MS + HALF_HOUR_MS  # missing bar -> delayed by 10m!

    drops = {t_trig, t_trig + STEP_MS}
    funding = {"BTCUSDT": _make_funding(t0, 20, 0.0)}
    # Next 12H bars after delayed C2 exit MUST stay blocked by ovc_reset_lock (even > 24h later AND after "neutral" flicker!)
    # until base_dir flips to the true opposite side ("short") and later re-establishes "long"!
    t_end = t0 + 6 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10
    bars = _btc_bars(t0, n_bars, 20_000.0, drop_ms=drops)
    htf_c2 = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long"),
            _make_htf_row(t0 + 2 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long"),     # blocked
            _make_htf_row(t0 + 4 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long"),     # >24h later, STILL blocked!
            _make_htf_row(t0 + 5 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="neutral"),  # neutral flicker MUST NOT unlock!
            _make_htf_row(t0 + 6 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long"),     # STILL blocked!
            _make_htf_row(t0 + 7 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="short"),    # true opposite flip -> UNLOCKS!
            _make_htf_row(t0 + 8 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long"),     # allowed!
        ]),
    }
    ovc = {
        "BTCUSDT": _make_ovc_df([_trig(t_trig, "short", True, False, flow_group="short")]),
    }
    res_c2 = simulate_candidate_e(
        htf_c2, bars, funding,
        EPolicyConfig(name="l4_c2", arm="long_spot", overlay_c="exit_twoplus"),
        overlay_c_triggers=ovc, window_start_ms=t0, window_end_ms=t_end,
    )
    assert res_c2["trades"].iloc[0]["status"] == "delayed_exit_missing_data"
    assert res_c2["trades"].iloc[0]["exit_reason"] == "overlay_c_exit"
    assert res_c2["trades"].iloc[0]["exit_ms"] == t_trig + 2 * STEP_MS
    assert (res_c2["skipped"]["reason"] == "blocked_ovc_regime_reset").sum() == 3
    assert len(res_c2["trades"]) == 2
    assert res_c2["trades"].iloc[1]["entry_ms"] == t0 + 9 * TWELVE_H_MS + STEP_MS
    assert res_c2["summary"]["overlay_activations"] == 1

    # Delayed C1 partial_1 on 2-tranche staged campaign trims LIFO (Stage 2 at 20_500 first!)
    t_s2_exec = t0 + 2 * TWELVE_H_MS + STEP_MS
    t_trig_c1 = t0 + 3 * TWELVE_H_MS + HALF_HOUR_MS
    drops_c1 = {t_trig_c1, t_trig_c1 + STEP_MS}
    overrides_c1, htf_c1 = _lifo_fixture(t0, t_end, t_s2_exec, t_trig_c1)
    bars_c1 = _btc_bars(t0, n_bars, 20_000.0, overrides_c1, drop_ms=drops_c1)
    ovc_c1 = {
        "BTCUSDT": _make_ovc_df([_trig(t_trig_c1, "short", True, False, flow_group="short")]),
    }
    res_c1 = simulate_candidate_e(
        htf_c1, bars_c1, funding,
        EPolicyConfig(name="l4_c1", overlay_b="staged_k20", overlay_c="tighten_twoplus"),
        overlay_c_triggers=ovc_c1, window_start_ms=t0, window_end_ms=t_end,
    )
    p1 = res_c1["trades"][res_c1["trades"]["exit_reason"] == "overlay_c_partial_1"]
    assert len(p1) >= 1
    assert p1.iloc[0]["status"] == "delayed_exit_missing_data"
    assert p1.iloc[0]["entry_open"] == 20_500.0  # Stage 2 trimmed first!
    assert res_c1["trades"]["net_pnl"].sum() == pytest.approx(res_c1["summary"]["terminal_equity"] - 100_000.0, abs=1e-6)


def test_m7_per_campaign_placebo_match_ratio_slps_and_combo_ab() -> None:
    t0 = _ts(2023, 3, 1, 0, 0)
    n_htf = 24
    t_end = t0 + (n_htf // 2 + 2) * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 20
    bars = _btc_bars(t0, n_bars, 20_000.0)
    funding = {"BTCUSDT": _make_funding(t0, 60, 0.0)}

    # Build 2 distinct long campaigns (~4 days each)
    rows = []
    for i in range(n_htf):
        op = t0 + i * TWELVE_H_MS
        if i in (0, 1, 2, 3, 4, 5, 6, 7):
            d = "long"
        elif i == 8:
            d = "short"  # closes camp 1, opens short
        elif i == 9:
            d = "neutral"
        elif i in (12, 13, 14, 15, 16, 17, 18, 19):
            d = "long"
        else:
            d = "neutral"
        rows.append(_make_htf_row(op, close=20_000.0, atr_14=400.0, base_dir=d))
    htf = {"BTCUSDT": _make_htf_df(rows)}

    # Target: 2 campaigns with partial_1, 1 campaign with partial_2
    target_df = pd.DataFrame([
        {"symbol": "BTCUSDT", "side": "long", "campaign_id": 1, "exit_ms": t0 + 2 * DAY_MS, "exit_reason": "overlay_c_partial_1"},
        {"symbol": "BTCUSDT", "side": "long", "campaign_id": 1, "exit_ms": t0 + 3 * DAY_MS + HALF_HOUR_MS, "exit_reason": "overlay_c_partial_2"},
        {"symbol": "BTCUSDT", "side": "long", "campaign_id": 2, "exit_ms": t0 + 8 * DAY_MS, "exit_reason": "overlay_c_partial_1"},
    ])

    for cfg in (
        EPolicyConfig(name="slps_base"),
        EPolicyConfig(name="combo_ab", overlay_a="haircut", overlay_b="lock_k20"),
    ):
        res_p = simulate_overlay_c_random_placebo(
            htf, bars, funding, cfg, target_df, mode="tighten", seed=42, window_start_ms=t0, window_end_ms=t_end,
        )
        diag = res_p["summary"]["placebo_match_diagnostics"]
        assert diag["total_target"] == 3
        assert diag["achieved_ratio"] >= 0.90
        assert res_p["trades"]["net_pnl"].sum() == pytest.approx(res_p["summary"]["terminal_equity"] - 100_000.0, abs=1e-6)


def _make_bars_5m_vec(start_ms: int, n_bars: int, prices: np.ndarray) -> pd.DataFrame:
    ev = start_ms + np.arange(n_bars, dtype=np.int64) * STEP_MS
    p = np.asarray(prices, dtype=np.float64)
    df = pd.DataFrame({
        "end_ms": ev + STEP_MS,
        "open": p,
        "high": p,
        "low": p,
        "close": p,
        "volume": np.full(n_bars, 10.0, dtype=np.float64),
        "taker_buy": np.full(n_bars, 5.0, dtype=np.float64),
    }, index=pd.Index(ev, dtype="int64", name="event_ms"))
    return df


def _probe_overlay_c(htf_map, bars, funding, ovc_map, t0: int, t_end: int, prefix: str = ""):
    """Run each Overlay C config against its base stack and placebo; yield (label, overlay result, placebo diagnostics)."""
    configs = [
        ("C1__slps", EPolicyConfig(name="C1__slps", overlay_c="tighten_twoplus"), EPolicyConfig(name="base_slps"), "tighten"),
        ("C2__slps", EPolicyConfig(name="C2__slps", overlay_c="exit_twoplus"), EPolicyConfig(name="base_slps"), "exit"),
        ("C3__slps", EPolicyConfig(name="C3__slps", overlay_c="exit_flowcross"), EPolicyConfig(name="base_slps"), "flowcross"),
        ("C1__long_spot", EPolicyConfig(name="C1__long_spot", arm="long_spot", overlay_c="tighten_twoplus"), EPolicyConfig(name="base_spot", arm="long_spot"), "tighten"),
        ("ABC__slps", EPolicyConfig(name="ABC__slps", overlay_a="haircut", overlay_b="lock_k20", overlay_c="tighten_twoplus"), EPolicyConfig(name="AB__slps", overlay_a="haircut", overlay_b="lock_k20"), "tighten"),
    ]

    for label, ovc_cfg, base_cfg, mode in configs:
        res_base = simulate_candidate_e(htf_map, bars, funding, base_cfg, window_start_ms=t0, window_end_ms=t_end)
        res_ovc = simulate_candidate_e(htf_map, bars, funding, ovc_cfg, overlay_c_triggers=ovc_map, window_start_ms=t0, window_end_ms=t_end)
        assert res_ovc["summary"]["n_base_campaigns"] <= res_base["summary"]["n_base_campaigns"], (
            f"{prefix}{label}: added entry turnover! {res_ovc['summary']['n_base_campaigns']} > {res_base['summary']['n_base_campaigns']}"
        )
        res_placebo = simulate_overlay_c_random_placebo(
            htf_map, bars, funding, base_cfg, res_ovc["trades"],
            mode=mode, seed=42, window_start_ms=t0, window_end_ms=t_end,  # type: ignore[arg-type]
        )
        diag = res_placebo["summary"]["placebo_match_diagnostics"]
        assert diag["achieved_ratio"] >= 0.90, f"{prefix}{label}: achieved_ratio={diag['achieved_ratio']:.3f} < 0.90 ({diag})"
        yield label, res_ovc, diag


def test_v12_realistic_rate_ovc_probe_and_two_pass_placebo() -> None:
    """Realistic 200-day probe with high-density opposing triggers (~350 total across BTC+ETH).

    Asserts for ALL 5 Overlay C configs (C1__slps, C2__slps, C3__slps, C1__long_spot, ABC__slps):
      1. n_base_campaigns(ovC) <= n_base_campaigns(base_stack) (ZERO added entry turnover!).
      2. simulate_overlay_c_random_placebo achieves achieved_ratio >= 0.90.
    """
    t0 = _ts(2023, 1, 1, 0, 0)
    n_days = 200
    n_htf = n_days * 2
    t_end = t0 + n_days * DAY_MS
    n_bars = n_days * 288 + 10

    # Smooth regime waves (each wave ~14-20 days) with gentle drift so 1.25 ATR tighten can also stop out
    rng = np.random.default_rng(123)
    htf_map: dict[str, pd.DataFrame] = {}
    bars: dict[tuple[str, str], pd.DataFrame] = {}
    funding: dict[str, pd.DataFrame] = {}
    ovc_map: dict[str, pd.DataFrame] = {}

    for sym, base_px, atr in (("BTCUSDT", 25_000.0, 500.0), ("ETHUSDT", 1_800.0, 40.0)):
        px_5m = np.full(n_bars, base_px, dtype=np.float64)
        rows = []
        trigs = []
        for i in range(n_htf):
            op = t0 + i * TWELVE_H_MS
            cycle = i % 40
            if cycle < 16:
                d = "long"
                drift = (cycle * 0.12 - 0.5) * atr
            elif cycle < 20:
                d = "neutral"
                drift = 0.0
            elif cycle < 36:
                d = "short"
                drift = (0.5 - (cycle - 20) * 0.12) * atr
            else:
                d = "neutral"
                drift = 0.0
            bar_px = base_px + drift
            # Update 5m slice for this 12H bar
            b_lo = i * 144
            b_hi = min(n_bars, b_lo + 144)
            px_5m[b_lo:b_hi] = bar_px
            rows.append(_make_htf_row(
                op,
                close=bar_px,
                atr_14=atr,
                sigma_hat=0.35,
                base_dir=d,
                ova_available=True,
                ova_long=(cycle == 0),
                ovb_state_k20="CASCADE" if cycle == 20 else "NORMAL",
                ovb_block_k20=(cycle == 20),
            ))
            # Realistic high-frequency opposing triggers (~180 per symbol over 200 days)
            if i % 2 == 0:
                avail = op + 3 * 3_600_000 + STEP_MS
                if avail < t_end:
                    opp_dir = "short" if d == "long" else ("long" if d == "short" else ("short" if rng.random() < 0.5 else "long"))
                    is_fc = (i % 6 == 0)
                    trigs.append(_trig(avail, opp_dir, True, is_fc))
        htf_map[sym] = _make_htf_df(rows)
        bars[(sym, "spot")] = _make_bars_5m_vec(t0, n_bars, px_5m)
        bars[(sym, "perp")] = _make_bars_5m_vec(t0, n_bars, px_5m)
        funding[sym] = _make_funding(t0, n_days * 3 + 5, rate=0.0001)
        ovc_map[sym] = _make_ovc_df(trigs)

    for label, res_ovc, diag in _probe_overlay_c(htf_map, bars, funding, ovc_map, t0, t_end):
        assert diag["total_target"] > 0, f"{label}: expected nonzero target triggers"
        assert res_ovc["trades"]["net_pnl"].sum() == pytest.approx(res_ovc["summary"]["terminal_equity"] - 100_000.0, abs=1e-5)


def test_v12_d5_runner30_strict_per_asset_cap_with_hedge() -> None:
    t0 = _ts(2023, 5, 1, 0, 0)
    t_b1 = t0 + TWELVE_H_MS
    t_b2 = t0 + 2 * TWELVE_H_MS
    t_end = t0 + 3 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10

    # Short enters at 20_000 ($50k = 50% cap). Drops to 17_500 (+2.5R) at t_b1.
    # At t_b2, base_dir flips long => closes 70%, keeps 30% hedge runner (~$15k notional),
    # AND opens fresh spot long on BTCUSDT => MUST be capped so spot + hedge <= 50% of equity!
    t_b2_exec = t_b2 + TWELVE_H_MS + STEP_MS
    px = np.full(n_bars, 20_000.0, dtype=np.float64)
    for i in range(n_bars):
        ev = t0 + i * STEP_MS
        if ev >= t_b2_exec:
            px[i] = 18_500.0
        elif ev >= t0 + TWELVE_H_MS + 20 * STEP_MS:
            px[i] = 18_000.0
    bars = _btc_bars(t0, n_bars, px, make=_make_bars_5m_vec)
    htf = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="short"),
            _make_htf_row(t_b1, close=17_500.0, atr_14=400.0, base_dir="short"),
            _make_htf_row(t_b2, close=18_500.0, atr_14=400.0, base_dir="long"),
        ]),
    }
    res = simulate_candidate_e(
        htf, bars, {"BTCUSDT": _make_funding(t0, 20, 0.0)},
        EPolicyConfig(name="d5_cap", overlay_d="runner30", per_asset_cap=0.50),
        window_start_ms=t0, window_end_ms=t_end,
    )
    tr = res["trades"]
    hedge_row = tr[tr["sleeve"] == "hedge"].iloc[0]
    spot_long_row = tr[(tr["sleeve"] == "base") & (tr["side"] == "long")].iloc[0]
    # Equity at t_b2_exec is ~$102.6k => 50% cap = ~$51.3k. Combined hedge (~$13.9k MTM) + new spot long MUST <= 50% cap!
    eq_at_flip = res["equity_daily_utc"]["equity"].max()
    assert hedge_row["qty"] * 18_500.0 + spot_long_row["notional"] <= 0.50 * eq_at_flip * 1.005
    assert spot_long_row["notional"] < 0.45 * eq_at_flip  # strictly reduced below standalone 50% cap!
    assert tr["net_pnl"].sum() == pytest.approx(res["summary"]["terminal_equity"] - 100_000.0, abs=1e-5)


def test_v12_matched_random_longest_hold_first_diagnostics() -> None:
    t0 = _ts(2023, 6, 1, 0, 0)
    n_htf = 40  # 20 days
    t_end = t0 + 22 * DAY_MS
    n_bars = 22 * 288 + 20
    px = np.full(n_bars, 20_000.0, dtype=np.float64)
    bars = _btc_bars(t0, n_bars, px, make=_make_bars_5m_vec)
    funding = {"BTCUSDT": _make_funding(t0, 80, 0.0)}
    rows = [
        _make_htf_row(t0 + i * TWELVE_H_MS, close=20_000.0, atr_14=400.0, sigma_hat=0.30 + 0.05 * (i % 3), base_dir="neutral")
        for i in range(n_htf)
    ]
    htf = {"BTCUSDT": _make_htf_df(rows)}

    # 1 long hold (8 days) + 3 short holds (1 day each)
    base_trades = pd.DataFrame([
        {"symbol": "BTCUSDT", "side": "long", "sleeve": "base", "campaign_id": 1, "tranche_id": 1, "entry_ms": t0 + DAY_MS + STEP_MS, "exit_ms": t0 + 2 * DAY_MS + STEP_MS},
        {"symbol": "BTCUSDT", "side": "long", "sleeve": "base", "campaign_id": 2, "tranche_id": 2, "entry_ms": t0 + 3 * DAY_MS + STEP_MS, "exit_ms": t0 + 4 * DAY_MS + STEP_MS},
        {"symbol": "BTCUSDT", "side": "short", "sleeve": "base", "campaign_id": 3, "tranche_id": 3, "entry_ms": t0 + 5 * DAY_MS + STEP_MS, "exit_ms": t0 + 6 * DAY_MS + STEP_MS},
        {"symbol": "BTCUSDT", "side": "long", "sleeve": "base", "campaign_id": 4, "tranche_id": 4, "entry_ms": t0 + 7 * DAY_MS + STEP_MS, "exit_ms": t0 + 15 * DAY_MS + STEP_MS},
    ])
    res_r = simulate_matched_random_htf(htf, bars, funding, base_trades, seed=42, window_start_ms=t0, window_end_ms=t_end)
    diag = res_r["summary"]["random_match_diagnostics"]
    assert diag["target_campaigns"] == 4
    assert diag["drawn_campaigns"] == 4
    assert diag["drawn_ratio"] == 1.0
    assert diag["per_symbol"]["BTCUSDT"] == {"target": 4, "drawn": 4, "ratio": 1.0}


def test_v13_c1_partial_soft_stop_locks_ovc_reset() -> None:
    t0 = _ts(2023, 7, 1, 0, 0)
    t_enter = t0 + TWELVE_H_MS + STEP_MS
    t_trig = t_enter + TWELVE_H_MS + HALF_HOUR_MS  # >= 12H hold -> C1 partial_1 + tighten 1.25 ATR
    t_end = t0 + 7 * DAY_MS
    n_bars = (t_end - t0) // STEP_MS + 10
    px = np.full(n_bars, 20_000.0, dtype=np.float64)
    bars = _btc_bars(t0, n_bars, px, make=_make_bars_5m_vec)
    funding = {"BTCUSDT": _make_funding(t0, 30, 0.0)}

    # Tightened soft_stop = 20_000 - 1.25 * 400 = 19_500.
    # b2 closes at 19_400 -> soft_stop exits remaining 50% of C1-partialled campaign -> MUST set ovc_reset_lock!
    # Even after > 24h, breakout above peak (20_200), and neutral flicker, re-entry MUST stay blocked until "short"!
    htf = {
        "BTCUSDT": _make_htf_df([
            _make_htf_row(t0, close=20_000.0, atr_14=400.0, base_dir="long"),
            _make_htf_row(t0 + 1 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="long"),
            _make_htf_row(t0 + 2 * TWELVE_H_MS, close=19_400.0, atr_14=400.0, base_dir="long"),     # tightened soft_stop!
            _make_htf_row(t0 + 5 * TWELVE_H_MS, close=20_200.0, atr_14=400.0, base_dir="long"),     # >24h + breakout -> STILL blocked by ovc_reset_lock!
            _make_htf_row(t0 + 6 * TWELVE_H_MS, close=20_000.0, atr_14=400.0, base_dir="neutral"),  # neutral -> STILL blocked!
            _make_htf_row(t0 + 7 * TWELVE_H_MS, close=20_200.0, atr_14=400.0, base_dir="long"),     # STILL blocked!
            _make_htf_row(t0 + 8 * TWELVE_H_MS, close=19_800.0, atr_14=400.0, base_dir="short"),    # true opposite flip -> UNLOCKS!
            _make_htf_row(t0 + 9 * TWELVE_H_MS, close=20_200.0, atr_14=400.0, base_dir="long"),     # allowed!
        ]),
    }
    ovc = {
        "BTCUSDT": _make_ovc_df([_trig(t_trig, "short", True, False, flow_group="short")]),
    }
    res = simulate_candidate_e(
        htf, bars, funding,
        EPolicyConfig(name="v13_c1_soft_stop_lock", arm="long_spot", overlay_c="tighten_twoplus"),
        overlay_c_triggers=ovc, window_start_ms=t0, window_end_ms=t_end,
    )
    assert res["summary"]["n_base_campaigns"] == 2
    # Blocked on: (1) soft_stop bar b2 itself, (2) b5 (>24h + breakout), (3) b7 (after neutral flicker)
    assert (res["skipped"]["reason"] == "blocked_ovc_regime_reset").sum() == 3
    assert res["trades"][res["trades"]["exit_reason"] == "soft_stop"]["campaign_id"].iloc[0] == 1
    assert res["trades"]["campaign_id"].max() == 2
    assert res["trades"]["entry_ms"].max() == t0 + 10 * TWELVE_H_MS + STEP_MS


@pytest.mark.parametrize("price_seed", [7, 19])
def test_v13_noisy_price_realistic_trigger_probe(price_seed: int) -> None:
    """Noisy 200-day geometric random walk with mid-trend neutral flicker and ~2% two_plus / ~0.4% flow_cross 30m density."""
    rng = np.random.default_rng(price_seed)
    t0 = _ts(2023, 1, 1, 0, 0)
    n_days = 200
    n_htf = n_days * 2
    t_end = t0 + n_days * DAY_MS
    n_bars = n_days * 288 + 10

    htf_map: dict[str, pd.DataFrame] = {}
    bars: dict[tuple[str, str], pd.DataFrame] = {}
    funding: dict[str, pd.DataFrame] = {}
    ovc_map: dict[str, pd.DataFrame] = {}

    for sym, start_px in (("BTCUSDT", 25_000.0), ("ETHUSDT", 1_800.0)):
        # Noisy 12H closes driving EMA_fast/EMA_slow regime waves + realistic neutral flicker
        log_rets_12h = np.empty(n_htf, dtype=np.float64)
        for i in range(n_htf):
            # Slow alternating drift (~30-day waves) + noisy 12H volatility
            regime_drift = 0.008 if ((i // 60) % 2 == 0) else -0.008
            log_rets_12h[i] = regime_drift + rng.normal(0.0, 0.022)
        closes_12h = start_px * np.exp(np.cumsum(log_rets_12h))
        ema_fast = pd.Series(closes_12h).ewm(span=20, adjust=False).mean().to_numpy()
        ema_slow = pd.Series(closes_12h).ewm(span=60, adjust=False).mean().to_numpy()

        px_5m = np.empty(n_bars, dtype=np.float64)
        px_5m[:] = closes_12h[-1]
        rows = []
        trigs = []
        for i in range(n_htf):
            op = t0 + i * TWELVE_H_MS
            c = float(closes_12h[i])
            atr = max(c * 0.025, 1e-3)
            if ema_fast[i] > ema_slow[i] and c > ema_slow[i]:
                d = "long"
            elif ema_fast[i] < ema_slow[i] and c < ema_slow[i]:
                d = "short"
            else:
                d = "neutral"
            # Inject occasional mid-trend neutral flicker to stress-test strict ovc_reset_lock!
            if d in ("long", "short") and (i % 9 == 4):
                d = "neutral"
            b_lo = i * 144
            b_hi = min(n_bars, b_lo + 144)
            px_5m[b_lo:b_hi] = c
            rows.append(_make_htf_row(
                op, close=c, atr_14=atr, sigma_hat=0.35, base_dir=d,
                ova_available=True, ova_long=(i % 17 == 0), ova_short=(i % 19 == 0),
                ovb_state_k20="CASCADE" if (i % 60 in (30, 31, 32)) else "NORMAL",
                ovb_block_k20=(i % 60 in (30, 31, 32)),
            ))

        # Realistic 30m events_v2 density: ~2% two_plus, ~0.4% flow_cross across 200*48 = 9,600 slots
        n_30m = n_days * 48
        p_vals = rng.random(n_30m)
        for s_idx in np.flatnonzero(p_vals < 0.02):
            avail = t0 + int(s_idx) * HALF_HOUR_MS + HALF_HOUR_MS + STEP_MS
            if avail >= t_end:
                continue
            opp_dir = "long" if rng.random() < 0.5 else "short"
            is_fc = bool(p_vals[s_idx] < 0.004)
            trigs.append(_trig(avail, opp_dir, True, is_fc))

        htf_map[sym] = _make_htf_df(rows)
        bars[(sym, "spot")] = _make_bars_5m_vec(t0, n_bars, px_5m)
        bars[(sym, "perp")] = _make_bars_5m_vec(t0, n_bars, px_5m)
        funding[sym] = _make_funding(t0, n_days * 3 + 5, rate=0.0001)
        ovc_map[sym] = _make_ovc_df(trigs) if trigs else pd.DataFrame(columns=["open_ms", "end_ms", "direction", "votes", "two_plus", "flow_group", "positioning", "cross", "is_two_plus", "is_flow_cross"])

    for _, _, diag in _probe_overlay_c(htf_map, bars, funding, ovc_map, t0, t_end, prefix=f"seed={price_seed} "):
        for req_k in (
            "target_counts", "achieved_counts", "target_counts_1", "achieved_counts_1",
            "target_counts_2", "achieved_counts_2", "total_target", "total_matched",
            "total_achieved", "overshoot", "achieved_ratio", "iterations",
        ):
            assert req_k in diag
