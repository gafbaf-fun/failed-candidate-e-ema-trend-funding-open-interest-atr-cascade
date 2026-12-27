"""Offline synthetic tests for Candidate D v2 causal signals, publishing, and replay."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_bot.d_archive import SYMBOLS, commit
from ml_bot.d_funding import parse_funding
from ml_bot.d_v2_signals import (
    EDGE_V2,
    FUNDING_MAX_AGE_MS,
    STEP,
    WARMUP_SLOTS,
    _window_merge,
    build_v2,
    classify_v2_bar,
    events_v2,
    main,
    publish_v2,
    replay_v2,
    v2_features,
    validate_v2,
)

BASE_MS = int(datetime(2023, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)


def _make_raw_frame(n: int = 3200, *, base_ms: int = BASE_MS) -> pd.DataFrame:
    index = pd.Index([base_ms + i * STEP for i in range(n)], dtype="int64", name="open_ms")
    i = np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "high": 102.0 + 0.05 * i + (i % 5),
            "low": 98.0 + 0.05 * i - (i % 3),
            "close": 100.0 + 0.05 * i + 0.1 * ((i % 7) - 3),
            "volume": 20.0 + (i % 11),
            "delta": ((i % 9) - 4) * 1.5,
            "spot_volume": 30.0 + (i % 7),
            "spot_delta": ((i % 7) - 3) * 2.0,
            "oi": 1000.0 + 0.5 * i + (i % 13),
        },
        index=index,
    )


def _make_funding_df(slots_and_rates: list[tuple[int, float]]) -> pd.DataFrame:
    rows = [
        {"slot_ms": int(slot), "event_ms": int(slot) + 123, "rate": float(rate)}
        for slot, rate in slots_and_rates
    ]
    df = pd.DataFrame(rows).set_index("slot_ms")
    df.index = df.index.astype("int64")
    df.index.name = "slot_ms"
    return df


def _sample_v2_row(**overrides) -> dict:
    base = {
        "high": 108.0,
        "low": 102.0,
        "close": 105.0,
        "prior_high": 110.0,
        "prior_low": 100.0,
        "spot_flow": 0.05,
        "perp_flow": 0.05,
        "q_flow_75": 0.30,
        "q_sell_75": 0.50,
        "volume4": 10.0,
        "q_volume_75": 20.0,
        "move4": 0.001,
        "q_move_75": 0.02,
        "q_med_50": 0.005,
        "oi4": 0.001,
        "q_oi_75": 0.01,
        "range_mid": 105.0,
        "htf_sma": 104.0,
        "prior_funding_rate": -0.0001,
    }
    base.update(overrides)
    return base


def _zip_funding_csv(rows: list[tuple[int, int, float]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        lines = ["calc_time,funding_interval_hours,last_funding_rate"]
        for calc_ms, interval_h, rate in rows:
            lines.append(f"{calc_ms},{interval_h},{rate}")
        zf.writestr("funding.csv", "\n".join(lines) + "\n")
    return buf.getvalue()


def _zip_30m_reference(bars_5m: list[dict]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        lines = []
        for slot_idx in range(48):
            chunk = bars_5m[slot_idx * 6 : (slot_idx + 1) * 6]
            stamp = chunk[0]["event_ms"]
            o = chunk[0]["open"]
            h = max(r["high"] for r in chunk)
            l = min(r["low"] for r in chunk)
            c = chunk[-1]["close"]
            v = sum(r["volume"] for r in chunk)
            tb = sum(r["taker_buy"] for r in chunk)
            lines.append(f"{stamp},{o},{h},{l},{c},{v},0,0,0,{tb},0,0")
        zf.writestr("ref.csv", "\n".join(lines) + "\n")
    return buf.getvalue()


def _commit_synthetic_day(
    root: Path,
    symbol: str,
    day: date,
    day_idx: int,
    receipt: int,
    *,
    spot_taker_ratio: float = 0.5,
    perp_taker_ratio: float = 0.5,
    volume_mult: float = 1.0,
    low_dip: bool = False,
) -> None:
    day_ms = int(datetime.combine(day, datetime.min.time(), UTC).timestamp() * 1000)
    base_price = 100.0 + 0.1 * (day_idx % 7)

    for kind in ("spot", "perp"):
        taker_ratio = spot_taker_ratio if kind == "spot" else perp_taker_ratio
        rows_5m = []
        for bar_idx in range(288):
            t = day_ms + bar_idx * 300_000
            slot_in_day = bar_idx // 6
            low_p = base_price - 1.0
            high_p = base_price + 1.0
            close_p = base_price
            if kind == "perp" and low_dip and slot_in_day >= 10:
                low_p = base_price - 3.0
                close_p = base_price - 0.5
            vol = (10.0 + (bar_idx % 5)) * volume_mult
            rows_5m.append({
                "event_ms": t,
                "end_ms": t + 300_000,
                "open": base_price,
                "high": max(high_p, base_price),
                "low": min(low_p, base_price),
                "close": close_p,
                "volume": vol,
                "taker_buy": vol * taker_ratio,
            })
        folder = root / "binance" / symbol / kind / str(day)
        commit(folder, f"{symbol}-{kind}-{day}".encode(), rows_5m, receipt, symbol=symbol, venue="binance")
        ref_zip = _zip_30m_reference(rows_5m)
        commit(folder / "reference", ref_zip, [rows_5m[0]], receipt)

    oi_rows = [
        {
            "event_ms": day_ms + i * 300_000,
            "end_ms": day_ms + i * 300_000,
            "oi": 1000.0 + (i % 10),
        }
        for i in range(288)
    ]
    commit(
        root / "binance" / symbol / "metrics" / str(day),
        f"{symbol}-metrics-{day}".encode(),
        oi_rows,
        receipt,
        symbol=symbol,
        venue="binance",
    )


def _commit_month_funding(
    root: Path,
    symbol: str,
    month: str,
    receipt: int,
    rate_fn=None,
) -> None:
    year, mon = map(int, month.split("-"))
    start_dt = datetime(year, mon, 1, tzinfo=UTC)
    end_dt = datetime(year + (mon // 12), (mon % 12) + 1, 1, tzinfo=UTC)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)
    raw_rows = []
    slot = start_ms
    while slot < end_ms:
        rate = float(rate_fn(slot)) if rate_fn else -0.0001
        raw_rows.append((slot + 50, 8, rate))
        slot += 8 * 3_600_000
    payload = _zip_funding_csv(raw_rows)
    parsed = parse_funding(payload, month)
    folder = root / "binance" / symbol / "funding" / month
    commit(folder, payload, parsed, receipt, symbol=symbol, venue="binance")


def test_future_perturbation_leaves_past_bit_identical():
    n = 3000
    cut = 2920
    cut_ms = BASE_MS + cut * STEP

    frame = _make_raw_frame(n)
    peer = _make_raw_frame(n)
    peer["low"] = peer["low"] + 1.0
    peer["high"] = peer["high"] - 1.0

    funding_slots = [
        (BASE_MS + k * 8 * 3_600_000, -0.0002 if k % 2 == 0 else 0.0003)
        for k in range((n * STEP) // (8 * 3_600_000) + 1)
    ]
    funding = _make_funding_df(funding_slots)

    frame_pert = frame.copy(deep=True)
    peer_pert = peer.copy(deep=True)
    future_mask = frame_pert.index > cut_ms
    frame_pert.loc[future_mask, ["high", "low", "close", "volume", "delta", "spot_volume", "spot_delta", "oi"]] *= 9.0
    peer_pert.loc[future_mask, ["high", "low", "close", "volume", "delta", "spot_volume", "spot_delta", "oi"]] *= 7.0

    funding_pert = _make_funding_df([
        (slot, 0.999 if slot > cut_ms else rate)
        for slot, rate in funding_slots
    ])

    feat_orig = v2_features(frame, funding)
    feat_pert = v2_features(frame_pert, funding_pert)
    pd.testing.assert_frame_equal(
        feat_orig.iloc[: cut + 1],
        feat_pert.iloc[: cut + 1],
        check_exact=True,
    )

    peer_feat_orig = v2_features(peer, funding)
    peer_feat_pert = v2_features(peer_pert, funding_pert)
    ev_orig = pd.DataFrame(list(events_v2(feat_orig, peer_feat_orig)))
    ev_pert = pd.DataFrame(list(events_v2(feat_pert, peer_feat_pert)))
    pd.testing.assert_frame_equal(
        ev_orig.iloc[: cut + 1],
        ev_pert.iloc[: cut + 1],
        check_exact=True,
    )


def test_absorption_non_empty_and_mirrored_symmetry():
    peer = _sample_v2_row()

    # Bullish absorption: heavy selling absorbed near prior_low, close inside range
    bull_row = _sample_v2_row(
        low=100.0 * (1.0 + EDGE_V2),
        close=100.5,
        high=106.0,
        volume4=25.0,
        perp_flow=-0.6,
        move4=-0.005,
    )
    bull = classify_v2_bar(bull_row, peer, ["neutral"] * 4)
    assert bull["absorption"] == "long"
    assert bull["flow_group_raw"] == "long"
    assert bull["same_bar_votes"] == 1

    # Bearish absorption: exact mirror near prior_high
    bear_row = _sample_v2_row(
        high=110.0 * (1.0 - EDGE_V2),
        close=109.5,
        low=104.0,
        volume4=25.0,
        perp_flow=0.6,
        move4=0.005,
    )
    bear = classify_v2_bar(bear_row, peer, ["neutral"] * 4)
    assert bear["absorption"] == "short"
    assert bear["flow_group_raw"] == "short"
    assert bear["same_bar_votes"] == 1

    # Boundary failures: outside 0.5% edge or close not strictly inside -> neutral
    miss_edge = _sample_v2_row(
        low=100.0 * (1.0 + EDGE_V2 + 0.001),
        close=100.5,
        volume4=25.0,
        perp_flow=-0.6,
        move4=-0.005,
    )
    assert classify_v2_bar(miss_edge, peer, ["neutral"] * 4)["absorption"] == "neutral"

    miss_inside = _sample_v2_row(
        low=99.5,
        close=100.0,  # equal to prior_low -> not strictly inside
        volume4=25.0,
        perp_flow=-0.6,
        move4=-0.005,
    )
    assert classify_v2_bar(miss_inside, peer, ["neutral"] * 4)["absorption"] == "neutral"


def test_confirmation_window_merge_and_expiration():
    assert _window_merge(["long", "neutral"]) == "unavailable"
    assert _window_merge(["long", "neutral", "neutral", "unavailable"]) == "unavailable"
    assert _window_merge(["long", "neutral", "short", "neutral"]) == "conflicted"
    assert _window_merge(["conflicted", "neutral", "neutral", "neutral"]) == "conflicted"
    assert _window_merge(["neutral", "long", "neutral", "neutral"]) == "long"
    assert _window_merge(["neutral", "neutral", "neutral", "neutral"]) == "neutral"

    # Build 12 aligned bars: bars 0..3 warm up 4-bar window;
    # bar t=4 has flow="long", bar t+2=6 has cross="long", bar t+4=8 checks expiration.
    n = 12
    idx = pd.Index([BASE_MS + i * STEP for i in range(n)], dtype="int64")
    rows = [_sample_v2_row() for _ in range(n)]
    peers = [_sample_v2_row() for _ in range(n)]

    # t = 4: flow long
    rows[4]["spot_flow"] = 0.5
    rows[4]["perp_flow"] = -0.2
    # t + 2 = 6: cross long
    rows[6]["low"] = 99.0
    peers[6]["low"] = 100.5

    out = list(events_v2(pd.DataFrame(rows, index=idx), pd.DataFrame(peers, index=idx)))

    # First 3 bars (< confirm_window) are unavailable
    assert all(out[k]["direction"] == "unavailable" for k in range(3))

    # Bar t=4: flow active -> 1 vote long
    assert out[4]["flow_group"] == "long"
    assert out[4]["votes"] == 1
    assert out[4]["two_plus"] is False
    assert out[4]["event"] is True

    # Bar t+2=6: flow from t still active + cross at t+2 -> two_plus!
    assert out[6]["same_bar_votes"] == 1
    assert out[6]["flow_group"] == "long"
    assert out[6]["cross"] == "long"
    assert out[6]["direction"] == "long"
    assert out[6]["votes"] == 2
    assert out[6]["bucket"] == "pair"
    assert out[6]["two_plus"] is True
    assert out[6]["event"] is True

    # Bar t+3=7: both flow (from t=4) and cross (from t+2=6) still active
    assert out[7]["votes"] == 2
    assert out[7]["event"] is False
    assert out[7]["reason"] == "repeat"

    # Bar t+4=8: flow from bar t=4 expires cleanly; cross from t+2=6 remains
    assert out[8]["flow_group"] == "neutral"
    assert out[8]["cross"] == "long"
    assert out[8]["votes"] == 1
    assert out[8]["event"] is True

    # Bar t+6=10: cross expires cleanly -> neutral
    assert out[10]["cross"] == "neutral"
    assert out[10]["direction"] == "neutral"
    assert out[10]["votes"] == 0

    # Opposite signal inside window -> conflicted
    rows_conflict = [_sample_v2_row() for _ in range(8)]
    rows_conflict[4]["spot_flow"] = 0.5
    rows_conflict[4]["perp_flow"] = -0.2  # long flow at bar 4
    rows_conflict[6]["spot_flow"] = -0.5
    rows_conflict[6]["perp_flow"] = 0.2   # short flow at bar 6
    out_conflict = list(
        events_v2(
            pd.DataFrame(rows_conflict, index=idx[:8]),
            pd.DataFrame(peers[:8], index=idx[:8]),
        )
    )
    assert out_conflict[6]["flow_group"] == "conflicted"
    assert out_conflict[6]["direction"] == "conflicted"
    assert out_conflict[6]["votes"] == 0

    # Unavailable inside window -> unavailable
    rows_unavail = [_sample_v2_row() for _ in range(8)]
    rows_unavail[5]["spot_flow"] = float("nan")
    out_unavail = list(
        events_v2(
            pd.DataFrame(rows_unavail, index=idx[:8]),
            pd.DataFrame(peers[:8], index=idx[:8]),
        )
    )
    assert out_unavail[5]["flow_group"] == "unavailable"
    assert out_unavail[6]["direction"] == "unavailable"


def test_positioning_merges_buildup_and_release_capped_at_one_vote():
    peer = _sample_v2_row()

    # Buildup long alone -> positioning_raw == "long", 1 vote
    build_long = _sample_v2_row(oi4=0.03, move4=-0.002)
    res_build = classify_v2_bar(build_long, peer, ["neutral"] * 4)
    assert res_build["buildup"] == "long"
    assert res_build["release"] == "neutral"
    assert res_build["positioning_raw"] == "long"
    assert res_build["same_bar_votes"] == 1

    # Release long alone -> positioning_raw == "long", 1 vote
    rel_long = _sample_v2_row(oi4=-0.03, move4=0.03)
    res_rel = classify_v2_bar(rel_long, peer, ["neutral", "neutral", "neutral", "long"])
    assert res_rel["release"] == "long"
    assert res_rel["sequence"] == "long"
    assert res_rel["positioning_raw"] == "long"
    assert res_rel["same_bar_votes"] == 1

    # Buildup long at bar 4 + Release long at bar 6 -> still capped at 1 positioning vote
    idx = pd.Index([BASE_MS + i * STEP for i in range(8)], dtype="int64")
    rows = [_sample_v2_row() for _ in range(8)]
    rows[4].update(oi4=0.03, move4=-0.002)  # buildup long
    rows[6].update(oi4=-0.03, move4=0.03)  # release long
    out = list(events_v2(pd.DataFrame(rows, index=idx), pd.DataFrame(rows, index=idx)))
    assert out[6]["positioning"] == "long"
    assert out[6]["votes"] == 1
    assert out[6]["sequence"] == "long"

    # Buildup long at bar 4 + Release short at bar 6 -> positioning conflicted
    rows_opp = [_sample_v2_row() for _ in range(8)]
    rows_opp[4].update(oi4=0.03, move4=-0.002)   # buildup long
    rows_opp[6].update(oi4=-0.03, move4=-0.03)  # release short
    out_opp = list(events_v2(pd.DataFrame(rows_opp, index=idx), pd.DataFrame(rows_opp, index=idx)))
    assert out_opp[6]["positioning"] == "conflicted"
    assert out_opp[6]["direction"] == "conflicted"
    assert out_opp[6]["votes"] == 0


def test_conditioning_tags_and_funding_causality():
    n = 360
    frame = _make_raw_frame(n)
    # Place one funding settlement at slot 10, and a FUTURE settlement at slot 342
    t10 = int(frame.index[10])
    t340 = int(frame.index[340])
    t342 = int(frame.index[342])
    funding_df = _make_funding_df([
        (t10, -0.0005),
        (t342, 0.0025),
    ])

    feat = v2_features(frame, funding_df)

    # htf_sma uses shift(1): rows 0..335 are NaN; row 336 is mean(close[0:336])
    assert feat["htf_sma"].iloc[:336].isna().all()
    assert feat["htf_sma"].iloc[336] == pytest.approx(frame["close"].iloc[:336].mean())

    # Perturbing close at row 336 does NOT change htf_sma at row 336
    frame_mod = frame.copy()
    frame_mod.iloc[336, frame_mod.columns.get_loc("close")] = 99999.0
    feat_mod = v2_features(frame_mod, funding_df)
    assert feat_mod["htf_sma"].iloc[336] == pytest.approx(feat["htf_sma"].iloc[336])

    # Funding causality & 16h (32-bar) staleness cap:
    # Before t10 -> NaN; at t10..t10+16h (indices 10..42) -> -0.0005; index 43 (16.5h) -> NaN
    assert feat["prior_funding_rate"].iloc[:10].isna().all()
    assert (feat["prior_funding_rate"].iloc[10:43] == -0.0005).all()
    assert np.isnan(feat["prior_funding_rate"].iloc[43])
    assert (BASE_MS + 42 * STEP) - t10 == FUNDING_MAX_AGE_MS
    assert (BASE_MS + 43 * STEP) - t10 > FUNDING_MAX_AGE_MS
    # At row 340 (strictly before slot 342), future settlement at t342 MUST NOT leak!
    assert np.isnan(feat["prior_funding_rate"].loc[t340])
    assert feat["prior_funding_rate"].loc[t342] == pytest.approx(0.0025)

    # Check conditioning booleans in events_v2
    idx = pd.Index([BASE_MS + i * STEP for i in range(6)], dtype="int64")
    rows = [_sample_v2_row() for _ in range(6)]
    # Bar 4: long signal with favorable half, aligned HTF, favorable funding (<= 0)
    rows[4].update(spot_flow=0.5, perp_flow=-0.2, close=104.0, range_mid=105.0, htf_sma=100.0, prior_funding_rate=0.0)
    # Bar 5: remains long via window, unfavorable half, misaligned HTF, unfavorable funding (> 0)
    rows[5].update(close=106.0, range_mid=105.0, htf_sma=110.0, prior_funding_rate=0.0001)
    out = list(events_v2(pd.DataFrame(rows, index=idx), pd.DataFrame(rows, index=idx)))
    assert out[3]["direction"] == "neutral"
    assert out[3]["in_favorable_half"] is False
    assert out[3]["htf_aligned"] is False
    assert out[3]["funding_favorable"] is False

    assert out[4]["direction"] == "long"
    assert out[4]["in_favorable_half"] is True
    assert out[4]["htf_trend"] == "up"
    assert out[4]["htf_aligned"] is True
    assert out[4]["funding_favorable"] is True

    assert out[5]["direction"] == "long"
    assert out[5]["in_favorable_half"] is False
    assert out[5]["htf_trend"] == "down"
    assert out[5]["htf_aligned"] is False
    assert out[5]["funding_favorable"] is False


def test_development_firewall_and_cutoff_validation(tmp_path):
    with pytest.raises(ValueError, match="development"):
        build_v2(tmp_path, date(2023, 12, 31), date(2024, 1, 1), 1700000000000)

    with pytest.raises(ValueError, match="development"):
        publish_v2(tmp_path, date(2023, 12, 31), date(2024, 1, 1), 1700000000000)

    with pytest.raises(ValueError, match="future archive cutoff"):
        build_v2(tmp_path, date(2023, 1, 1), date(2023, 1, 1), 9999999999999)


def test_build_warmup_suppression_publish_replay_and_tamper_detection(tmp_path):
    # 61 days = 2928 slots (> 2880 warmup slots)
    start = date(2023, 1, 1)
    end = date(2023, 3, 2)
    cutoff = 1700000000000
    receipt = cutoff - 1000

    for day_idx in range((end - start).days + 1):
        day = start + timedelta(days=day_idx)
        # Normal history for first 60 days; strong bullish flow + cross on BTC on day 60
        is_signal_day = day_idx == 60
        _commit_synthetic_day(
            tmp_path,
            "BTCUSDT",
            day,
            day_idx,
            receipt,
            spot_taker_ratio=0.95 if is_signal_day else (0.55 if day_idx % 2 == 0 else 0.45),
            perp_taker_ratio=0.10 if is_signal_day else (0.45 if day_idx % 2 == 0 else 0.55),
            volume_mult=3.0 if is_signal_day else 1.0,
            low_dip=is_signal_day,
        )
        _commit_synthetic_day(
            tmp_path,
            "ETHUSDT",
            day,
            day_idx,
            receipt,
            spot_taker_ratio=0.52 if day_idx % 2 == 0 else 0.48,
            perp_taker_ratio=0.48 if day_idx % 2 == 0 else 0.52,
            volume_mult=1.0,
            low_dip=False,
        )

    # Provide 2023-01 and 2023-03 funding, intentionally omit 2023-02 to verify no imputation
    _commit_month_funding(tmp_path, "BTCUSDT", "2023-01", receipt, lambda s: -0.0002)
    _commit_month_funding(tmp_path, "ETHUSDT", "2023-01", receipt, lambda s: 0.0001)
    _commit_month_funding(tmp_path, "BTCUSDT", "2023-03", receipt, lambda s: -0.0003)
    _commit_month_funding(tmp_path, "ETHUSDT", "2023-03", receipt, lambda s: 0.0002)

    diagnostics: dict = {}
    table, sources = build_v2(tmp_path, start, end, cutoff, diagnostics=diagnostics)
    assert len(table) == 2 * 61 * 48
    assert diagnostics["BTCUSDT/funding/2023-02"] == "no snapshot at cutoff"
    assert diagnostics["ETHUSDT/funding/2023-02"] == "no snapshot at cutoff"
    assert any("funding/2023-03" in k for k in sources)

    # Zero directional states in first 2880 slots for every symbol
    for symbol in SYMBOLS:
        sub = table[table["symbol"] == symbol].sort_values("open_ms").reset_index(drop=True)
        assert not sub.iloc[:WARMUP_SLOTS]["direction"].isin(["long", "short"]).any()
        # February (missing funding month) is never imputed
        feb_mask = (sub["open_ms"] >= int(datetime(2023, 2, 2, tzinfo=UTC).timestamp() * 1000)) & (
            sub["open_ms"] < int(datetime(2023, 3, 1, tzinfo=UTC).timestamp() * 1000)
        )
        assert sub.loc[feb_mask, "prior_funding_rate"].isna().all()

    # Post-warmup day 60 fires directional signals with fresh March funding
    btc_post = table[(table["symbol"] == "BTCUSDT")].sort_values("open_ms").iloc[WARMUP_SLOTS:]
    assert (btc_post["direction"] == "long").any()
    assert (btc_post["votes"] >= 2).any()
    assert btc_post["prior_funding_rate"].notna().all()

    # Validate rejects directional state inside warmup
    tampered = table.copy()
    tampered.loc[0, "direction"] = "long"
    with pytest.raises(ValueError, match="mismatch|directional"):
        validate_v2(tampered, start, end)

    # Publish & Replay round-trip
    run = publish_v2(tmp_path, start, end, cutoff)
    assert run == tmp_path / "events_v2" / f"{start}-{end}-{cutoff}"
    assert (run / "events.parquet").exists()
    assert (run / "manifest.json").exists()
    assert (run / "summary.csv").exists()

    manifest = json.loads((run / "manifest.json").read_text())
    for required_file in (
        "d_v2_signals.py",
        "d_features.py",
        "d_votes.py",
        "d_events.py",
        "d_bars.py",
        "d_funding.py",
        "candidate_d_v2_registry.md",
    ):
        assert required_file in manifest["files"]
    for key in ("output_hash", "inputs", "diagnostics", "runtime", "triggers", "buckets"):
        assert key in manifest

    with pytest.raises(FileExistsError):
        publish_v2(tmp_path, start, end, cutoff)

    assert replay_v2(tmp_path, run) == len(table)

    # CLI round-trip on a single day
    cli_day = date(2023, 4, 1)
    assert main(["build", str(cli_day), str(cli_day), "--cutoff", str(cutoff), "--root", str(tmp_path)]) == 0
    cli_run = tmp_path / "events_v2" / f"{cli_day}-{cli_day}-{cutoff}"
    assert main(["replay", str(cli_run), "--root", str(tmp_path)]) == 0

    # Tamper detection checks
    manifest_path = run / "manifest.json"
    orig_manifest = manifest_path.read_text()
    orig_summary = (run / "summary.csv").read_bytes()

    for kind in ("source", "triggers", "runtime", "summary", "parquet"):
        manifest_path.write_text(orig_manifest)
        (run / "summary.csv").write_bytes(orig_summary)
        data = json.loads(orig_manifest)
        if kind == "source":
            del data["files"]["d_v2_signals.py"]
            manifest_path.write_text(json.dumps(data))
        elif kind == "triggers":
            data["triggers"] += 1
            manifest_path.write_text(json.dumps(data))
        elif kind == "runtime":
            data["runtime"]["python"] = "wrong"
            manifest_path.write_text(json.dumps(data))
        elif kind == "summary":
            (run / "summary.csv").write_text("tampered\n")
        elif kind == "parquet":
            (run / "events.parquet").write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="source|manifest|summary|output"):
            replay_v2(tmp_path, run)
