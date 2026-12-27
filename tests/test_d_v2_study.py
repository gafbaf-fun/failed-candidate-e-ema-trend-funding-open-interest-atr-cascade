"""Offline synthetic tests for Candidate D v2 frozen development study orchestrator."""
from __future__ import annotations

import json
from datetime import date
from functools import partial

import numpy as np
import pandas as pd
import pytest

import test_d_study
from ml_bot import d_archive, d_v2_study, d_votes
from test_d_study import (
    DAY_MS,
    FIVE_MIN_MS,
    HALF_HOUR_MS,
    _commit_synthetic_archive,
    _day_start_ms,
    _make_spy_rows,
)

_make_bars_5m = partial(test_d_study._make_bars_5m, drift=0.000015, swing=0.0019, noise=0.0011)
_make_funding = partial(test_d_study._make_funding, base=0.0, swing=0.0001, period=4.0)


def _make_synthetic_v2_events(
    start: date,
    end: date,
    *,
    warmup_slots: int = 0,
    first_trigger_slot: int = 80,
) -> pd.DataFrame:
    """Build deterministic v2 event grid covering all buckets, raw tags, and conditioning flags."""
    start_ms = _day_start_ms(start)
    end_ms = _day_start_ms(end) + DAY_MS
    opens = np.arange(start_ms, end_ms, HALF_HOUR_MS, dtype=np.int64)

    rows: list[dict] = []
    for sym_idx, sym in enumerate(("BTCUSDT", "ETHUSDT")):
        prev: dict | None = None
        for idx, open_ms in enumerate(opens):
            end_bar_ms = int(open_ms) + HALF_HOUR_MS
            in_warmup = idx < warmup_slots
            htf_trend = "up" if ((idx // 48) + sym_idx) % 2 == 0 else "down"
            close_px = 30_000.0 if sym == "BTCUSDT" else 2_000.0
            htf_sma = close_px - 100.0 if htf_trend == "up" else close_px + 100.0
            prior_funding = -0.0002 if idx % 3 == 0 else 0.0002

            if in_warmup:
                rows.append({
                    "open_ms": int(open_ms),
                    "end_ms": end_bar_ms,
                    "model_available_ms": end_bar_ms + FIVE_MIN_MS,
                    "symbol": sym,
                    "flow": "unavailable",
                    "absorption": "unavailable",
                    "buildup": "unavailable",
                    "release": "unavailable",
                    "sequence": "unavailable",
                    "cross_raw": "neutral",
                    "flow_group_raw": "unavailable",
                    "positioning_raw": "unavailable",
                    "same_bar_direction": "unavailable",
                    "same_bar_votes": 0,
                    "same_bar_bucket": "unavailable",
                    "flow_group": "unavailable",
                    "positioning": "unavailable",
                    "cross": "neutral",
                    "direction": "unavailable",
                    "votes": 0,
                    "bucket": "unavailable",
                    "two_plus": False,
                    "event": False,
                    "reason": "unavailable",
                    "in_favorable_half": False,
                    "htf_trend": htf_trend,
                    "htf_aligned": False,
                    "funding_favorable": False,
                    "prior_funding_rate": prior_funding,
                    "close": close_px,
                    "htf_sma": htf_sma,
                })
                continue

            flow = "neutral"
            absorption = "neutral"
            buildup = "neutral"
            release = "neutral"
            sequence = "neutral"
            cross_raw = "neutral"

            offset = idx - max(first_trigger_slot, warmup_slots) - sym_idx * 3
            if offset >= 0:
                mod = offset % 96
                if mod == 0:
                    # Single long flow + buildup
                    flow = "long"
                    buildup = "long"
                elif mod == 10:
                    # Single short absorption
                    absorption = "short"
                elif mod == 20:
                    # Pair long (flow + release)
                    flow = "long"
                    release = "long"
                    sequence = "long"
                elif mod == 34:
                    # Pair short (absorption + cross_raw)
                    absorption = "short"
                    cross_raw = "short"
                elif mod == 48:
                    # Triple long (flow + release + cross_raw)
                    flow = "long"
                    release = "long"
                    sequence = "long"
                    cross_raw = "long"
                elif mod == 64:
                    # Triple short (absorption + release + cross_raw)
                    absorption = "short"
                    release = "short"
                    cross_raw = "short"
                elif mod == 80:
                    # Single long cross_raw
                    cross_raw = "long"

            flow_group = d_votes._merge((flow, absorption))
            positioning = d_votes._merge((buildup, release)) if release != "neutral" else "neutral"
            dec = d_votes.decide(flow_group, "neutral", positioning, cross_raw)
            is_event = d_votes.transition(prev, dec)
            prev = dec
            direction = str(dec["direction"])
            votes = int(dec["votes"])
            bucket = str(dec["bucket"])
            reason = "trigger" if is_event else ("repeat" if votes else bucket)

            in_fav_half = bool(direction in ("long", "short") and (idx % 2 == 0))
            htf_aligned = bool(
                (direction == "long" and htf_trend == "up")
                or (direction == "short" and htf_trend == "down")
            )
            funding_fav = bool(
                (direction == "long" and prior_funding <= 0.0)
                or (direction == "short" and prior_funding >= 0.0)
            )

            rows.append({
                "open_ms": int(open_ms),
                "end_ms": end_bar_ms,
                "model_available_ms": end_bar_ms + FIVE_MIN_MS,
                "symbol": sym,
                "flow": flow,
                "absorption": absorption,
                "buildup": buildup,
                "release": release,
                "sequence": sequence,
                "cross_raw": cross_raw,
                "flow_group_raw": flow_group,
                "positioning_raw": positioning,
                "same_bar_direction": direction,
                "same_bar_votes": votes,
                "same_bar_bucket": bucket,
                "flow_group": flow_group,
                "positioning": positioning,
                "cross": cross_raw,
                "direction": direction,
                "votes": votes,
                "bucket": bucket,
                "two_plus": bool(votes >= 2),
                "event": bool(is_event),
                "reason": reason,
                "in_favorable_half": in_fav_half,
                "htf_trend": htf_trend,
                "htf_aligned": htf_aligned,
                "funding_favorable": funding_fav,
                "prior_funding_rate": prior_funding,
                "close": close_px,
                "htf_sma": htf_sma,
            })

    return pd.DataFrame(rows).sort_values(["open_ms", "symbol"]).reset_index(drop=True)


def test_build_htf_trend_only_and_invert_events_for_fade():
    df = pd.DataFrame([
        {
            "open_ms": 1000, "end_ms": 2000, "model_available_ms": 2300, "symbol": "BTCUSDT",
            "direction": "unavailable", "votes": 0, "bucket": "unavailable", "two_plus": False,
            "event": False, "reason": "unavailable", "htf_trend": "up", "htf_aligned": False,
        },
        {
            "open_ms": 3000, "end_ms": 4000, "model_available_ms": 4300, "symbol": "BTCUSDT",
            "direction": "long", "votes": 2, "bucket": "pair", "two_plus": True,
            "event": True, "reason": "trigger", "htf_trend": "up", "htf_aligned": True,
        },
        {
            "open_ms": 5000, "end_ms": 6000, "model_available_ms": 6300, "symbol": "BTCUSDT",
            "direction": "long", "votes": 1, "bucket": "single", "two_plus": False,
            "event": False, "reason": "repeat", "htf_trend": "down", "htf_aligned": False,
        },
        {
            "open_ms": 7000, "end_ms": 8000, "model_available_ms": 8300, "symbol": "BTCUSDT",
            "direction": "conflicted", "votes": 0, "bucket": "conflicted", "two_plus": False,
            "event": False, "reason": "conflicted", "htf_trend": "unavailable", "htf_aligned": False,
        },
        {
            "open_ms": 9000, "end_ms": 10000, "model_available_ms": 10300, "symbol": "BTCUSDT",
            "direction": "neutral", "votes": 0, "bucket": "neutral", "two_plus": False,
            "event": False, "reason": "neutral", "htf_trend": "down", "htf_aligned": False,
        },
    ])

    htf = d_v2_study.build_htf_trend_only_events(df)
    # Warmup row (bucket == "unavailable") must remain suppressed even though htf_trend == "up"
    assert htf.loc[0, "direction"] == "unavailable"
    assert bool(htf.loc[0, "event"]) is False
    assert htf.loc[0, "bucket"] == "unavailable"
    # Post-warmup directional trends emit event=True on every eligible bar
    assert htf.loc[1, "direction"] == "long"
    assert bool(htf.loc[1, "event"]) is True
    assert htf.loc[2, "direction"] == "short"
    assert bool(htf.loc[2, "event"]) is True
    assert htf.loc[3, "direction"] == "unavailable"
    assert bool(htf.loc[3, "event"]) is False
    assert htf.loc[4, "direction"] == "short"
    assert bool(htf.loc[4, "event"]) is True

    faded = d_v2_study.invert_events_for_fade(df)
    # Original df is untouched
    assert df.loc[1, "direction"] == "long"
    # Row 0 unavailable preserved
    assert faded.loc[0, "direction"] == "unavailable"
    assert bool(faded.loc[0, "htf_aligned"]) is False
    # Row 1: long -> short, htf_trend is "up", so faded htf_aligned becomes False
    assert faded.loc[1, "direction"] == "short"
    assert bool(faded.loc[1, "htf_aligned"]) is False
    assert faded.loc[1, "votes"] == 2
    assert faded.loc[1, "bucket"] == "pair"
    assert bool(faded.loc[1, "two_plus"]) is True
    assert bool(faded.loc[1, "event"]) is True
    # Row 2: long -> short, htf_trend is "down", so faded htf_aligned becomes True!
    assert faded.loc[2, "direction"] == "short"
    assert bool(faded.loc[2, "htf_aligned"]) is True
    assert bool(faded.loc[2, "event"]) is False
    # Row 3 & 4: conflicted & neutral preserved
    assert faded.loc[3, "direction"] == "conflicted"
    assert faded.loc[4, "direction"] == "neutral"


def test_run_v2_study_end_to_end_and_cumulative_v1_v2():
    # Multi-quarter window (2022-11-01 .. 2023-04-28): spans 2022-Q4, 2023-Q1, 2023-Q2 with >2880 slots warmup
    start = date(2022, 11, 1)
    end = date(2023, 4, 28)
    bars_5m = _make_bars_5m(start, end)
    funding = _make_funding(start, end)
    spy_rows = _make_spy_rows(start, end)
    events_v2 = _make_synthetic_v2_events(start, end, warmup_slots=d_v2_study.WARMUP_SLOTS, first_trigger_slot=2900)

    # First run without v1_returns_matrix_df
    res_no_v1 = d_v2_study.run_v2_study(
        events_v2,
        bars_5m,
        funding,
        spy_rows,
        start=start,
        end=end,
        seed=42,
        n_boot=100,
        block_len=5,
    )
    frames = res_no_v1.pop("_frames")
    returns_df = frames["returns_matrix_df"]
    equity_df = frames["equity_curves_df"]

    json.dumps(res_no_v1, allow_nan=False)
    assert res_no_v1["overfitting"]["cumulative_v1_v2"]["status"] == "not_provided"

    # Verify exact 24 v2 policies + 5 mandatory controls = 29 portfolios
    ports = res_no_v1["portfolios"]
    expected_24 = {
        "v2_single__slps", "v2_two_plus__slps", "v2_triple__slps", "v2_any__slps",
        "v2_single__long_spot", "v2_two_plus__long_spot",
        "v2_two_plus_loc__slps", "v2_two_plus_htf__slps", "v2_two_plus_htf__long_spot",
        "v2_two_plus_loc_htf__slps", "v2_two_plus_funding__slps", "v2_any_htf__slps", "v2_any_htf__long_spot",
        "v2_two_plus_72h__slps", "v2_two_plus_72h__long_spot", "v2_two_plus_htf_72h__slps",
        "v2_two_plus_htf_72h__long_spot", "v2_any_htf_72h__long_spot",
        "v2_fade_single_24h__slps", "v2_fade_two_plus_24h__slps", "v2_fade_two_plus_72h__slps",
        "v2_fade_two_plus_htf_24h__slps",
        "v2_two_plus_htf__slps__friction_2x", "v2_two_plus_htf__slps__delay_30m",
    }
    expected_controls = {
        "spy_buy_hold",
        "passive_btc_eth",
        "htf_trend_only__long_spot",
        "htf_trend_only__slps",
        "matched_random_v2_two_plus_slps",
    }
    assert set(ports.keys()) == (expected_24 | expected_controls)
    assert len(ports) == 29
    assert set(res_no_v1["overfitting"]["trial_columns"]) == expected_24
    assert set(res_no_v1["overfitting"]["excluded_control_columns"]) == expected_controls
    assert equity_df["spy_buy_hold"].iloc[0] == pytest.approx(100_000.0)
    assert ports["htf_trend_only__slps"]["n_trades"] > 0
    assert ports["htf_trend_only__long_spot"]["n_trades"] > 0
    assert ports["matched_random_v2_two_plus_slps"]["n_trades"] > 0
    assert "match_diagnostics" in ports["matched_random_v2_two_plus_slps"]

    # Quarterly returns across all 29 portfolios & controls
    qr = res_no_v1["quarterly_returns"]
    assert set(qr.keys()) == set(ports.keys())
    assert {"2023-Q1", "2023-Q2"}.issubset(set(qr["v2_two_plus__slps"].keys()))

    # Event study & symmetric barriers (1.5% and 2.5%)
    es = res_no_v1["event_study"]
    assert set(es.keys()) == {"spot_long_perp_short", "long_spot"}
    assert "cross_raw" in es["spot_long_perp_short"]["24h"]["by_tag"]
    assert es["spot_long_perp_short"]["24h"]["by_tag"]["cross_raw"]["n_total"] > 0
    cond_slices = es["spot_long_perp_short"]["24h"]["by_two_plus_conditioned"]
    assert {"in_favorable_half", "htf_aligned", "funding_favorable"}.issubset(cond_slices.keys())
    assert cond_slices["htf_aligned"]["n_total"] > 0

    sb = res_no_v1["symmetric_barrier"]
    assert set(sb.keys()) == {"1.5%", "2.5%"}
    assert set(sb["1.5%"]["spot_long_perp_short"].keys()) == {"single", "two_plus", "triple", "any_signal"}
    assert sb["2.5%"]["long_spot"]["two_plus"]["n_total"] > 0

    # Comparisons: vs_spy, vs_htf_trend, two_plus_vs_single, multiplicity
    comps = res_no_v1["comparisons"]
    assert len(comps["vs_spy"]) == 28  # 24 policies + 4 non-SPY controls
    assert "v2_two_plus_htf__slps" in comps["vs_htf_trend"]
    assert comps["vs_htf_trend"]["v2_two_plus_htf__slps"]["control"] == "htf_trend_only__slps"
    assert comps["vs_htf_trend"]["v2_two_plus_htf__long_spot"]["control"] == "htf_trend_only__long_spot"
    assert comps["vs_htf_trend"]["v2_fade_two_plus_htf_24h__slps"]["control"] == "htf_trend_only__slps"
    assert len(comps["multiplicity"]["vs_spy_v2_all_two_sided"]) == 24
    assert set(comps["two_plus_vs_single"].keys()) == {"spot_long_perp_short", "long_spot"}

    # v2_only overfitting
    ov_v2 = res_no_v1["overfitting"]["v2_only"]
    assert ov_v2["n_trials"] == 24
    assert ov_v2["cscv_pbo"]["sharpe"]["status"] == "ok"
    assert ov_v2["cscv_pbo"]["log_growth"]["status"] == "ok"
    assert len(ov_v2["dsr"]) == 24

    # Now build synthetic v1 24-column returns aligned to returns_df.index and test cumulative_v1_v2 (N=48)
    rng = np.random.default_rng(99)
    v1_mat = rng.normal(0.0001, 0.004, size=(len(returns_df), 24))
    v1_cols = [f"v1_trial_{i:02d}" for i in range(24)]
    v1_df = pd.DataFrame(v1_mat, index=returns_df.index, columns=v1_cols)

    res_cum = d_v2_study.run_v2_study(
        events_v2,
        bars_5m,
        funding,
        spy_rows,
        start=start,
        end=end,
        v1_returns_matrix_df=v1_df,
        seed=42,
        n_boot=100,
        block_len=5,
    )
    res_cum.pop("_frames")
    json.dumps(res_cum, allow_nan=False)

    cum = res_cum["overfitting"]["cumulative_v1_v2"]
    assert cum["status"] == "ok"
    assert cum["n_trials"] == 48
    assert cum["n_v1_trials"] == 24
    assert cum["n_v2_trials"] == 24
    assert all(c.startswith("v1::") for c in cum["trial_columns"][:24])
    assert cum["cscv_pbo"]["sharpe"]["status"] == "ok"
    assert cum["cscv_pbo"]["log_growth"]["status"] == "ok"
    assert cum["highest_sharpe_v2_policy"] in expected_24
    assert cum["highest_sharpe_v2_dsr"]["n_trials"] == 48
    assert cum["highest_sharpe_v2_dsr"]["status"] == "ok"

    # Misaligned v1 index must raise ValueError
    bad_v1 = v1_df.copy()
    bad_v1.index = bad_v1.index + 1000
    with pytest.raises(ValueError, match="identically match"):
        d_v2_study.run_v2_study(
            events_v2, bars_5m, funding, spy_rows,
            start=start, end=end, v1_returns_matrix_df=bad_v1, n_boot=20, block_len=3,
        )


def test_development_firewall(tmp_path):
    start = date(2023, 12, 1)
    end = date(2024, 1, 1)
    bars_5m = _make_bars_5m(start, end)
    funding = _make_funding(start, end)
    spy_rows = _make_spy_rows(start, end)
    events_v2 = _make_synthetic_v2_events(start, end, warmup_slots=0, first_trigger_slot=20)

    with pytest.raises(ValueError, match="development dates through 2023"):
        d_v2_study.run_v2_study(
            events_v2, bars_5m, funding, spy_rows, start=start, end=end, n_boot=20, block_len=3,
        )

    res = d_v2_study.run_v2_study(
        events_v2, bars_5m, funding, spy_rows, start=start, end=end, allow_eval=True, n_boot=20, block_len=3,
    )
    assert res["window"]["end"] == "2024-01-01"

    run_dir = tmp_path / "events_v2" / "bad"
    run_dir.mkdir(parents=True)
    ev_parquet = run_dir / "events.parquet"
    events_v2.to_parquet(ev_parquet, index=False)
    (run_dir / "manifest.json").write_text(
        json.dumps({
            "start": start.isoformat(),
            "end": end.isoformat(),
            "archive_cutoff_ms": 1_710_000_000_000,
            "output_hash": d_archive.digest(ev_parquet.read_bytes()),
        })
    )
    with pytest.raises(ValueError, match="development dates through 2023"):
        d_v2_study.run_v2_and_save(tmp_path, run_dir)


def test_run_v2_and_save_hash_checks_v1_provenance_and_cli(tmp_path):
    start = date(2023, 5, 1)
    end = date(2023, 6, 28)  # 41 NYSE sessions -> T = 40 >= 40 for CSCV PBO
    cutoff_ms = _day_start_ms(date(2023, 7, 1))

    bars_5m = _make_bars_5m(start, end)
    spy_rows = _make_spy_rows(start, end)
    events_v2 = _make_synthetic_v2_events(start, end, warmup_slots=0, first_trigger_slot=80)
    _commit_synthetic_archive(tmp_path, start, end, bars_5m, spy_rows, cutoff_ms)

    event_run_dir = tmp_path / "events_v2" / f"{start}-{end}-{cutoff_ms}"
    event_run_dir.mkdir(parents=True)
    ev_parquet = event_run_dir / "events.parquet"
    events_v2.to_parquet(ev_parquet, index=False)
    valid_hash = d_archive.digest(ev_parquet.read_bytes())

    # 1. Missing output_hash rejected
    (event_run_dir / "manifest.json").write_text(json.dumps({
        "start": start.isoformat(),
        "end": end.isoformat(),
        "archive_cutoff_ms": cutoff_ms,
    }))
    with pytest.raises(ValueError, match="mandatory output_hash"):
        d_v2_study.run_v2_and_save(tmp_path, event_run_dir, spy_cutoff_ms=cutoff_ms, n_boot=50, block_len=3)

    # 2. Mismatched output_hash rejected
    (event_run_dir / "manifest.json").write_text(json.dumps({
        "start": start.isoformat(),
        "end": end.isoformat(),
        "archive_cutoff_ms": cutoff_ms,
        "output_hash": "deadbeef",
    }))
    with pytest.raises(ValueError, match="checksum mismatch"):
        d_v2_study.run_v2_and_save(tmp_path, event_run_dir, spy_cutoff_ms=cutoff_ms, n_boot=50, block_len=3)

    # Restore valid hash
    (event_run_dir / "manifest.json").write_text(json.dumps({
        "start": start.isoformat(),
        "end": end.isoformat(),
        "archive_cutoff_ms": cutoff_ms,
        "output_hash": valid_hash,
    }))

    # Create a pinned synthetic v1 study_dir (with 24 trial_columns + control columns in returns_matrix.csv)
    v1_dir = tmp_path / "studies" / "v1_run"
    v1_dir.mkdir(parents=True)
    ts_marks = [int(r["event_ms"]) for r in spy_rows[1:]]
    rng = np.random.default_rng(123)
    v1_trial_cols = [f"v1_pol_{i:02d}" for i in range(24)]
    v1_ret_data: dict[str, object] = {"date": [r["date"] for r in spy_rows[1:]]}
    for c in v1_trial_cols:
        v1_ret_data[c] = rng.normal(0.0001, 0.004, size=len(ts_marks))
    v1_ret_data["spy_buy_hold"] = rng.normal(0.0002, 0.008, size=len(ts_marks))
    v1_ret_df = pd.DataFrame(v1_ret_data, index=pd.Index(ts_marks, dtype="int64", name="timestamp_ms"))
    v1_ret_path = v1_dir / "returns_matrix.csv"
    v1_ret_df.to_csv(v1_ret_path, index=True)
    v1_res_path = v1_dir / "study_results.json"
    v1_res_path.write_text(json.dumps({
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "overfitting": {"trial_columns": v1_trial_cols},
    }))
    (v1_dir / "manifest.json").write_text(json.dumps({
        "outputs": {
            "study_results.json": d_archive.digest(v1_res_path.read_bytes()),
            "returns_matrix.csv": d_archive.digest(v1_ret_path.read_bytes()),
        }
    }))

    out_dir = d_v2_study.run_v2_and_save(
        tmp_path,
        event_run_dir,
        v1_study_dir=v1_dir,
        spy_cutoff_ms=cutoff_ms,
        n_boot=50,
        block_len=3,
        seed=42,
    )
    assert out_dir.parent == tmp_path / "studies_v2"
    for fname in ("study_results.json", "returns_matrix.csv", "equity_curves.csv", "manifest.json"):
        assert (out_dir / fname).is_file()

    study_json = json.loads((out_dir / "study_results.json").read_text())
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["signal_version"] == "v2"
    assert manifest["v1_study_dir"] == str(v1_dir)
    assert manifest["v1_provenance"]["n_v1_trials"] == 24
    assert set(manifest["files"].keys()) == {
        "d_v2_signals.py",
        "d_v2_study.py",
        "d_spy.py",
        "d_sim.py",
        "d_stats.py",
        "d_bars.py",
        "d_votes.py",
        "d_funding.py",
        "candidate_d_v2_registry.md",
    }
    for fname, expected_hash in manifest["outputs"].items():
        assert d_archive.digest((out_dir / fname).read_bytes()) == expected_hash

    assert study_json["overfitting"]["cumulative_v1_v2"]["status"] == "ok"
    assert study_json["overfitting"]["cumulative_v1_v2"]["n_trials"] == 48
    assert study_json["overfitting"]["cumulative_v1_v2"]["cscv_pbo"]["sharpe"]["status"] == "ok"

    # CLI main() round-trip
    cli_out = tmp_path / "cli_v2_out"
    rc = d_v2_study.main([
        str(event_run_dir),
        "--root", str(tmp_path),
        "--v1-study-dir", str(v1_dir),
        "--out-dir", str(cli_out),
        "--spy-cutoff", str(cutoff_ms),
        "--n-boot", "40",
        "--block-len", "3",
        "--seed", "7",
    ])
    assert rc == 0
    assert (cli_out / "study_results.json").is_file()
    assert (cli_out / "manifest.json").is_file()
