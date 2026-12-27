"""Offline synthetic tests for Candidate D frozen development study orchestrator."""
from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_bot import d_archive, d_spy, d_study, d_votes
from test_d_v2_signals import _zip_30m_reference

FIVE_MIN_MS = 300_000
HALF_HOUR_MS = 1_800_000
EIGHT_HOURS_MS = 8 * 3_600_000
DAY_MS = 86_400_000


def _day_start_ms(d: date) -> int:
    return int(datetime.combine(d, datetime.min.time(), UTC).timestamp()) * 1000


def _make_bars_5m(
    start: date,
    end: date,
    *,
    seed: int = 7,
    drift: float = 0.00002,
    swing: float = 0.0018,
    noise: float = 0.0012,
) -> dict[tuple[str, str], pd.DataFrame]:
    """Generate synthetic 5m spot and perp bars with mild oscillation and volatility."""
    rng = np.random.default_rng(seed)
    start_ms = _day_start_ms(start)
    end_ms = _day_start_ms(end) + DAY_MS
    stamps = np.arange(start_ms, end_ms, FIVE_MIN_MS, dtype=np.int64)
    n = len(stamps)

    out: dict[tuple[str, str], pd.DataFrame] = {}
    for sym_idx, sym in enumerate(("BTCUSDT", "ETHUSDT")):
        base_px = 30_000.0 if sym == "BTCUSDT" else 2_000.0
        # Slight upward drift + sinusoidal swings so 1.5% barrier hits and mean reversion occur
        ret_5m = drift + swing * np.sin(np.arange(n) / 18.0 + sym_idx) + rng.normal(0.0, noise, size=n)
        closes = base_px * np.exp(np.cumsum(ret_5m))
        opens = np.empty(n, dtype=np.float64)
        opens[0] = base_px
        opens[1:] = closes[:-1]
        spread = np.abs(rng.normal(0.0015, 0.0008, size=n)) + 0.0004
        highs = np.maximum(opens, closes) * (1.0 + spread)
        lows = np.minimum(opens, closes) * (1.0 - spread)
        vols = rng.uniform(50.0, 150.0, size=n)
        taker = vols * rng.uniform(0.35, 0.65, size=n)

        for kind, basis in (("spot", 1.0), ("perp", 1.0003)):
            df = pd.DataFrame(
                {
                    "end_ms": stamps + FIVE_MIN_MS,
                    "open": opens * basis,
                    "high": highs * basis,
                    "low": lows * basis,
                    "close": closes * basis,
                    "volume": vols,
                    "taker_buy": taker,
                },
                index=pd.Index(stamps, dtype="int64", name="event_ms"),
            )
            out[(sym, kind)] = df
    return out


def _make_funding(
    start: date, end: date, *, base: float = 0.0001, swing: float = 0.00005, period: float = 5.0
) -> dict[str, pd.DataFrame]:
    start_ms = _day_start_ms(start)
    end_ms = _day_start_ms(end) + DAY_MS
    slots = np.arange(start_ms, end_ms, EIGHT_HOURS_MS, dtype=np.int64)
    out: dict[str, pd.DataFrame] = {}
    for idx, sym in enumerate(("BTCUSDT", "ETHUSDT")):
        rates = base + swing * np.sin(np.arange(len(slots)) / period + idx)
        out[sym] = pd.DataFrame(
            {"event_ms": slots, "rate": rates},
            index=pd.Index(slots, dtype="int64", name="slot_ms"),
        )
    return out


def _make_spy_rows(start: date, end: date, *, seed: int = 11) -> list[dict]:
    """Generate synthetic NYSE-session SPY rows with consistent DRIP adj_close."""
    rng = np.random.default_rng(seed)
    days = d_spy.expected_nyse_sessions(start, end)

    n = len(days)
    rets = 0.0005 + rng.normal(0.0, 0.008, size=n)
    closes = 400.0 * np.exp(np.cumsum(rets))
    divs = np.zeros(n, dtype=np.float64)
    if n > 10:
        divs[10] = 1.50
    if n > 30:
        divs[30] = 1.60

    # Compute backward dividend adjustment factors matching d_spy.build_spy_total_return
    factors = np.ones(n, dtype=np.float64)
    for i in range(n - 2, -1, -1):
        factors[i] = factors[i + 1] * (closes[i + 1] / (closes[i + 1] + divs[i + 1]))

    rows: list[dict] = []
    for i, d in enumerate(days):
        c = float(closes[i])
        o = c * (1.0 + float(rng.normal(0.0, 0.002)))
        h = max(o, c) * 1.004
        l = min(o, c) * 0.996
        rows.append({
            "date": d.isoformat(),
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "adj_close": c * float(factors[i]),
            "dividend": float(divs[i]),
        })
    return d_spy.build_spy_total_return(rows)


def _make_synthetic_events(
    start: date,
    end: date,
    *,
    include_two_plus: bool = True,
    first_trigger_slot: int = 80,
) -> pd.DataFrame:
    """Build deterministic half-hour event grid with single, pair, triple, buildup, sequence tags."""
    start_ms = _day_start_ms(start)
    end_ms = _day_start_ms(end) + DAY_MS
    opens = np.arange(start_ms, end_ms, HALF_HOUR_MS, dtype=np.int64)

    rows: list[dict] = []
    for sym_idx, sym in enumerate(("BTCUSDT", "ETHUSDT")):
        prev: dict | None = None
        for idx, open_ms in enumerate(opens):
            flow = "neutral"
            absorption = "neutral"
            buildup = "neutral"
            release = "neutral"
            cross = "neutral"
            sequence = "neutral"

            offset = idx - first_trigger_slot - sym_idx * 4
            if idx >= first_trigger_slot and offset >= 0:
                mod = offset % 72
                if mod == 0:
                    flow = "long"
                    buildup = "long"
                elif mod == 10:
                    absorption = "short"
                    buildup = "short"
                elif mod == 20:
                    release = "long"
                    sequence = "long"
                    if include_two_plus:
                        flow = "long"
                elif mod == 22 and include_two_plus:
                    # Confirms single at mod==20/21 if spaced closely, and tests delayed confirmation
                    flow = "long"
                    cross = "long"
                elif mod == 32:
                    # Single followed 2 bars later by two_plus same-side confirmation
                    flow = "long"
                elif mod == 34 and include_two_plus:
                    flow = "long"
                    release = "long"
                elif mod == 44:
                    cross = "short"
                    if include_two_plus:
                        release = "short"
                        sequence = "short"
                elif mod == 56:
                    flow = "long"
                    if include_two_plus:
                        release = "long"
                        cross = "long"

            dec = d_votes.decide(flow, absorption, release, cross)
            is_event = d_votes.transition(prev, dec)
            prev = dec
            votes = int(dec["votes"])
            reason = "trigger" if is_event else ("repeat" if votes else str(dec["bucket"]))
            end_bar_ms = int(open_ms) + HALF_HOUR_MS
            rows.append({
                "open_ms": int(open_ms),
                "end_ms": end_bar_ms,
                "flow": flow,
                "absorption": absorption,
                "buildup": buildup,
                "release": release,
                "sequence": sequence,
                "flow_group": dec["flow_group"],
                "positioning": dec["positioning"],
                "cross": dec["cross"],
                "direction": dec["direction"],
                "votes": votes,
                "bucket": dec["bucket"],
                "event": bool(is_event),
                "reason": reason,
                "symbol": sym,
                "two_plus": bool(votes >= 2),
                "model_available_ms": end_bar_ms + FIVE_MIN_MS,
            })

    return pd.DataFrame(rows).sort_values(["open_ms", "symbol"]).reset_index(drop=True)


def test_run_study_end_to_end_multiweek():
    start = date(2023, 5, 1)
    end = date(2023, 6, 28)  # 59 calendar days <= 2880 slots, 41 NYSE sessions -> T = 40 >= 40
    bars_5m = _make_bars_5m(start, end)
    funding = _make_funding(start, end)
    spy_rows = _make_spy_rows(start, end)
    events_df = _make_synthetic_events(start, end, include_two_plus=True, first_trigger_slot=80)

    res = d_study.run_study(
        events_df,
        bars_5m,
        funding,
        spy_rows,
        start=start,
        end=end,
        seed=42,
        n_boot=200,
        block_len=5,
    )

    frames = res.pop("_frames")
    returns_df = frames["returns_matrix_df"]
    equity_df = frames["equity_curves_df"]

    # Strict JSON serialization with no NaN/Inf
    json.dumps(res, allow_nan=False)

    # Exact SPY start & end alignment
    win = res["window"]
    assert win["window_start_ms"] == spy_rows[0]["event_ms"]
    assert win["window_end_ms"] == spy_rows[-1]["event_ms"]
    assert win["n_spy_sessions"] == len(spy_rows)
    assert len(equity_df) == len(spy_rows)
    assert len(returns_df) == len(spy_rows) - 1
    assert equity_df["spy_buy_hold"].iloc[0] == pytest.approx(100_000.0)
    assert equity_df["any_signal__spot_long_perp_short"].iloc[0] == pytest.approx(100_000.0)
    assert equity_df["two_plus__long_spot"].iloc[0] == pytest.approx(100_000.0)

    # Decision accounting
    da = res["decision_accounting"]
    assert set(da["reason_counts_by_symbol"].keys()) == {"BTCUSDT", "ETHUSDT"}
    assert da["episodes"]["raw_triggers"] > 0
    assert da["episodes"]["buckets"]["two_plus"]["raw_triggers"] > 0
    assert da["episodes"]["buckets"]["two_plus"]["inconclusive_sample"] is True  # < 100 episodes

    # Event study: horizons, arms, buckets, tags (including buildup & sequence), group combos
    es = res["event_study"]
    assert set(es.keys()) == {"long_spot", "spot_long_perp_short", "perp_both"}
    for arm in es:
        assert set(es[arm].keys()) == {"6h", "24h", "72h"}
    slps_24 = es["spot_long_perp_short"]["24h"]
    assert slps_24["by_bucket"]["single"]["n_filled"] > 0
    assert slps_24["by_bucket"]["two_plus"]["n_filled"] > 0
    assert slps_24["by_tag"]["buildup"]["n_filled"] > 0
    assert slps_24["by_tag"]["sequence"]["n_filled"] > 0
    assert slps_24["by_group_combo"]["flow_group_only"]["n_total"] > 0
    for es_slice in (
        slps_24["by_bucket"]["single"],
        slps_24["by_tag"]["buildup"],
        slps_24["by_group_combo"]["flow_group_only"],
    ):
        for key in (
            "n_missing_funding",
            "n_stale_funding_mark",
            "n_unclosed_missing_exit",
            "total_missing_funding_slots",
            "total_missing_marks",
        ):
            assert key in es_slice
            assert isinstance(es_slice[key], int)

    # Delayed confirmation & symmetric barrier
    dc = res["delayed_confirmation"]
    assert set(dc.keys()) == {"long_spot", "spot_long_perp_short"}
    assert dc["spot_long_perp_short"]["n_singles"] > 0
    assert dc["spot_long_perp_short"]["n_confirmed"] > 0
    for arm in ("long_spot", "spot_long_perp_short"):
        for key in (
            "mean_wait_policy_net_ret",
            "mean_diff_policy_wait_minus_imm",
            "mean_wait_conditional_net_ret",
            "mean_diff_cond_wait_minus_imm",
        ):
            assert key in dc[arm]
            assert isinstance(dc[arm][key], float)

    sb = res["symmetric_barrier"]
    assert set(sb.keys()) == {"spot_long_perp_short", "long_spot"}
    assert sb["spot_long_perp_short"]["any_signal"]["n_total"] > 0
    assert sb["spot_long_perp_short"]["any_signal"]["n_missing_funding"] == 0
    assert sb["spot_long_perp_short"]["any_signal"]["total_missing_bar_gaps"] == 0

    # Portfolios & controls
    ports = res["portfolios"]
    assert len(ports) == 30  # 9 base + 9 stress + 6 LOGO + 6 controls
    slps_port = ports["any_signal__spot_long_perp_short"]
    assert slps_port["n_trades"] > 0
    assert "short_leg_attribution" in slps_port
    assert slps_port["short_leg_attribution"]["n_short_trades"] > 0
    for key in (
        "total_missing_funding_slots",
        "total_missing_funding_marks",
        "stale_mark_count",
        "max_mark_age_ms",
        "bankrupt",
    ):
        assert key in slps_port
    assert slps_port["total_missing_funding_slots"] == 0
    assert slps_port["stale_mark_count"] == 0
    assert slps_port["bankrupt"] is False

    passive_port = ports["passive_btc_eth"]
    assert passive_port["entry_delay_ms"] == {"BTCUSDT": 0, "ETHUSDT": 0}
    assert passive_port["stale_terminal_mark"] is False
    assert passive_port["stale_mark_count"] == 0
    assert isinstance(passive_port["max_mark_age_ms"], int)

    for rand_name in ("matched_random_single_slps", "matched_random_two_plus_slps"):
        rand_port = ports[rand_name]
        assert rand_port["n_trades"] > 0
        md = rand_port["match_diagnostics"]
        assert isinstance(md, dict)
        assert md["n_replaced"] == 0
        assert md["sampled"] == rand_port["n_targets_sampled"]
        assert md["sampled"] > 0
    assert ports["spy_buy_hold"]["initial_equity"] == pytest.approx(100_000.0)

    # Comparisons & multiplicity
    comps = res["comparisons"]
    assert "any_signal__spot_long_perp_short" in comps["vs_spy"]
    assert comps["vs_spy"]["any_signal__spot_long_perp_short"]["status"] == "ok"
    assert set(comps["two_plus_vs_single"].keys()) == {"long_spot", "spot_long_perp_short", "perp_both"}
    assert set(comps["two_plus_vs_single_daily_utc"].keys()) == {"long_spot", "spot_long_perp_short", "perp_both"}
    assert comps["two_plus_vs_single_daily_utc"]["spot_long_perp_short"]["status"] == "ok"
    assert len(comps["multiplicity"]["vs_spy_primary_two_sided"]) == 9
    assert len(comps["multiplicity"]["two_plus_vs_single_nyse_two_sided"]) == 3

    # Overfitting gates (T = 40 >= 40 so CSCV PBO & DSR both run cleanly)
    ov = res["overfitting"]
    assert ov["n_trials"] == 24
    assert ov["n_total_evaluated"] == 30
    assert ov["cscv_pbo"]["sharpe"]["status"] == "ok"
    assert ov["cscv_pbo"]["log_growth"]["status"] == "ok"
    for obj in ("sharpe", "log_growth"):
        for key in ("n_duplicate_cols_dropped", "n_tail_rows_dropped", "n_is_ties"):
            assert key in ov["cscv_pbo"][obj]
            assert isinstance(ov["cscv_pbo"][obj][key], int)
    assert len(ov["dsr"]) == 6
    dsr_slps = ov["dsr"]["any_signal__spot_long_perp_short"]
    assert dsr_slps["status"] == "ok"
    assert dsr_slps["n_trials"] == 24
    assert isinstance(dsr_slps["autocorr_lag1"], float)
    assert isinstance(dsr_slps["sharpe_lo2002_annualized"], float)
    assert isinstance(dsr_slps["iid_warning"], bool)
    assert dsr_slps["n_non_finite_dropped"] == 0


def test_run_study_full_warmup_window_boundary():
    start = date(2023, 1, 1)
    end = date(2023, 3, 15)  # 74 days -> 3552 slots > 2880 warmup slots
    bars_5m = _make_bars_5m(start, end)
    funding = _make_funding(start, end)
    spy_rows = _make_spy_rows(start, end)
    events_df = _make_synthetic_events(start, end, include_two_plus=True, first_trigger_slot=2950)

    # Inject a bogus trigger inside warmup (slot 100) to confirm it is excluded from active window
    warmup_mask = events_df["open_ms"] == events_df["open_ms"].iloc[200]
    events_df.loc[warmup_mask, ["flow", "flow_group", "direction", "bucket", "event", "votes"]] = [
        "long", "long", "long", "single", True, 1
    ]

    res = d_study.run_study(
        events_df,
        bars_5m,
        funding,
        spy_rows,
        start=start,
        end=end,
        seed=42,
        n_boot=100,
        block_len=3,
    )
    expected_elig = int(datetime(2023, 3, 2, 0, 0, tzinfo=UTC).timestamp()) * 1000
    assert res["window"]["first_eligible_open_ms"] == expected_elig
    assert res["window"]["active_start_date"] == "2023-03-02"
    assert res["window"]["window_start_ms"] >= expected_elig
    # Warmup trigger (slot 100, day 3) must not be counted in active decision accounting
    triggers = events_df[events_df["event"]]
    in_window = triggers["model_available_ms"].between(res["window"]["window_start_ms"], res["window"]["window_end_ms"])
    assert 0 < in_window.sum() < len(triggers)
    assert res["decision_accounting"]["episodes"]["raw_triggers"] == in_window.sum()
    assert res["portfolios"]["single_only__spot_long_perp_short"]["n_trades"] >= 1


def test_development_firewall(tmp_path):
    start = date(2023, 12, 1)
    end = date(2024, 1, 1)
    bars_5m = _make_bars_5m(start, end)
    funding = _make_funding(start, end)
    spy_rows = _make_spy_rows(start, end)
    events_df = _make_synthetic_events(start, end, include_two_plus=False, first_trigger_slot=80)

    with pytest.raises(ValueError, match="development dates through 2023"):
        d_study.run_study(
            events_df, bars_5m, funding, spy_rows, start=start, end=end, n_boot=50, block_len=3,
        )

    res = d_study.run_study(
        events_df, bars_5m, funding, spy_rows, start=start, end=end, allow_eval=True, n_boot=50, block_len=3,
    )
    assert res["window"]["end"] == "2024-01-01"

    # Also test run_and_save firewall from event manifest
    run_dir = tmp_path / "events" / "bad"
    run_dir.mkdir(parents=True)
    events_df.to_parquet(run_dir / "events.parquet", index=False)
    (run_dir / "manifest.json").write_text(
        json.dumps({"start": start.isoformat(), "end": end.isoformat(), "archive_cutoff_ms": 1_710_000_000_000})
    )
    with pytest.raises(ValueError, match="development dates through 2023"):
        d_study.run_and_save(tmp_path, run_dir)


def test_zero_two_plus_edge_case():
    start = date(2023, 5, 1)
    end = date(2023, 6, 28)
    bars_5m = _make_bars_5m(start, end)
    funding = _make_funding(start, end)
    spy_rows = _make_spy_rows(start, end)
    events_df = _make_synthetic_events(start, end, include_two_plus=False, first_trigger_slot=80)
    assert int(events_df["two_plus"].sum()) == 0

    res = d_study.run_study(
        events_df,
        bars_5m,
        funding,
        spy_rows,
        start=start,
        end=end,
        seed=42,
        n_boot=200,
        block_len=5,
    )
    res.pop("_frames")
    json.dumps(res, allow_nan=False)

    assert res["decision_accounting"]["episodes"]["buckets"]["two_plus"]["raw_triggers"] == 0
    assert res["decision_accounting"]["episodes"]["buckets"]["two_plus"]["inconclusive_sample"] is True

    assert res["portfolios"]["two_plus__spot_long_perp_short"]["n_trades"] == 0
    assert res["portfolios"]["matched_random_two_plus_slps"]["n_trades"] == 0
    assert res["portfolios"]["matched_random_two_plus_slps"]["match_diagnostics"]["sampled"] == 0

    assert res["comparisons"]["vs_spy"]["two_plus__spot_long_perp_short"]["status"] == "inconclusive"
    assert res["comparisons"]["two_plus_vs_single"]["spot_long_perp_short"]["status"] == "inconclusive"
    assert res["comparisons"]["two_plus_vs_single_daily_utc"]["spot_long_perp_short"]["status"] == "inconclusive"

    ov = res["overfitting"]
    assert ov["dsr"]["two_plus__long_spot"]["status"] == "inconclusive"
    assert ov["dsr"]["two_plus__spot_long_perp_short"]["status"] == "inconclusive"
    assert ov["cscv_pbo_two_plus"]["sharpe"]["status"] == "inconclusive"
    assert ov["cscv_pbo_two_plus"]["sharpe"]["n_duplicate_cols_dropped"] == 0
    assert "two_plus__spot_long_perp_short" in ov["dropped_zero_variance_columns"]


def _commit_synthetic_archive(root: Path, start: date, end: date, bars_5m, spy_rows, cutoff_ms: int) -> None:
    """Populate a complete pinned archive under root for run_and_save testing."""
    # 1. Binance 5m spot & perp + 30m references per UTC day
    cur = start
    while cur <= end:
        day_s = cur.isoformat()
        day_ms = _day_start_ms(cur)
        for sym in ("BTCUSDT", "ETHUSDT"):
            for kind in ("spot", "perp"):
                df = bars_5m[(sym, kind)]
                day_df = df[(df.index >= day_ms) & (df.index < day_ms + DAY_MS)]
                rows = [
                    {
                        "event_ms": int(ts),
                        "end_ms": int(r["end_ms"]),
                        "open": float(r["open"]),
                        "high": float(r["high"]),
                        "low": float(r["low"]),
                        "close": float(r["close"]),
                        "volume": float(r["volume"]),
                        "taker_buy": float(r["taker_buy"]),
                    }
                    for ts, r in day_df.iterrows()
                ]
                folder = root / "binance" / sym / kind / day_s
                d_archive.commit(folder, f"{sym}-{kind}-{day_s}".encode(), rows, cutoff_ms, symbol=sym, venue="binance")

                # Build matching 30m reference CSV zip for d_collect.verify_half_hours
                d_archive.commit(
                    folder / "reference",
                    _zip_30m_reference(rows),
                    [{"event_ms": rows[0]["event_ms"], "end_ms": rows[-1]["end_ms"]}],
                    cutoff_ms,
                    symbol=sym,
                    venue="binance",
                    role="reference",
                )
        cur += timedelta(days=1)

    # 2. Monthly 8h funding snapshots (d_sim._load_funding_for_symbol checks full calendar month completeness)
    cur_m = date(start.year, start.month, 1)
    end_m = date(end.year, end.month, 1)
    while cur_m <= end_m:
        next_m = date(cur_m.year + (cur_m.month // 12), (cur_m.month % 12) + 1, 1)
        m_start_ms = _day_start_ms(cur_m)
        m_end_ms = _day_start_ms(next_m)
        m_str = cur_m.strftime("%Y-%m")
        slots = range(m_start_ms, m_end_ms, EIGHT_HOURS_MS)
        for sym in ("BTCUSDT", "ETHUSDT"):
            f_rows = [
                {
                    "event_ms": int(s),
                    "end_ms": int(s),
                    "rate": 0.0001,
                }
                for s in slots
            ]
            d_archive.commit(
                root / "binance" / sym / "funding" / m_str,
                f"{sym}-funding-{m_str}".encode(),
                f_rows,
                cutoff_ms,
                symbol=sym,
                venue="binance",
            )
        cur_m = next_m

    # 3. SPY snapshot
    d_archive.commit(
        root / "spy" / f"{start}-{end}",
        json.dumps(spy_rows, sort_keys=True).encode(),
        spy_rows,
        cutoff_ms,
        venue="nyse_arca",
        symbol="SPY",
        contract="etf",
        units="USD",
        interval="1d",
        source="synthetic:SPY",
    )


def test_run_and_save_and_cli_end_to_end(tmp_path):
    start = date(2023, 5, 1)
    end = date(2023, 5, 24)
    cutoff_ms = _day_start_ms(date(2023, 6, 1))

    bars_5m = _make_bars_5m(start, end)
    spy_rows = _make_spy_rows(start, end)
    events_df = _make_synthetic_events(start, end, include_two_plus=True, first_trigger_slot=80)

    _commit_synthetic_archive(tmp_path, start, end, bars_5m, spy_rows, cutoff_ms)

    event_run_dir = tmp_path / "events" / f"{start}-{end}-{cutoff_ms}"
    event_run_dir.mkdir(parents=True)
    ev_parquet = event_run_dir / "events.parquet"
    events_df.to_parquet(ev_parquet, index=False)
    (event_run_dir / "manifest.json").write_text(
        json.dumps({
            "start": start.isoformat(),
            "end": end.isoformat(),
            "archive_cutoff_ms": cutoff_ms,
            "output_hash": d_archive.digest(ev_parquet.read_bytes()),
        })
    )

    out_dir = d_study.run_and_save(
        tmp_path,
        event_run_dir,
        spy_cutoff_ms=cutoff_ms,
        n_boot=100,
        block_len=3,
        seed=42,
    )
    assert out_dir.parent == tmp_path / "studies"
    for fname in ("study_results.json", "returns_matrix.csv", "equity_curves.csv", "manifest.json"):
        assert (out_dir / fname).is_file()

    study_json = json.loads((out_dir / "study_results.json").read_text())
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["archive_cutoff_ms"] == cutoff_ms
    assert manifest["spy_cutoff_ms"] == cutoff_ms
    assert set(manifest["files"].keys()) == {
        "d_bars.py", "d_events.py", "d_funding.py", "d_votes.py",
        "d_spy.py", "d_sim.py", "d_stats.py", "d_study.py", "candidate_d_dev_registry.md",
    }
    for fname, expected_hash in manifest["outputs"].items():
        assert d_archive.digest((out_dir / fname).read_bytes()) == expected_hash
    assert study_json["window"]["n_spy_sessions"] == len(spy_rows)

    ret_csv = pd.read_csv(out_dir / "returns_matrix.csv", index_col="timestamp_ms")
    eq_csv = pd.read_csv(out_dir / "equity_curves.csv", index_col="timestamp_ms")
    assert len(eq_csv) == len(spy_rows)
    assert len(ret_csv) == len(spy_rows) - 1

    # CLI main() with explicit --out-dir
    cli_out = tmp_path / "custom_study_out"
    rc = d_study.main([
        str(event_run_dir),
        "--root", str(tmp_path),
        "--out-dir", str(cli_out),
        "--spy-cutoff", str(cutoff_ms),
        "--n-boot", "50",
        "--block-len", "3",
        "--seed", "7",
    ])
    assert rc == 0
    assert (cli_out / "study_results.json").is_file()
    assert (cli_out / "manifest.json").is_file()
