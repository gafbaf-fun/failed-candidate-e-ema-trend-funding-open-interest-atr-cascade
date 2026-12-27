"""Offline tests for Candidate D SPY total-return benchmark archive."""
from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from unittest.mock import patch

import pandas as pd
import pytest

from ml_bot import d_archive, d_spy


def _make_sample_rows() -> list[dict]:
    """Synthetic 4-day SPY series with row-0 dividend ignored and Day-1/Day-3 DRIP."""
    # Choose adj_close backward from final day (no dividends after day 3)
    # Day 0: close=100, div=2.0 (ignored at entry close)
    # Day 1: close=102, div=1.0 -> shares = 1 + 1/102 = 103/102
    # Day 2: close=105, div=0.0 -> shares = 103/102
    # Day 3: close=104, div=0.5 -> shares = (103/102) * (1 + 0.5/104) = (103/102) * (104.5/104)
    f3 = 1.0
    f2 = f3 * (104.0 / 104.5)
    f1 = f2
    f0 = f1 * (102.0 / 103.0)
    return [
        {
            "date": "2023-06-15",
            "open": 99.0,
            "high": 101.0,
            "low": 98.5,
            "close": 100.0,
            "adj_close": 100.0 * f0,
            "dividend": 2.0,
        },
        {
            "date": "2023-06-16",
            "open": 100.5,
            "high": 103.0,
            "low": 100.0,
            "close": 102.0,
            "adj_close": 102.0 * f1,
            "dividend": 1.0,
        },
        {
            "date": "2023-07-03",  # EDT early close
            "open": 103.0,
            "high": 106.0,
            "low": 102.5,
            "close": 105.0,
            "adj_close": 105.0 * f2,
            "dividend": 0.0,
        },
        {
            "date": "2023-11-24",  # EST early close
            "open": 103.5,
            "high": 105.0,
            "low": 103.0,
            "close": 104.0,
            "adj_close": 104.0 * f3,
            "dividend": 0.5,
        },
    ]


def _make_contiguous_rows(
    start: date,
    end: date,
    *,
    dividends: dict[date, float] | None = None,
) -> list[dict]:
    """Generate a contiguous NYSE-session OHLC + DRIP adj_close series."""
    sessions = d_spy.expected_nyse_sessions(start, end)
    div_map = dividends or {}
    closes = [100.0 + 0.5 * i for i in range(len(sessions))]
    divs = [float(div_map.get(d, 0.0)) for d in sessions]

    factors = [1.0] * len(sessions)
    for i in range(len(sessions) - 2, -1, -1):
        factors[i] = factors[i + 1] * (closes[i + 1] / (closes[i + 1] + divs[i + 1]))

    rows: list[dict] = []
    for i, d in enumerate(sessions):
        c = closes[i]
        rows.append({
            "date": d.isoformat(),
            "open": c - 0.5,
            "high": c + 1.0,
            "low": c - 1.0,
            "close": c,
            "adj_close": c * factors[i],
            "dividend": divs[i],
        })
    return rows


def test_nyse_close_ms_dst_and_early_closes():
    # Regular EDT session (16:00 EDT == 20:00 UTC)
    ms_edt, early_edt = d_spy.nyse_close_ms(date(2023, 7, 5))
    assert early_edt is False
    assert datetime.fromtimestamp(ms_edt / 1000, UTC) == datetime(2023, 7, 5, 20, 0, tzinfo=UTC)

    # Regular EST session (16:00 EST == 21:00 UTC)
    ms_est, early_est = d_spy.nyse_close_ms(date(2023, 11, 27))
    assert early_est is False
    assert datetime.fromtimestamp(ms_est / 1000, UTC) == datetime(2023, 11, 27, 21, 0, tzinfo=UTC)

    # Spring DST boundary (2023-03-10 EST -> 21:00 UTC, 2023-03-13 EDT -> 20:00 UTC)
    ms_pre_spring, _ = d_spy.nyse_close_ms(date(2023, 3, 10))
    ms_post_spring, _ = d_spy.nyse_close_ms(date(2023, 3, 13))
    assert datetime.fromtimestamp(ms_pre_spring / 1000, UTC).hour == 21
    assert datetime.fromtimestamp(ms_post_spring / 1000, UTC).hour == 20

    # Early close in EDT (2023-07-03 -> 13:00 EDT == 17:00 UTC)
    ms_early_edt, is_early = d_spy.nyse_close_ms(date(2023, 7, 3))
    assert is_early is True
    assert datetime.fromtimestamp(ms_early_edt / 1000, UTC) == datetime(2023, 7, 3, 17, 0, tzinfo=UTC)

    # Early close in EST (2023-11-24 -> 13:00 EST == 18:00 UTC)
    ms_early_est, is_early = d_spy.nyse_close_ms(date(2023, 11, 24))
    assert is_early is True
    assert datetime.fromtimestamp(ms_early_est / 1000, UTC) == datetime(2023, 11, 24, 18, 0, tzinfo=UTC)

    # All 15 configured early-close dates are recognized
    assert len(d_spy.NYSE_EARLY_CLOSES) == 15
    for d in d_spy.NYSE_EARLY_CLOSES:
        _, flag = d_spy.nyse_close_ms(d)
        assert flag is True

    # Weekends rejected
    with pytest.raises(ValueError, match="weekend"):
        d_spy.nyse_close_ms(date(2023, 7, 8))
    with pytest.raises(ValueError, match="weekend"):
        d_spy.nyse_close_ms(date(2023, 7, 9))

    # NYSE holidays rejected
    for holiday in (
        date(2020, 4, 10),
        date(2021, 12, 24),
        date(2022, 6, 20),
        date(2023, 6, 19),
        date(2023, 7, 4),
        date(2024, 1, 1),
        date(2025, 1, 9),
        date(2026, 7, 3),
        date(2027, 12, 24),
    ):
        with pytest.raises(ValueError, match="holiday"):
            d_spy.nyse_close_ms(holiday)


def test_expected_nyse_sessions_calendar():
    sessions = d_spy.expected_nyse_sessions(date(2023, 6, 15), date(2023, 7, 5))
    # Excludes weekends, Juneteenth (2023-06-19), and Independence Day (2023-07-04);
    # keeps early close 2023-07-03.
    assert date(2023, 6, 19) not in sessions
    assert date(2023, 7, 4) not in sessions
    assert date(2023, 7, 3) in sessions
    assert len(sessions) == 13

    with pytest.raises(ValueError, match="start must be <= end"):
        d_spy.expected_nyse_sessions(date(2023, 6, 20), date(2023, 6, 15))
    with pytest.raises(ValueError, match="2020-2027"):
        d_spy.expected_nyse_sessions(date(2019, 12, 31), date(2020, 1, 3))
    with pytest.raises(ValueError, match="2020-2027"):
        d_spy.expected_nyse_sessions(date(2027, 12, 30), date(2028, 1, 3))


def test_build_spy_total_return_drip_and_row0_dividend_ignored():
    rows = _make_sample_rows()
    out = d_spy.build_spy_total_return(rows, check_sessions=False)
    assert len(out) == 4

    expected_keys = {
        "date",
        "event_ms",
        "end_ms",
        "is_early_close",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "dividend",
        "shares",
        "tr_index",
        "adj_tr_index",
        "tr_return",
        "adj_diff",
    }
    assert set(out[0]) == expected_keys

    # Row 0 dividend (2.0) is recorded but NOT credited to shares
    assert out[0]["dividend"] == 2.0
    assert out[0]["shares"] == 1.0
    assert out[0]["tr_index"] == 1.0
    assert out[0]["adj_tr_index"] == 1.0
    assert out[0]["tr_return"] == 0.0
    assert out[0]["adj_diff"] == 0.0
    assert out[0]["is_early_close"] is False
    assert out[0]["event_ms"] == out[0]["end_ms"] == d_spy.nyse_close_ms(date(2023, 6, 15))[0]

    # Row 1 reinvests dividend=1.0 at close=102.0
    exp_shares_1 = 1.0 + 1.0 / 102.0
    exp_tr_1 = (exp_shares_1 * 102.0) / 100.0
    assert out[1]["shares"] == pytest.approx(exp_shares_1, rel=1e-12)
    assert out[1]["tr_index"] == pytest.approx(exp_tr_1, rel=1e-12)
    assert out[1]["tr_return"] == pytest.approx(exp_tr_1 - 1.0, rel=1e-12)
    assert out[1]["adj_diff"] < 1e-12

    # Row 2 (2023-07-03) early close flag and timestamp propagated
    assert out[2]["is_early_close"] is True
    assert out[2]["event_ms"] == d_spy.nyse_close_ms(date(2023, 7, 3))[0]
    exp_tr_2 = (exp_shares_1 * 105.0) / 100.0
    assert out[2]["tr_index"] == pytest.approx(exp_tr_2, rel=1e-12)
    assert out[2]["tr_return"] == pytest.approx(exp_tr_2 / exp_tr_1 - 1.0, rel=1e-12)

    # Row 3 reinvests dividend=0.5 at close=104.0
    exp_shares_3 = exp_shares_1 * (1.0 + 0.5 / 104.0)
    exp_tr_3 = (exp_shares_3 * 104.0) / 100.0
    assert out[3]["is_early_close"] is True
    assert out[3]["shares"] == pytest.approx(exp_shares_3, rel=1e-12)
    assert out[3]["tr_index"] == pytest.approx(exp_tr_3, rel=1e-12)
    assert out[3]["adj_diff"] < 1e-12


def test_build_spy_total_return_catches_double_counted_dividends():
    rows = _make_sample_rows()
    # Passing adj_close as close while keeping non-zero dividends double-counts dividends
    double_counted = [dict(r, close=r["adj_close"], high=max(r["high"], r["adj_close"]), low=min(r["low"], r["adj_close"])) for r in rows]
    with pytest.raises(ValueError, match="adj_diff"):
        d_spy.build_spy_total_return(double_counted, check_sessions=False)


def test_build_spy_total_return_rejects_missing_session():
    contiguous = _make_contiguous_rows(date(2023, 6, 15), date(2023, 6, 22))
    # Drop 2023-06-20 (Tuesday after Juneteenth holiday)
    incomplete = [r for r in contiguous if r["date"] != "2023-06-20"]
    with pytest.raises(ValueError, match="expected NYSE sessions"):
        d_spy.build_spy_total_return(incomplete)


def test_build_spy_total_return_validation():
    with pytest.raises(ValueError, match="non-empty"):
        d_spy.build_spy_total_return([])

    base = {
        "date": "2023-06-15",
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "adj_close": 100.5,
        "dividend": 0.0,
    }
    row2 = {
        "date": "2023-06-16",
        "open": 101.0,
        "high": 102.0,
        "low": 100.0,
        "close": 101.5,
        "adj_close": 101.5,
        "dividend": 0.0,
    }

    # Duplicate dates
    with pytest.raises(ValueError, match="ascending"):
        d_spy.build_spy_total_return([base, dict(base)])

    # Descending dates
    with pytest.raises(ValueError, match="ascending"):
        d_spy.build_spy_total_return([row2, base])

    # Weekend date
    with pytest.raises(ValueError, match="weekend"):
        d_spy.build_spy_total_return([dict(base, date="2023-06-17")])

    # Holiday date
    with pytest.raises(ValueError, match="holiday"):
        d_spy.build_spy_total_return([dict(base, date="2023-06-19")])

    # Invalid OHLC bounds
    with pytest.raises(ValueError, match="bounds"):
        d_spy.build_spy_total_return([dict(base, open=102.0)])
    with pytest.raises(ValueError, match="bounds"):
        d_spy.build_spy_total_return([dict(base, close=98.0)])

    # Non-positive prices
    with pytest.raises(ValueError, match="> 0"):
        d_spy.build_spy_total_return([dict(base, low=0.0)])

    # Negative dividend
    with pytest.raises(ValueError, match="dividend"):
        d_spy.build_spy_total_return([dict(base, dividend=-0.1)])

    # NaN and Inf rejected across fields
    for field in ("open", "high", "low", "close", "adj_close", "dividend"):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            bad_row = dict(base)
            bad_row[field] = bad_val
            with pytest.raises(ValueError):
                d_spy.build_spy_total_return([bad_row])


def test_fetch_spy_yahoo_offline_mock():
    rows = _make_sample_rows()[:2]
    # Add an extra out-of-range row (today_utc) that must be filtered out
    extra_date = date(2023, 6, 20)
    index = pd.DatetimeIndex(
        [
            pd.Timestamp("2023-06-15 00:00:00-04:00"),
            pd.Timestamp("2023-06-16 00:00:00-04:00"),
            pd.Timestamp("2023-06-20 00:00:00-04:00"),
        ],
        name="Date",
    )
    df = pd.DataFrame(
        [
            {
                "Open": rows[0]["open"],
                "High": rows[0]["high"],
                "Low": rows[0]["low"],
                "Close": rows[0]["close"],
                "Adj Close": rows[0]["adj_close"],
                "Volume": 1_000_000,
                "Dividends": rows[0]["dividend"],
                "Stock Splits": 0.0,
            },
            {
                "Open": rows[1]["open"],
                "High": rows[1]["high"],
                "Low": rows[1]["low"],
                "Close": rows[1]["close"],
                "Adj Close": rows[1]["adj_close"],
                "Volume": 1_200_000,
                "Dividends": rows[1]["dividend"],
                "Stock Splits": 0.0,
            },
            {
                "Open": 102.0,
                "High": 103.0,
                "Low": 101.0,
                "Close": 102.5,
                "Adj Close": 102.5,
                "Volume": 900_000,
                "Dividends": 0.0,
                "Stock Splits": 0.0,
            },
        ],
        index=index,
    )

    class FakeTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol
            self.calls: list[dict] = []

        def history(self, **kwargs):
            self.calls.append(kwargs)
            return df

    fake = FakeTicker("SPY")
    with patch("ml_bot.d_spy.yf.Ticker", return_value=fake) as ticker_cls:
        payload, normalized, received_ms = d_spy.fetch_spy_yahoo(
            date(2023, 6, 15),
            extra_date,
            today_utc=extra_date,  # excludes 2023-06-20
        )

    ticker_cls.assert_called_once_with("SPY")
    assert fake.calls == [
        {
            "start": "2023-06-15",
            "end": (extra_date + timedelta(days=1)).isoformat(),
            "auto_adjust": False,
            "actions": True,
        }
    ]
    assert isinstance(payload, bytes)
    parsed_raw = json.loads(payload.decode("utf-8"))
    assert [r["date"] for r in parsed_raw] == ["2023-06-15", "2023-06-16"]
    assert [r["date"] for r in normalized] == ["2023-06-15", "2023-06-16"]
    assert isinstance(received_ms, int) and received_ms > 0


def test_archive_and_load_spy_cutoff_superset_rebase_and_firewall(tmp_path):
    start_full = date(2023, 6, 15)
    end_full = date(2023, 7, 5)
    raw_rows = _make_contiguous_rows(
        start_full,
        end_full,
        dividends={
            date(2023, 6, 15): 2.0,
            date(2023, 6, 16): 1.0,
            date(2023, 7, 5): 0.5,
        },
    )
    all_rows = d_spy.build_spy_total_return(raw_rows)

    t1 = d_archive.now_ms() - 10_000
    t2 = t1 + 5_000
    calls = 0

    def fake_fetcher(s: date, e: date):
        nonlocal calls
        calls += 1
        version_rows = [dict(r) for r in all_rows]
        if calls == 2:
            # Revision on refresh: slightly alter open on day 0
            version_rows[0]["open"] = 99.75
        payload = json.dumps(
            [{"date": r["date"], "rev": calls} for r in version_rows],
            sort_keys=True,
        ).encode("utf-8")
        ts = t1 if calls == 1 else t2
        return payload, version_rows, ts

    # First archive writes v1 at t1; second call with refresh=False skips fetcher
    snap1 = d_spy.archive_spy(tmp_path, start_full, end_full, fetcher=fake_fetcher)
    assert snap1 == tmp_path / "spy" / f"{start_full}-{end_full}" / str(t1)
    assert d_spy.archive_spy(tmp_path, start_full, end_full, fetcher=fake_fetcher) == snap1
    assert calls == 1

    # Verify manifest attributes
    manifest = json.loads((snap1 / "manifest.json").read_text())
    assert manifest["venue"] == "nyse_arca"
    assert manifest["symbol"] == "SPY"
    assert manifest["contract"] == "etf"
    assert manifest["units"] == "USD"
    assert manifest["interval"] == "1d"
    assert manifest["source"] == "yfinance:SPY"

    # Refresh=True writes v2 at t2
    snap2 = d_spy.archive_spy(tmp_path, start_full, end_full, refresh=True, fetcher=fake_fetcher)
    assert snap2 == tmp_path / "spy" / f"{start_full}-{end_full}" / str(t2)
    assert calls == 2

    # As-of cutoff selection
    with pytest.raises(FileNotFoundError):
        d_spy.load_spy(tmp_path, start_full, end_full, t1 - 1)

    rows_t1, prov_t1 = d_spy.load_spy(tmp_path, start_full, end_full, t1)
    assert prov_t1["received_ms"] == t1
    assert prov_t1["match"] == "exact"
    assert rows_t1[0]["open"] == 99.5

    rows_t2, prov_t2 = d_spy.load_spy(tmp_path, start_full, end_full, t2)
    assert prov_t2["received_ms"] == t2
    assert prov_t2["match"] == "exact"
    assert rows_t2[0]["open"] == 99.75

    # Superset slicing starting at row 1 (which itself had dividend=1.0) re-bases cleanly to 1.0
    sub_start = date(2023, 6, 16)
    sub_end = date(2023, 7, 5)
    sub_rows, sub_prov = d_spy.load_spy(tmp_path, sub_start, sub_end, t2)
    assert sub_prov["match"] == "superset"
    assert [r["date"] for r in sub_rows] == [
        d.isoformat() for d in d_spy.expected_nyse_sessions(sub_start, sub_end)
    ]
    assert sub_rows[0]["dividend"] == 1.0
    assert sub_rows[0]["shares"] == 1.0
    assert sub_rows[0]["tr_index"] == 1.0
    assert sub_rows[0]["adj_tr_index"] == 1.0
    assert sub_rows[0]["tr_return"] == 0.0
    assert sub_rows[0]["adj_diff"] == 0.0

    # Row 1 of slice (2023-06-20, dividend=0) -> tr_index = close_1 / close_0
    assert sub_rows[1]["date"] == "2023-06-20"
    assert sub_rows[1]["tr_index"] == pytest.approx(sub_rows[1]["close"] / sub_rows[0]["close"], rel=1e-12)
    assert sub_rows[1]["adj_tr_index"] == pytest.approx(sub_rows[1]["close"] / sub_rows[0]["close"], rel=1e-12)
    assert sub_rows[1]["adj_diff"] < 1e-12

    # Last row of slice (2023-07-05, dividend=0.5) -> shares = 1 + 0.5 / close[-1]
    exp_sub_shares = 1.0 + 0.5 / sub_rows[-1]["close"]
    exp_sub_tr = (exp_sub_shares * sub_rows[-1]["close"]) / sub_rows[0]["close"]
    assert sub_rows[-1]["shares"] == pytest.approx(exp_sub_shares, rel=1e-12)
    assert sub_rows[-1]["tr_index"] == pytest.approx(exp_sub_tr, rel=1e-12)
    assert sub_rows[-1]["tr_return"] == pytest.approx(
        exp_sub_tr / sub_rows[-2]["tr_index"] - 1.0,
        rel=1e-12,
    )
    assert sub_rows[-1]["adj_diff"] < 1e-12

    # Development-only firewall rejects >= 2024-01-01 unless allow_eval=True
    eval_rows = d_spy.build_spy_total_return([
        {
            "date": "2024-01-02",
            "open": 470.0,
            "high": 475.0,
            "low": 469.0,
            "close": 472.0,
            "adj_close": 472.0,
            "dividend": 0.0,
        }
    ])
    t3 = d_archive.now_ms() - 100
    d_spy.archive_spy(
        tmp_path,
        date(2024, 1, 2),
        date(2024, 1, 2),
        fetcher=lambda s, e: (b"eval", eval_rows, t3),
    )
    with pytest.raises(ValueError, match="allow_eval"):
        d_spy.load_spy(tmp_path, date(2024, 1, 2), date(2024, 1, 2), t3)

    eval_loaded, eval_prov = d_spy.load_spy(
        tmp_path,
        date(2024, 1, 2),
        date(2024, 1, 2),
        t3,
        allow_eval=True,
    )
    assert len(eval_loaded) == 1
    assert eval_prov["match"] == "exact"

    # Cutoff validation: rejects bool, negative, and future cutoff_ms
    with pytest.raises(ValueError, match="cutoff_ms"):
        d_spy.load_spy(tmp_path, start_full, end_full, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cutoff_ms"):
        d_spy.load_spy(tmp_path, start_full, end_full, -1)
    with pytest.raises(ValueError, match="cutoff_ms"):
        d_spy.load_spy(tmp_path, start_full, end_full, d_archive.now_ms() + 60_000)


def test_rebase_and_load_spy_rejects_corrupted_superset_adj_diff(tmp_path):
    start_full = date(2023, 6, 15)
    end_full = date(2023, 6, 22)
    rows = d_spy.build_spy_total_return(
        _make_contiguous_rows(
            start_full,
            end_full,
            dividends={date(2023, 6, 20): 2.0},
        )
    )
    # Corrupt the snapshot after build: double-count dividend by replacing close with adj_close
    corrupted = [dict(r) for r in rows]
    corrupted[2]["adj_close"] = corrupted[2]["adj_close"] * 1.05

    with pytest.raises(ValueError, match="adj_diff"):
        d_spy._rebase_rows(corrupted, date(2023, 6, 16), date(2023, 6, 22))

    ts = d_archive.now_ms() - 1_000
    d_spy.archive_spy(
        tmp_path,
        start_full,
        end_full,
        fetcher=lambda s, e: (b"corrupt", corrupted, ts),
    )
    with pytest.raises(ValueError, match="adj_diff"):
        d_spy.load_spy(tmp_path, date(2023, 6, 16), date(2023, 6, 22), ts)

    # Custom tol is passed cleanly through load_spy
    loaded, _ = d_spy.load_spy(tmp_path, date(2023, 6, 16), date(2023, 6, 22), ts, tol=0.10)
    assert loaded[1]["adj_diff"] > 0.005


def test_load_spy_weekend_and_holiday_start_boundaries(tmp_path):
    start_full = date(2023, 6, 15)
    end_full = date(2023, 7, 5)
    rows = d_spy.build_spy_total_return(
        _make_contiguous_rows(
            start_full,
            end_full,
            dividends={date(2023, 6, 20): 1.25},
        )
    )
    ts = d_archive.now_ms() - 1_000
    d_spy.archive_spy(
        tmp_path,
        start_full,
        end_full,
        fetcher=lambda s, e: (b"full", rows, ts),
    )

    # Start on Saturday (2023-06-17), end on Independence Day holiday (2023-07-04)
    weekend_rows, prov = d_spy.load_spy(tmp_path, date(2023, 6, 17), date(2023, 7, 4), ts)
    assert prov["match"] == "superset"
    assert [r["date"] for r in weekend_rows] == [
        d.isoformat() for d in d_spy.expected_nyse_sessions(date(2023, 6, 17), date(2023, 7, 4))
    ]
    assert weekend_rows[0]["date"] == "2023-06-20"
    assert weekend_rows[-1]["date"] == "2023-07-03"
    # Entry row (2023-06-20) has dividend=1.25 which must NOT be credited on entry close
    assert weekend_rows[0]["dividend"] == 1.25
    assert weekend_rows[0]["shares"] == 1.0
    assert weekend_rows[0]["tr_index"] == 1.0
    assert weekend_rows[0]["tr_return"] == 0.0

    # Start directly on Juneteenth holiday (2023-06-19)
    holiday_rows, _ = d_spy.load_spy(tmp_path, date(2023, 6, 19), date(2023, 6, 23), ts)
    assert [r["date"] for r in holiday_rows] == [
        "2023-06-20",
        "2023-06-21",
        "2023-06-22",
        "2023-06-23",
    ]


def test_archive_spy_rejects_open_end_date_and_incomplete_range(tmp_path):
    # Open end date (>= today_utc) rejected when using default fetcher
    with pytest.raises(ValueError, match="closed UTC date before today"):
        d_spy.archive_spy(
            tmp_path,
            date(2023, 6, 15),
            date(2023, 6, 20),
            today_utc=date(2023, 6, 20),
        )
    with pytest.raises(ValueError, match="closed UTC date before today"):
        d_spy.archive_spy(
            tmp_path,
            date(2023, 6, 15),
            date(2023, 6, 21),
            today_utc=date(2023, 6, 20),
        )

    # Incomplete range from fetcher rejected before committing folder
    full_rows = d_spy.build_spy_total_return(
        _make_contiguous_rows(date(2023, 6, 15), date(2023, 6, 21))
    )
    ts = d_archive.now_ms() - 1_000

    # Missing end boundary (2023-06-21)
    with pytest.raises(ValueError, match="expected NYSE sessions"):
        d_spy.archive_spy(
            tmp_path,
            date(2023, 6, 15),
            date(2023, 6, 21),
            fetcher=lambda s, e: (b"missing-end", full_rows[:-1], ts),
        )
    assert not (tmp_path / "spy" / "2023-06-15-2023-06-21").exists()

    # Missing interior session (2023-06-16)
    with pytest.raises(ValueError, match="expected NYSE sessions"):
        d_spy.archive_spy(
            tmp_path,
            date(2023, 6, 15),
            date(2023, 6, 21),
            fetcher=lambda s, e: (
                b"missing-mid",
                [r for r in full_rows if r["date"] != "2023-06-16"],
                ts,
            ),
        )
    assert not (tmp_path / "spy" / "2023-06-15-2023-06-21").exists()

    # Empty rows rejected
    with pytest.raises(ValueError, match="empty"):
        d_spy.archive_spy(
            tmp_path,
            date(2023, 6, 15),
            date(2023, 6, 21),
            fetcher=lambda s, e: (b"empty", [], ts),
        )


def test_cli_backfill_and_audit_offline(tmp_path, capsys):
    rows = d_spy.build_spy_total_return(
        _make_contiguous_rows(
            date(2023, 6, 15),
            date(2023, 7, 5),
            dividends={date(2023, 6, 16): 1.0, date(2023, 7, 5): 0.5},
        )
    )
    ts = d_archive.now_ms() - 1_000

    with patch("ml_bot.d_spy.fetch_spy_yahoo", return_value=(b"cli", rows, ts)) as mock_fetch:
        rc = d_spy.main(["backfill", "2023-06-15", "2023-07-05", "--root", str(tmp_path)])
    mock_fetch.assert_called_once_with(date(2023, 6, 15), date(2023, 7, 5))
    assert rc == 0
    out_backfill = capsys.readouterr().out
    assert "backfill ok:" in out_backfill

    rc_audit = d_spy.main([
        "audit",
        "2023-06-16",
        "2023-07-05",
        "--cutoff",
        str(ts),
        "--root",
        str(tmp_path),
    ])
    assert rc_audit == 0
    out_audit = capsys.readouterr().out
    assert "audit ok:" in out_audit
    assert "match=superset" in out_audit
