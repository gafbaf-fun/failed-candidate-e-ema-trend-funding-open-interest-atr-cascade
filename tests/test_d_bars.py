"""Synthetic tests for aggregating six 5-minute candles into a half-hour bar."""

import copy
import math

import pytest

from ml_bot.d_bars import aggregate

# 2024-01-01T00:00:00Z, aligned to a UTC half-hour.
START_MS = 1704067200000
FIVE_MIN_MS = 300000
HALF_HOUR_MS = 1800000

# (open, high, low, close, volume, taker_buy) for the six 5-minute slots.
VALUES = [
    (100, 110, 95, 105, 10, 6),
    (105, 120, 100, 115, 20, 5),
    (115, 118, 90, 92, 30, 20),
    (92, 99, 85, 98, 40, 10),
    (98, 130, 97, 125, 50, 40),
    (125, 128, 110, 112, 60, 25),
]

EXPECTED = {
    "event_ms": START_MS,
    "end_ms": START_MS + HALF_HOUR_MS,
    "open": 100,
    "high": 130,
    "low": 85,
    "close": 112,
    "volume": 210,
    "taker_buy": 106,
    "delta": 2,  # 2 * 106 - 210
}


def _rows():
    rows = []
    for i, (open_, high, low, close, volume, taker_buy) in enumerate(VALUES):
        event_ms = START_MS + i * FIVE_MIN_MS
        rows.append({
            "event_ms": event_ms,
            "end_ms": event_ms + FIVE_MIN_MS,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "taker_buy": taker_buy,
        })
    return rows


def _mutated(index, key, value):
    rows = _rows()
    rows[index][key] = value
    return rows


def test_aggregates_six_bars():
    result = aggregate(_rows(), START_MS)
    assert result == EXPECTED
    assert list(result) == [
        "event_ms", "end_ms", "open", "high", "low", "close",
        "volume", "taker_buy", "delta",
    ]


def test_unsorted_bars_give_same_result_and_input_untouched():
    rows = _rows()[::-1]
    snapshot = copy.deepcopy(rows)
    assert aggregate(rows, START_MS) == EXPECTED
    assert rows == snapshot


def test_extra_keys_are_ignored():
    rows = _rows()
    for row in rows:
        row.update(symbol="BTCUSDT", venue="binance", payload_hash="x")
    assert aggregate(rows, START_MS) == EXPECTED


def test_zero_volume_bar_is_allowed():
    rows = _mutated(2, "volume", 0)
    rows[2]["taker_buy"] = 0
    result = aggregate(rows, START_MS)
    assert result is not None
    assert result["volume"] == EXPECTED["volume"] - 30
    assert result["taker_buy"] == EXPECTED["taker_buy"] - 20
    assert result["delta"] == 2 * result["taker_buy"] - result["volume"]


@pytest.mark.parametrize("rows", [
    [],
    None,
    "not rows",
    _rows()[:5],
    _rows() + _rows()[:1],
])
def test_wrong_bar_count_returns_none(rows):
    assert aggregate(rows, START_MS) is None


def test_duplicate_slot_returns_none():
    rows = _rows()
    rows[5] = copy.deepcopy(rows[4])
    assert aggregate(rows, START_MS) is None


def test_bar_after_window_returns_none():
    rows = _rows()
    rows[5]["event_ms"] += FIVE_MIN_MS
    rows[5]["end_ms"] += FIVE_MIN_MS
    assert aggregate(rows, START_MS) is None


@pytest.mark.parametrize("start_ms", [
    START_MS + 1,
    START_MS + FIVE_MIN_MS,  # 5-minute aligned but not half-hour aligned
    START_MS + HALF_HOUR_MS // 2,
    float(START_MS),
    True,
    "1704067200000",
    None,
])
def test_misaligned_or_nonint_start_returns_none(start_ms):
    assert aggregate(_rows(), start_ms) is None


def test_start_after_window_returns_none():
    assert aggregate(_rows(), START_MS + HALF_HOUR_MS) is None


@pytest.mark.parametrize("index,key,value", [
    (0, "event_ms", START_MS + 1000),                    # off-grid open
    (0, "event_ms", float(START_MS)),                    # non-integer open
    (0, "event_ms", True),                               # bool is not a timestamp
    (1, "end_ms", START_MS + 2 * FIVE_MIN_MS - 1),       # inclusive close_time style
    (1, "end_ms", START_MS + 3 * FIVE_MIN_MS),           # too long
    (2, "open", 0),
    (2, "open", -1),
    (2, "high", math.inf),
    (2, "low", math.nan),
    (2, "close", "92"),
    (2, "open", True),
    (2, "low", None),
    (0, "high", 94),                                     # below open and low
    (0, "low", 111),                                     # above open and high
    (0, "open", 111),                                    # open above high
    (0, "close", 94),                                    # close below low
    (3, "volume", -1),
    (3, "volume", math.nan),
    (3, "volume", math.inf),
    (3, "taker_buy", -1),
    (3, "taker_buy", 41),                                # exceeds volume of 40
    (3, "taker_buy", math.nan),
    (3, "taker_buy", "10"),
])
def test_malformed_bars_return_none(index, key, value):
    assert aggregate(_mutated(index, key, value), START_MS) is None


@pytest.mark.parametrize("key", [
    "event_ms", "end_ms", "open", "high", "low", "close", "volume", "taker_buy",
])
def test_missing_key_returns_none(key):
    rows = _rows()
    del rows[4][key]
    assert aggregate(rows, START_MS) is None


@pytest.mark.parametrize("bad_row", [None, "bar", [1, 2, 3], 42])
def test_non_dict_row_returns_none(bad_row):
    rows = _rows()
    rows[3] = bad_row
    assert aggregate(rows, START_MS) is None
