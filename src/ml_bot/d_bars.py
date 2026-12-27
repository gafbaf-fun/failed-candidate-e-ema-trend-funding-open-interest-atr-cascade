"""Aggregate six 5-minute candles into one UTC half-hour candle."""

from __future__ import annotations

import math

FIVE_MIN_MS = 300_000
HALF_HOUR_MS = 1_800_000
BARS_PER_HALF_HOUR = HALF_HOUR_MS // FIVE_MIN_MS

_REQUIRED_KEYS = (
    "event_ms",
    "end_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "taker_buy",
)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def aggregate(rows: list[dict], start_ms: int) -> dict | None:
    """Aggregate the six 5-minute candles of one UTC half-hour.

    ``start_ms`` is the epoch-millisecond start of a UTC half-hour and
    ``rows`` holds the 5-minute candles for ``[start_ms, start_ms +
    1_800_000)`` in any order.  Each candle is a dict with ``event_ms``
    and ``end_ms`` (exclusive) timestamps plus ``open``, ``high``,
    ``low``, ``close``, ``volume`` and ``taker_buy``; extra keys (such as
    snapshot metadata) are ignored.

    Returns the half-hour candle with keys ``event_ms``, ``end_ms``,
    ``open``, ``high``, ``low``, ``close``, ``volume``, ``taker_buy``
    and ``delta`` (``2 * taker_buy - volume``), or ``None`` when the
    start is not half-hour aligned or any bar is missing or malformed:
    wrong count, duplicate/gapped/off-grid/non-exclusive times, or
    non-positive/non-finite/inconsistent OHLC, or volume/taker_buy that
    are non-finite or violate ``0 <= taker_buy <= volume``.
    """
    if not _is_int(start_ms) or start_ms % HALF_HOUR_MS:
        return None
    if not isinstance(rows, (list, tuple)) or len(rows) != BARS_PER_HALF_HOUR:
        return None

    bars: list[dict] = []
    for row in rows:
        if not isinstance(row, dict) or any(k not in row for k in _REQUIRED_KEYS):
            return None
        event_ms, end_ms = row["event_ms"], row["end_ms"]
        if (
            not _is_int(event_ms)
            or not _is_int(end_ms)
            or end_ms - event_ms != FIVE_MIN_MS
        ):
            return None
        open_, high, low, close = row["open"], row["high"], row["low"], row["close"]
        if not all(_is_finite_number(v) and v > 0 for v in (open_, high, low, close)):
            return None
        if not (low <= open_ <= high and low <= close <= high):
            return None
        volume, taker_buy = row["volume"], row["taker_buy"]
        if not (_is_finite_number(volume) and _is_finite_number(taker_buy)):
            return None
        if not 0 <= taker_buy <= volume:
            return None
        bars.append(row)

    bars.sort(key=lambda r: r["event_ms"])
    expected_starts = [start_ms + i * FIVE_MIN_MS for i in range(BARS_PER_HALF_HOUR)]
    if [r["event_ms"] for r in bars] != expected_starts:
        return None

    volume = sum(r["volume"] for r in bars)
    taker_buy = sum(r["taker_buy"] for r in bars)
    if not (_is_finite_number(volume) and _is_finite_number(taker_buy)):
        return None

    return {
        "event_ms": start_ms,
        "end_ms": start_ms + HALF_HOUR_MS,
        "open": bars[0]["open"],
        "high": max(r["high"] for r in bars),
        "low": min(r["low"] for r in bars),
        "close": bars[-1]["close"],
        "volume": volume,
        "taker_buy": taker_buy,
        "delta": 2 * taker_buy - volume,
    }
