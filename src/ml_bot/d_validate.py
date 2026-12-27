"""Validate Candidate D decision tables produced by ``d_events.build``.

Pure and offline: no I/O, no clock access, and the input is not mutated.
Every violation raises ``ValueError``.
"""

from __future__ import annotations

import calendar
import math
import numbers
from datetime import date, datetime

import numpy as np
import pandas as pd

from .d_votes import VALID, decide, transition

__all__ = ["validate"]

STEP_MS = 1_800_000
DAY_MS = 86_400_000
SLOTS_PER_DAY = 48
MODEL_DELAY_MS = 300_000
WARMUP_SLOTS = 2880
SYMBOLS = ("BTCUSDT", "ETHUSDT")

_DIRECTIONAL = frozenset({"long", "short"})
_REQUIRED_COLUMNS = (
    "open_ms",
    "end_ms",
    "model_available_ms",
    "symbol",
    "flow",
    "absorption",
    "release",
    "cross",
    "flow_group",
    "direction",
    "votes",
    "bucket",
    "event",
    "reason", "positioning", "buildup", "sequence", "two_plus",
)


def _coerce_date(value, name):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raise ValueError(f"{name} must be a datetime.date, got {value!r}")


def _as_int(value, column):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{column} must be an integer, got {value!r}")
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        if math.isfinite(number) and number.is_integer():
            return int(number)
    raise ValueError(f"{column} must be an integer, got {value!r}")


def _as_bool(value, column):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, numbers.Integral) or isinstance(value, numbers.Real):
        integer = _as_int(value, column)
        if integer in (0, 1):
            return bool(integer)
    raise ValueError(f"{column} must be boolean, got {value!r}")


def validate(table: pd.DataFrame, start: date, end: date) -> None:
    """Raise ``ValueError`` unless ``table`` is a valid ``d_events.build`` output.

    Checks, per symbol (``BTCUSDT`` and ``ETHUSDT``): exactly 48 aligned
    half-hour slots for every UTC day from ``start`` through ``end``
    inclusive, no duplicates and no rows outside that range,
    ``end_ms == open_ms + 1800000`` and
    ``model_available_ms == end_ms + 300000``, votes/bucket/direction/
    flow_group recomputed with ``d_votes.decide(flow, absorption,
    release, cross)``, and event/reason following ``d_votes.transition``
    from the previous slot of the same asset.  No directional state is
    permitted in an asset's first 2880 slots.
    """
    start_day = _coerce_date(start, "start")
    end_day = _coerce_date(end, "end")
    if start_day > end_day:
        raise ValueError(f"start {start_day} must be on or before end {end_day}")

    if not isinstance(table, pd.DataFrame):
        raise ValueError(f"table must be a pandas DataFrame, got {type(table).__name__}")
    if table.columns.has_duplicates:
        raise ValueError("table must not contain duplicate columns")
    missing = [column for column in _REQUIRED_COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    symbols_raw = table["symbol"].tolist()
    opens = [_as_int(value, "open_ms") for value in table["open_ms"].tolist()]
    ends = [_as_int(value, "end_ms") for value in table["end_ms"].tolist()]
    model_available = [
        _as_int(value, "model_available_ms") for value in table["model_available_ms"].tolist()
    ]
    votes = [_as_int(value, "votes") for value in table["votes"].tolist()]
    events = [_as_bool(value, "event") for value in table["event"].tolist()]

    indices_by_symbol = {symbol: [] for symbol in SYMBOLS}
    for index, symbol in enumerate(symbols_raw):
        if not isinstance(symbol, str) or symbol not in SYMBOLS:
            raise ValueError(
                f"invalid symbol {symbol!r} at row {index}: "
                f"expected one of {list(SYMBOLS)}"
            )
        indices_by_symbol[symbol].append(index)

    seen = set()
    for symbol, open_ms in zip(symbols_raw, opens, strict=True):
        key = (symbol, open_ms)
        if key in seen:
            raise ValueError(f"duplicate (symbol, open_ms) row for {symbol} at open_ms={open_ms}")
        seen.add(key)

    start_ms = calendar.timegm(start_day.timetuple()) * 1000
    days = (end_day - start_day).days + 1
    end_exclusive_ms = start_ms + days * DAY_MS

    for symbol, open_ms in zip(symbols_raw, opens, strict=True):
        if open_ms < start_ms:
            raise ValueError(
                f"row for {symbol} at open_ms={open_ms} is before start {start_day}"
            )
        if open_ms >= end_exclusive_ms:
            raise ValueError(
                f"future row for {symbol} at open_ms={open_ms} is after end {end_day}"
            )
        if open_ms % STEP_MS != 0:
            raise ValueError(
                f"open_ms={open_ms} for {symbol} is not aligned to the "
                f"{STEP_MS} ms half-hour grid"
            )

    for symbol, open_ms, end_ms, available_ms in zip(
        symbols_raw, opens, ends, model_available, strict=True
    ):
        expected_end = open_ms + STEP_MS
        if end_ms != expected_end:
            raise ValueError(
                f"end_ms mismatch for {symbol} at open_ms={open_ms}: "
                f"got {end_ms}, expected open_ms+{STEP_MS}={expected_end}"
            )
        expected_available = end_ms + MODEL_DELAY_MS
        if available_ms != expected_available:
            raise ValueError(
                f"model_available_ms mismatch for {symbol} at open_ms={open_ms}: "
                f"got {available_ms}, expected end_ms+{MODEL_DELAY_MS}={expected_available}"
            )

    sorted_indices = {
        symbol: sorted(indices, key=lambda index: opens[index])
        for symbol, indices in indices_by_symbol.items()
    }
    expected_opens = list(range(start_ms, end_exclusive_ms, STEP_MS))
    for symbol in SYMBOLS:
        symbol_opens = [opens[index] for index in sorted_indices[symbol]]
        if symbol_opens != expected_opens:
            detail = ""
            for slot, (got, expected) in enumerate(zip(symbol_opens, expected_opens, strict=False)):
                if got != expected:
                    detail = f"; first mismatch at slot {slot}: got {got}, expected {expected}"
                    break
            raise ValueError(
                f"{symbol} must have exactly {SLOTS_PER_DAY} half-hour slots per UTC day "
                f"from {start_day} through {end_day}: "
                f"expected {len(expected_opens)} slots, got {len(symbol_opens)}{detail}"
            )

    flows = table["flow"].tolist()
    absorptions = table["absorption"].tolist()
    releases = table["release"].tolist()
    crosses = table["cross"].tolist()
    flow_groups = table["flow_group"].tolist()
    directions = table["direction"].tolist()
    buckets = table["bucket"].tolist()
    reasons = table["reason"].tolist()
    positioning = table["positioning"].tolist()
    buildup = table["buildup"].tolist()
    sequence = table["sequence"].tolist()

    two_plus = [_as_bool(x, "two_plus") for x in table["two_plus"]]
    for symbol in SYMBOLS:
        previous = None
        prior = []
        for slot, index in enumerate(sorted_indices[symbol]):
            open_ms = opens[index]
            for column, values in (("buildup", buildup), ("sequence", sequence)):
                if values is not None:
                    value = values[index]
                    if not isinstance(value, str) or value not in VALID:
                        raise ValueError(
                            f"{column} must be one of {sorted(VALID)} for {symbol} "
                            f"at open_ms={open_ms}, got {value!r}"
                        )
            try:
                expected = decide(flows[index], absorptions[index], releases[index], crosses[index])
            except ValueError as exc:
                raise ValueError(
                    f"invalid flow/absorption/release/cross for {symbol} "
                    f"at open_ms={open_ms}: {exc}"
                ) from exc

            if positioning[index] != expected["positioning"]:
                raise ValueError(
                    f"positioning mismatch for {symbol} at open_ms={open_ms}: "
                    f"got {positioning[index]!r}, expected {expected['positioning']!r}"
                )
            for field, actual in (
                ("flow_group", flow_groups[index]),
                ("direction", directions[index]),
                ("bucket", buckets[index]),
            ):
                if actual != expected[field]:
                    raise ValueError(
                        f"{field} mismatch for {symbol} at open_ms={open_ms}: "
                        f"got {actual!r}, expected {expected[field]!r}"
                    )
            if votes[index] != expected["votes"]:
                raise ValueError(
                    f"votes mismatch for {symbol} at open_ms={open_ms}: "
                    f"got {votes[index]!r}, expected {expected['votes']!r}"
                )

            if slot < WARMUP_SLOTS and expected["direction"] in _DIRECTIONAL:
                raise ValueError(
                    f"directional state in first {WARMUP_SLOTS} slots for {symbol} "
                    f"at slot {slot} (open_ms={open_ms}): direction={expected['direction']!r}"
                )

            current = {
                "flow_group": expected["flow_group"],
                "positioning": expected["positioning"],
                "cross": expected["cross"],
                "direction": expected["direction"],
            }
            expected_event = transition(previous, current)
            if events[index] != expected_event:
                raise ValueError(
                    f"event mismatch for {symbol} at open_ms={open_ms}: "
                    f"got {events[index]!r}, expected {expected_event!r}"
                )
            expected_reason = (
                "trigger"
                if expected_event
                else "repeat"
                if expected["votes"]
                else expected["bucket"]
            )
            if reasons[index] != expected_reason:
                raise ValueError(
                    f"reason mismatch for {symbol} at open_ms={open_ms}: "
                    f"got {reasons[index]!r}, expected {expected_reason!r}"
                )
            if two_plus[index] != (expected["votes"] >= 2):
                raise ValueError(f"two_plus mismatch at {symbol} {open_ms}")
            release = releases[index]
            tag = "unavailable"
            if len(prior) == 4 and "unavailable" not in prior and release != "unavailable":
                tag = release if release in _DIRECTIONAL and release in prior else "neutral"
            if sequence[index] != tag:
                raise ValueError(f"sequence mismatch at {symbol} {open_ms}")
            prior = (prior + [buildup[index]])[-4:]
            previous = current
