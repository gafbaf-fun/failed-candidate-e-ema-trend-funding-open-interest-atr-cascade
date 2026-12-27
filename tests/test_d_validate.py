"""Synthetic offline tests for ml_bot.d_validate.validate."""

import calendar
from datetime import date, timedelta

import pandas as pd
import pytest

from ml_bot.d_validate import validate
from ml_bot.d_votes import decide, transition

START = date(2023, 1, 1)
STEP_MS = 1_800_000
SYMBOLS = ("BTCUSDT", "ETHUSDT")


def _ms(day):
    return calendar.timegm(day.timetuple()) * 1000


def make_table(start=START, end=None, state_at=None):
    """Build a table shaped like d_events.build output, computed per asset.

    ``state_at(symbol, slot)`` returns (flow, absorption, release, cross);
    the default is all ``unavailable``.  Derived fields, event and reason
    are recomputed with decide/transition exactly as d_rules.events does.
    """
    if end is None:
        end = start
    days = (end - start).days + 1
    rows = []
    for symbol in SYMBOLS:
        previous = None
        for slot in range(days * 48):
            open_ms = _ms(start) + slot * STEP_MS
            if state_at is None:
                flow = absorption = release = cross = "unavailable"
            else:
                flow, absorption, release, cross = state_at(symbol, slot)
            decided = decide(flow, absorption, release, cross)
            current = {
                key: decided[key]
                for key in ("flow_group", "positioning", "cross", "direction")
            }
            event = transition(previous, current)
            reason = (
                "trigger"
                if event
                else "repeat"
                if decided["votes"]
                else decided["bucket"]
            )
            rows.append(
                dict(
                    open_ms=open_ms,
                    end_ms=open_ms + STEP_MS,
                    flow=flow,
                    absorption=absorption,
                    buildup="unavailable",
                    release=release,
                    sequence="unavailable",
                    flow_group=decided["flow_group"],
                    positioning=decided["positioning"],
                    cross=cross,
                    direction=decided["direction"],
                    votes=decided["votes"],
                    two_plus=decided["votes"] >= 2,
                    bucket=decided["bucket"],
                    event=event,
                    reason=reason,
                    symbol=symbol,
                    model_available_ms=open_ms + STEP_MS + 300_000,
                )
            )
            previous = current
    rows.sort(key=lambda row: (row["open_ms"], row["symbol"]))
    return pd.DataFrame(rows)


def _row_index(table, symbol, slot, start=START):
    open_ms = _ms(start) + slot * STEP_MS
    hits = table.index[(table["symbol"] == symbol) & (table["open_ms"] == open_ms)]
    assert len(hits) == 1
    return hits[0]


def _append(table, row):
    return pd.concat([table, pd.DataFrame([row])], ignore_index=True)


def test_valid_single_day_all_unavailable():
    table = make_table()
    assert len(table) == 96
    assert set(table["reason"]) == {"unavailable"}
    assert validate(table, START, START) is None


def test_valid_multi_day():
    end = START + timedelta(days=2)
    assert validate(make_table(end=end), START, end) is None


def test_valid_row_and_column_order_do_not_matter():
    table = make_table()
    shuffled = table.iloc[::-1].reset_index(drop=True)
    assert validate(shuffled, START, START) is None
    reordered = table[list(reversed(table.columns))]
    assert validate(reordered, START, START) is None


def test_d_rules_events_output_validates():
    from ml_bot.d_rules import events

    sample = dict(
        high=108.0,
        low=102.0,
        close=105.0,
        prior_high=110.0,
        prior_low=100.0,
        spot_flow=0.1,
        perp_flow=0.1,
        q_flow=0.3,
        q_sell=0.5,
        volume4=10.0,
        q_volume=20.0,
        move4=0.001,
        q_small=0.002,
        oi4=0.001,
        q_oi=0.01,
        q_move=0.02,
    )
    end = START + timedelta(days=1)
    opens = list(range(_ms(START), _ms(end) + 86_400_000, STEP_MS))
    frame = pd.DataFrame([sample] * len(opens), index=opens)
    tables = []
    for symbol in SYMBOLS:
        table = pd.DataFrame(events(frame, frame))
        table["two_plus"] = table["votes"] >= 2
        table["symbol"] = symbol
        table["model_available_ms"] = table["end_ms"] + 300_000
        tables.append(table)
    table = pd.concat(tables, ignore_index=True).sort_values(["open_ms", "symbol"])
    assert validate(table, START, end) is None


def test_directional_after_first_2880_slots_with_repeat_and_change():
    def state_at(symbol, slot):
        if symbol != "BTCUSDT":
            return ("unavailable",) * 4
        if slot in (2880, 2881):
            return ("long", "neutral", "neutral", "neutral")
        if slot in (2882, 2883):
            return ("long", "neutral", "long", "neutral")
        if slot == 2884:
            return ("neutral",) * 4
        return ("unavailable",) * 4

    end = START + timedelta(days=60)
    table = make_table(end=end, state_at=state_at)

    first = table.loc[_row_index(table, "BTCUSDT", 2880)]
    assert (first["direction"], first["votes"], first["bucket"]) == ("long", 1, "single")
    assert (first["event"], first["reason"]) == (True, "trigger")

    repeat = table.loc[_row_index(table, "BTCUSDT", 2881)]
    assert (repeat["event"], repeat["reason"]) == (False, "repeat")

    changed = table.loc[_row_index(table, "BTCUSDT", 2882)]
    assert (changed["votes"], changed["bucket"]) == (2, "pair")
    assert (changed["event"], changed["reason"]) == (True, "trigger")

    neutral = table.loc[_row_index(table, "BTCUSDT", 2884)]
    assert (neutral["direction"], neutral["bucket"], neutral["reason"]) == (
        "neutral",
        "neutral",
        "neutral",
    )
    assert validate(table, START, end) is None


@pytest.mark.parametrize("column", ["positioning", "buildup", "sequence", "two_plus"])
def test_required_tags(column):
    with pytest.raises(ValueError, match="missing required"):
        validate(make_table().drop(columns=[column]), START, START)


@pytest.mark.parametrize("column,value", [("two_plus", True), ("sequence", "neutral")])
def test_derived_tag_integrity(column, value):
    table = make_table()
    table.loc[0, column] = value
    with pytest.raises(ValueError, match=column):
        validate(table, START, START)


def test_does_not_mutate_input():
    table = make_table()
    before = table.copy(deep=True)
    validate(table, START, START)
    pd.testing.assert_frame_equal(table, before)


def test_missing_slot_rejected():
    table = make_table().drop(index=[_row_index(make_table(), "BTCUSDT", 5)])
    with pytest.raises(ValueError, match="48"):
        validate(table, START, START)


def test_missing_symbol_rejected():
    table = make_table()
    table = table[table["symbol"] != "ETHUSDT"].reset_index(drop=True)
    with pytest.raises(ValueError, match="48"):
        validate(table, START, START)


def test_duplicate_row_rejected():
    table = make_table()
    duplicated = _append(table, table.iloc[0].to_dict())
    with pytest.raises(ValueError, match="duplicate"):
        validate(duplicated, START, START)


def test_future_row_rejected():
    table = make_table()
    row = table.iloc[0].to_dict()
    row.update(
        open_ms=_ms(START) + 86_400_000,
        end_ms=_ms(START) + 86_400_000 + STEP_MS,
        model_available_ms=_ms(START) + 86_400_000 + STEP_MS + 300_000,
    )
    with pytest.raises(ValueError, match="future"):
        validate(_append(table, row), START, START)


def test_row_before_start_rejected():
    table = make_table()
    row = table.iloc[0].to_dict()
    row.update(
        open_ms=_ms(START) - STEP_MS,
        end_ms=_ms(START),
        model_available_ms=_ms(START) + 300_000,
    )
    with pytest.raises(ValueError, match="before start"):
        validate(_append(table, row), START, START)


def test_unaligned_open_ms_rejected():
    table = make_table()
    table.loc[_row_index(table, "BTCUSDT", 3), "open_ms"] += 300_000
    with pytest.raises(ValueError, match="aligned"):
        validate(table, START, START)


def test_wrong_end_ms_rejected():
    table = make_table()
    table.loc[_row_index(table, "ETHUSDT", 7), "end_ms"] += 1
    with pytest.raises(ValueError, match="end_ms"):
        validate(table, START, START)


def test_wrong_model_available_ms_rejected():
    table = make_table()
    table.loc[_row_index(table, "ETHUSDT", 7), "model_available_ms"] += 1
    with pytest.raises(ValueError, match="model_available_ms"):
        validate(table, START, START)


def test_invalid_symbol_rejected():
    table = make_table()
    table.loc[_row_index(table, "BTCUSDT", 0), "symbol"] = "XRPUSDT"
    with pytest.raises(ValueError, match="symbol"):
        validate(table, START, START)


@pytest.mark.parametrize(
    "column,value",
    [
        ("flow_group", "long"),
        ("direction", "long"),
        ("bucket", "single"),
        ("votes", 1),
        ("positioning", "long"),
    ],
)
def test_derived_field_mismatch_rejected(column, value):
    table = make_table()
    table.loc[_row_index(table, "BTCUSDT", 10), column] = value
    with pytest.raises(ValueError, match=column):
        validate(table, START, START)


def test_invalid_flow_value_rejected():
    table = make_table()
    table.loc[_row_index(table, "BTCUSDT", 10), "flow"] = "buy"
    with pytest.raises(ValueError, match="flow"):
        validate(table, START, START)


def test_invalid_buildup_value_rejected():
    table = make_table()
    table.loc[_row_index(table, "BTCUSDT", 10), "buildup"] = "buy"
    with pytest.raises(ValueError, match="buildup"):
        validate(table, START, START)


def test_non_integer_votes_rejected():
    table = make_table()
    table["votes"] = table["votes"].astype(object)
    table.loc[_row_index(table, "BTCUSDT", 10), "votes"] = 1.5
    with pytest.raises(ValueError, match="votes"):
        validate(table, START, START)


def test_event_mismatch_rejected():
    table = make_table()
    table.loc[_row_index(table, "BTCUSDT", 10), "event"] = True
    with pytest.raises(ValueError, match="event"):
        validate(table, START, START)


def test_repeat_event_mismatch_rejected():
    def state_at(symbol, slot):
        if symbol == "BTCUSDT" and slot in (2880, 2881):
            return ("long", "neutral", "neutral", "neutral")
        return ("unavailable",) * 4

    end = START + timedelta(days=60)
    table = make_table(end=end, state_at=state_at)
    table.loc[_row_index(table, "BTCUSDT", 2881), "event"] = True
    with pytest.raises(ValueError, match="event"):
        validate(table, START, end)


def test_reason_mismatch_rejected():
    table = make_table()
    table.loc[_row_index(table, "ETHUSDT", 10), "reason"] = "neutral"
    with pytest.raises(ValueError, match="reason"):
        validate(table, START, START)


def test_non_boolean_event_rejected():
    table = make_table()
    table["event"] = table["event"].astype(object)
    table.loc[_row_index(table, "BTCUSDT", 10), "event"] = "yes"
    with pytest.raises(ValueError, match="event"):
        validate(table, START, START)


def test_directional_in_first_2880_slots_rejected():
    def state_at(symbol, slot):
        if slot == 0:
            return ("long", "neutral", "neutral", "neutral")
        return ("unavailable",) * 4

    with pytest.raises(ValueError, match="first 2880"):
        validate(make_table(state_at=state_at), START, START)


def test_directional_at_slot_2879_rejected():
    def state_at(symbol, slot):
        if symbol == "ETHUSDT" and slot == 2879:
            return ("short", "neutral", "neutral", "neutral")
        return ("unavailable",) * 4

    end = START + timedelta(days=59)
    with pytest.raises(ValueError, match="first 2880"):
        validate(make_table(end=end, state_at=state_at), START, end)


def test_missing_column_rejected():
    with pytest.raises(ValueError, match="votes"):
        validate(make_table().drop(columns=["votes"]), START, START)


def test_non_dataframe_rejected():
    with pytest.raises(ValueError, match="DataFrame"):
        validate([{"open_ms": 0}], START, START)


def test_start_after_end_rejected():
    with pytest.raises(ValueError, match="start"):
        validate(make_table(), START + timedelta(days=1), START)


def test_non_date_arguments_rejected():
    with pytest.raises(ValueError, match="start"):
        validate(make_table(), "2023-01-01", START)
