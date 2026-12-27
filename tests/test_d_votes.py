import pytest

from ml_bot.d_votes import decide, transition


def test_all_neutral():
    assert decide("neutral", "neutral", "neutral", "neutral") == {
        "flow_group": "neutral",
        "positioning": "neutral",
        "cross": "neutral",
        "direction": "neutral",
        "votes": 0,
        "bucket": "neutral",
    }


@pytest.mark.parametrize(
    "args,flow_group,direction,votes,bucket",
    [
        pytest.param(("long", "neutral", "neutral", "neutral"), "long", "long", 1, "single", id="flow_only_long"),
        pytest.param(("neutral", "short", "neutral", "neutral"), "short", "short", 1, "single", id="absorption_only_short"),
        pytest.param(("long", "long", "neutral", "neutral"), "long", "long", 1, "single", id="flow_and_absorption_one_vote"),
        pytest.param(("long", "short", "neutral", "neutral"), "conflicted", "conflicted", 0, "conflicted", id="flow_vs_absorption"),
        pytest.param(("neutral", "neutral", "short", "neutral"), "neutral", "short", 1, "single", id="positioning_only"),
        pytest.param(("neutral", "neutral", "neutral", "long"), "neutral", "long", 1, "single", id="cross_only"),
        pytest.param(("neutral", "neutral", "neutral", "short"), "neutral", "short", 1, "single", id="cross_only_short"),
        pytest.param(("long", "long", "long", "neutral"), "long", "long", 2, "pair", id="flow_group_and_positioning"),
        pytest.param(("short", "neutral", "neutral", "short"), "short", "short", 2, "pair", id="flow_group_and_cross"),
        pytest.param(("neutral", "neutral", "long", "long"), "neutral", "long", 2, "pair", id="positioning_and_cross"),
        pytest.param(("short", "short", "short", "short"), "short", "short", 3, "triple", id="triple_short"),
        pytest.param(("long", "long", "short", "neutral"), "long", "conflicted", 0, "conflicted", id="opposite_groups"),
        pytest.param(("neutral", "neutral", "long", "short"), "neutral", "conflicted", 0, "conflicted", id="opposite_via_cross"),
    ],
)
def test_votes_and_bucket(args, flow_group, direction, votes, bucket):
    result = decide(*args)
    assert result["flow_group"] == flow_group
    assert result["direction"] == direction
    assert result["votes"] == votes
    assert result["bucket"] == bucket


@pytest.mark.parametrize("flow,absorption", [("conflicted", "long"), ("short", "conflicted")])
def test_explicit_conflict_in_flow_group(flow, absorption):
    result = decide(flow, absorption, "neutral", "neutral")
    assert result["flow_group"] == "conflicted"
    assert result["direction"] == "conflicted"
    assert result["votes"] == 0
    assert result["bucket"] == "conflicted"


@pytest.mark.parametrize(
    "flow,absorption,positioning,cross,flow_group",
    [
        ("unavailable", "long", "neutral", "neutral", "unavailable"),
        ("long", "unavailable", "neutral", "neutral", "unavailable"),
        ("long", "long", "unavailable", "neutral", "long"),
        ("long", "long", "neutral", "unavailable", "long"),
    ],
)
def test_any_unavailable_is_unavailable(flow, absorption, positioning, cross, flow_group):
    result = decide(flow, absorption, positioning, cross)
    assert result["flow_group"] == flow_group
    assert result["direction"] == "unavailable"
    assert result["votes"] == 0
    assert result["bucket"] == "unavailable"


def test_unavailable_takes_precedence_over_conflict():
    # Opposite flow/absorption would be conflicted, but unavailable wins.
    result = decide("long", "short", "unavailable", "neutral")
    assert result["flow_group"] == "conflicted"
    assert result["direction"] == "unavailable"
    assert result["votes"] == 0
    assert result["bucket"] == "unavailable"


def test_unavailable_takes_precedence_over_explicit_conflict():
    result = decide("conflicted", "neutral", "neutral", "unavailable")
    assert result["flow_group"] == "conflicted"
    assert result["direction"] == "unavailable"
    assert result["bucket"] == "unavailable"


def test_triple_long():
    result = decide("long", "long", "long", "long")
    assert result == {
        "flow_group": "long",
        "positioning": "long",
        "cross": "long",
        "direction": "long",
        "votes": 3,
        "bucket": "triple",
    }


@pytest.mark.parametrize("positioning,cross", [("conflicted", "long"), ("long", "conflicted")])
def test_explicit_conflict_in_any_group(positioning, cross):
    result = decide("long", "long", positioning, cross)
    assert result["direction"] == "conflicted"
    assert result["votes"] == 0
    assert result["bucket"] == "conflicted"


def test_exact_keys():
    result = decide("long", "neutral", "neutral", "neutral")
    assert list(result) == [
        "flow_group",
        "positioning",
        "cross",
        "direction",
        "votes",
        "bucket",
    ]


@pytest.mark.parametrize(
    "args",
    [
        ("buy", "neutral", "neutral", "neutral"),
        ("neutral", "sell", "neutral", "neutral"),
        ("neutral", "neutral", "LONG", "neutral"),
        ("neutral", "neutral", "neutral", ""),
        ("neutral", "neutral", "neutral", None),
        ("neutral", 1, "neutral", "neutral"),
    ],
)
def test_invalid_inputs_raise(args):
    with pytest.raises(ValueError):
        decide(*args)


def test_transition_no_previous_directional():
    current = decide("long", "neutral", "neutral", "neutral")
    assert transition(None, current) is True


@pytest.mark.parametrize(
    "args",
    [
        ("neutral", "neutral", "neutral", "neutral"),
        ("long", "short", "neutral", "neutral"),
        ("unavailable", "neutral", "neutral", "neutral"),
    ],
)
def test_transition_no_previous_non_directional(args):
    assert transition(None, decide(*args)) is False


def test_transition_repeated_state_suppressed():
    previous = decide("long", "long", "neutral", "neutral")
    current = decide("long", "long", "neutral", "neutral")
    assert transition(previous, current) is False


def test_transition_same_group_tuple_via_different_flow_inputs_suppressed():
    # flow/absorption swap still yields flow_group == "long": same tuple.
    previous = decide("long", "neutral", "neutral", "neutral")
    current = decide("neutral", "long", "neutral", "neutral")
    assert transition(previous, current) is False


def test_transition_vote_count_change_same_direction():
    previous = decide("long", "long", "neutral", "neutral")
    current = decide("long", "long", "long", "neutral")
    assert transition(previous, current) is True


def test_transition_direction_flip():
    previous = decide("long", "long", "neutral", "neutral")
    current = decide("short", "short", "neutral", "neutral")
    assert transition(previous, current) is True


def test_transition_from_non_directional_to_directional():
    previous = decide("neutral", "neutral", "neutral", "neutral")
    current = decide("neutral", "neutral", "short", "neutral")
    assert transition(previous, current) is True


def test_transition_from_conflicted_to_directional():
    previous = decide("long", "short", "neutral", "neutral")
    current = decide("long", "long", "neutral", "neutral")
    assert transition(previous, current) is True


@pytest.mark.parametrize(
    "args",
    [
        ("neutral", "neutral", "neutral", "neutral"),
        ("long", "short", "neutral", "neutral"),
        ("unavailable", "neutral", "neutral", "neutral"),
    ],
)
def test_transition_to_non_directional_is_false(args):
    previous = decide("long", "long", "neutral", "neutral")
    assert transition(previous, decide(*args)) is False


def test_transition_repeated_non_directional_is_false():
    previous = decide("neutral", "neutral", "neutral", "neutral")
    current = decide("neutral", "neutral", "neutral", "neutral")
    assert transition(previous, current) is False
