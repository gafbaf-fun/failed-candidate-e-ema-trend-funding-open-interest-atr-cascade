"""Pure vote-merging for the three D signal groups.

Inputs are restricted to ``long`` / ``short`` / ``neutral`` /
``conflicted`` / ``unavailable``. Flow and absorption are first merged
into a single group; that group, positioning and cross are then merged
under the same rule:

1. any ``unavailable`` -> ``unavailable``
2. else any explicit ``conflicted``, or both ``long`` and ``short``
   present -> ``conflicted``
3. else the active side (``long`` / ``short``) if one is present,
   otherwise ``neutral``
"""

from __future__ import annotations

__all__ = ["decide", "transition"]

VALID = frozenset({"long", "short", "neutral", "conflicted", "unavailable"})

_DIRECTIONAL = frozenset({"long", "short"})
_GROUP_KEYS = ("flow_group", "positioning", "cross")
_BUCKET_BY_VOTES = {1: "single", 2: "pair", 3: "triple"}


def _validate(name: str, value: str) -> None:
    if not isinstance(value, str) or value not in VALID:
        raise ValueError(
            f"{name} must be one of {sorted(VALID)}, got {value!r}"
        )


def _merge(values: tuple[str, ...]) -> str:
    if "unavailable" in values:
        return "unavailable"
    if "conflicted" in values or ("long" in values and "short" in values):
        return "conflicted"
    if "long" in values:
        return "long"
    if "short" in values:
        return "short"
    return "neutral"


def decide(flow: str, absorption: str, positioning: str, cross: str) -> dict:
    """Merge the four inputs into group votes and an overall direction.

    Flow and absorption count as one group, so the overall vote count
    is at most three. ``votes`` is the number of active groups when the
    overall direction is directional, otherwise zero.
    """
    _validate("flow", flow)
    _validate("absorption", absorption)
    _validate("positioning", positioning)
    _validate("cross", cross)

    flow_group = _merge((flow, absorption))
    groups = (flow_group, positioning, cross)
    direction = _merge(groups)

    if direction in _DIRECTIONAL:
        votes = sum(1 for group in groups if group == direction)
        bucket = _BUCKET_BY_VOTES[votes]
    else:
        votes = 0
        bucket = direction  # unavailable / conflicted / neutral

    return {
        "flow_group": flow_group,
        "positioning": positioning,
        "cross": cross,
        "direction": direction,
        "votes": votes,
        "bucket": bucket,
    }


def transition(previous: dict | None, current: dict) -> bool:
    """Return True only for a directional ``current`` that is new.

    A directional current is a transition when there is no previous
    state or when its group tuple ``(flow_group, positioning, cross)``
    differs from the previous one. Repeated states are suppressed.
    """
    if current.get("direction") not in _DIRECTIONAL:
        return False
    if previous is None:
        return True
    current_tuple = tuple(current.get(key) for key in _GROUP_KEYS)
    previous_tuple = tuple(previous.get(key) for key in _GROUP_KEYS)
    return current_tuple != previous_tuple
