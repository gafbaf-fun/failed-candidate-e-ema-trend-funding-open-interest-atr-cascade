"""Candidate D core directional tags. Inputs are completed half-hour features only."""
from math import isfinite

from .d_votes import decide, transition

EDGE = 0.001
MISSING = "unavailable"


def valid(row, *keys):
    return all(row.get(k) is not None and isfinite(row[k]) for k in keys)


def side(long, short):
    if long and short:
        return "conflicted"
    return "long" if long else "short" if short else "neutral"


def classify(r, peer, prior_builds):
    flow = absorption = cross = buildup = release = MISSING
    if valid(r, "spot_flow", "perp_flow", "q_flow"):
        gap = r["spot_flow"] - r["perp_flow"]
        flow = side(r["spot_flow"] > 0 and gap > r["q_flow"],
                    r["spot_flow"] < 0 and gap < -r["q_flow"])
    range_keys = ("high", "low", "prior_high", "prior_low", "close")
    if valid(r, *range_keys):
        inside = r["prior_low"] < r["close"] < r["prior_high"]
        at_low = r["low"] <= r["prior_low"] * (1+EDGE)
        at_high = r["high"] >= r["prior_high"] * (1-EDGE)
        if valid(peer, *range_keys):
            cross = side(inside and r["low"] < r["prior_low"] and peer["low"] >= peer["prior_low"],
                         inside and r["high"] > r["prior_high"] and peer["high"] <= peer["prior_high"])
        if valid(r, "perp_flow", "q_sell", "volume4", "q_volume", "move4", "q_small"):
            stall = inside and r["volume4"] > r["q_volume"] and abs(r["move4"]) <= r["q_small"]
            absorption = side(stall and at_low and r["perp_flow"] < -r["q_sell"],
                              stall and at_high and r["perp_flow"] > r["q_sell"])
    if valid(r, "oi4", "q_oi", "move4", "q_move", "q_small"):
        compression = r["oi4"] > r["q_oi"] and abs(r["move4"]) <= r["q_small"]
        buildup = side(compression and r["move4"] < 0, compression and r["move4"] > 0)
        unwind = r["oi4"] < -r["q_oi"]
        release = side(unwind and r["move4"] > r["q_move"], unwind and r["move4"] < -r["q_move"])
    # No future release can qualify an earlier observation.
    sequence = MISSING
    if release != MISSING and len(prior_builds) == 4 and MISSING not in prior_builds:
        sequence = release if release in ("long", "short") and release in prior_builds else "neutral"
    return dict(flow=flow, absorption=absorption, buildup=buildup, release=release,
                sequence=sequence, **decide(flow, absorption, release, cross))


def events(frame, peer):
    if not frame.index.equals(peer.index):
        raise ValueError("unaligned asset clocks")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("invalid clock")
    previous = None
    builds = []
    for (stamp, row), (_, other) in zip(frame.iterrows(), peer.iterrows(), strict=True):
        current = classify(row, other, builds)
        event = transition(previous, current)
        yield dict(open_ms=int(stamp), end_ms=int(stamp)+1800000, **current, event=event,
                   reason="trigger" if event else "repeat" if current["votes"] else current["bucket"])
        builds = (builds + [current["buildup"]])[-4:]
        previous = current
