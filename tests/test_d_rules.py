from ml_bot.d_rules import classify, events
import pandas as pd
import pytest


def sample(**kwargs):
    return dict(dict(high=108., low=102., close=105., prior_high=110., prior_low=100.,
                     spot_flow=.1, perp_flow=.1, q_flow=.3, q_sell=.5, volume4=10.,
                     q_volume=20., move4=.001, q_small=.002, oi4=.001, q_oi=.01,
                     q_move=.02), **kwargs)


def test_group_and_mirror():
    for direction, sign in [("long", 1), ("short", -1)]:
        edge = {"low": 99.} if sign == 1 else {"high": 111.}
        r = sample(**edge, spot_flow=sign*.5, perp_flow=-sign*.7, volume4=30.)
        d = classify(r, sample(), [])
        assert d["flow"] == d["absorption"] == d["cross"] == direction
        assert d["votes"] == 2
        r.update(oi4=-.04, move4=sign*.03)
        d = classify(r, sample(), ["neutral"]*3+[direction])
        assert d["bucket"] == "triple" and d["sequence"] == direction
        assert classify(r, sample(), ["neutral"]*4)["sequence"] == "neutral"


def test_missing_peer_and_conflict():
    assert classify(sample(), {}, [])["bucket"] == "unavailable"
    assert classify(sample(spot_flow=-.8, low=99.), sample(), [])["bucket"] == "conflicted"
    assert classify(sample(oi4=float("nan")), sample(), [])["bucket"] == "unavailable"


def test_future_release_does_not_relabel_buildup():
    frame = pd.DataFrame([sample(oi4=.03, move4=-.001)]*4+[sample(oi4=-.03, move4=.04)],
                         index=[i*1800000 for i in range(5)])
    rows = list(events(frame, frame))
    assert rows[-1]["sequence"] == "long"
    assert rows[:-1] == list(events(frame.iloc[:-1], frame.iloc[:-1]))
    assert not any(x["event"] for x in rows[:-1])
    with pytest.raises(ValueError):
        list(events(frame, frame.iloc[1:]))
