"""Synthetic tests for ml_bot.d_features.features."""

import numpy as np
import pandas as pd
import pytest

from ml_bot.d_features import features

NEW_COLUMNS = (
    "prior_low",
    "prior_high",
    "spot_flow",
    "perp_flow",
    "volume4",
    "move4",
    "oi4",
    "q_flow",
    "q_sell",
    "q_volume",
    "q_move",
    "q_small",
    "q_oi",
)

REQUIRED = ("high", "low", "close", "volume", "delta", "spot_volume", "spot_delta", "oi")


def make_frame(n=60):
    """Deterministic synthetic 30-minute frame with only required columns."""
    index = pd.date_range("2026-01-01", periods=n, freq="30min")
    i = np.arange(n)
    return pd.DataFrame(
        {
            "high": 101.0 + 0.1 * i + (i % 5),
            "low": 99.0 + 0.1 * i - (i % 3),
            "close": 100.0 + 0.1 * i + 0.01 * (i % 4),
            "volume": 10.0 + (i % 7),
            "delta": ((i % 9) - 4).astype(float),
            "spot_volume": 20.0 + (i % 5),
            "spot_delta": ((i % 7) - 3).astype(float),
            "oi": 1000.0 + i + (i % 11),
        },
        index=index,
    )


def constant_frame(n):
    frame = make_frame(n)
    frame["close"] = 100.0
    frame["volume"] = 10.0
    frame["delta"] = 2.0
    frame["spot_volume"] = 20.0
    frame["spot_delta"] = -4.0
    frame["oi"] = 1000.0
    return frame


def test_preserves_index_columns_and_input():
    frame = make_frame(60)
    frame["symbol"] = "BTC"
    frame["volume"] = np.arange(len(frame))
    before = frame.copy(deep=True)

    out = features(frame)

    pd.testing.assert_frame_equal(frame, before)
    pd.testing.assert_index_equal(out.index, frame.index)
    assert list(out.columns) == list(frame.columns) + list(NEW_COLUMNS)
    for column in frame.columns:
        pd.testing.assert_series_equal(out[column], before[column])


def test_prior_low_high_exclude_current_and_need_48():
    frame = make_frame(60)
    i = np.arange(60, dtype=float)
    frame["low"] = 200.0 - i
    frame["high"] = 300.0 + i

    out = features(frame)

    assert out["prior_low"].iloc[:48].isna().all()
    assert out["prior_high"].iloc[:48].isna().all()
    # Row 48 itself has the new low/high extremes, but they are excluded.
    assert out["prior_low"].iloc[48] == pytest.approx(frame["low"].iloc[47])
    assert out["prior_high"].iloc[48] == pytest.approx(frame["high"].iloc[47])
    assert out["prior_low"].iloc[59] == pytest.approx(frame["low"].iloc[58])
    assert out["prior_high"].iloc[59] == pytest.approx(frame["high"].iloc[58])

    frame.loc[frame.index[10], "low"] = np.nan
    out_with_gap = features(frame)
    assert np.isnan(out_with_gap["prior_low"].iloc[48])
    assert out_with_gap["prior_low"].iloc[59] == pytest.approx(142.0)


def test_flows_volume4_and_changes():
    frame = make_frame(12)

    out = features(frame)

    assert out[["spot_flow", "perp_flow", "volume4"]].iloc[:3].isna().all().all()
    assert out["spot_flow"].iloc[3] == pytest.approx(
        frame["spot_delta"].iloc[:4].sum() / frame["spot_volume"].iloc[:4].sum()
    )
    assert out["perp_flow"].iloc[3] == pytest.approx(
        frame["delta"].iloc[:4].sum() / frame["volume"].iloc[:4].sum()
    )
    assert out["volume4"].iloc[3] == pytest.approx(frame["volume"].iloc[:4].sum())
    assert out["spot_flow"].iloc[4] == pytest.approx(
        frame["spot_delta"].iloc[1:5].sum() / frame["spot_volume"].iloc[1:5].sum()
    )

    # move4 / oi4 require five observations.
    assert out[["move4", "oi4"]].iloc[:4].isna().all().all()
    assert out["move4"].iloc[4] == pytest.approx(
        frame["close"].iloc[4] / frame["close"].iloc[0] - 1.0
    )
    assert out["oi4"].iloc[4] == pytest.approx(
        frame["oi"].iloc[4] / frame["oi"].iloc[0] - 1.0
    )


def test_changes_require_all_five_observations():
    frame = make_frame(12)
    frame["close"] = [100.0, 102.0, np.nan, 106.0, 110.0, 115.0, 120.0, 130.0,
                      131.0, 132.0, 133.0, 134.0]
    frame["oi"] = [200.0, 210.0, np.nan, 230.0, 220.0, 240.0, 250.0, 300.0,
                   301.0, 302.0, 303.0, 304.0]

    out = features(frame)

    # Endpoints at rows 0 and 4 exist, but row 2 is missing.
    assert np.isnan(out["move4"].iloc[4])
    assert np.isnan(out["move4"].iloc[5])
    assert np.isnan(out["move4"].iloc[6])
    assert out["move4"].iloc[7] == pytest.approx(130.0 / 106.0 - 1.0)
    assert np.isnan(out["oi4"].iloc[4])
    assert out["oi4"].iloc[7] == pytest.approx(300.0 / 230.0 - 1.0)


def test_zero_denominators_become_nan_not_inf():
    frame = make_frame(12)
    frame.iloc[0:4, frame.columns.get_loc("spot_volume")] = 0.0
    frame.iloc[0:4, frame.columns.get_loc("volume")] = 0.0
    frame.loc[frame.index[0], "close"] = 0.0
    frame.loc[frame.index[0], "oi"] = 0.0

    out = features(frame)

    assert np.isnan(out["spot_flow"].iloc[3])
    assert np.isnan(out["perp_flow"].iloc[3])
    assert out["volume4"].iloc[3] == 0.0
    assert np.isnan(out["move4"].iloc[4])
    assert np.isnan(out["oi4"].iloc[4])
    assert not np.isinf(out[list(NEW_COLUMNS)].to_numpy(dtype=float)).any()


def test_nonfinite_inputs_become_nan():
    frame = make_frame(12)
    frame.loc[frame.index[4], "close"] = np.inf
    frame.loc[frame.index[1], "volume"] = -np.inf
    frame.loc[frame.index[2], "delta"] = np.inf

    out = features(frame)

    assert np.isnan(out["close"].iloc[4])
    assert np.isnan(out["volume"].iloc[1])
    assert np.isnan(out["delta"].iloc[2])
    assert np.isnan(out["move4"].iloc[4])
    assert np.isnan(out["move4"].iloc[8])
    assert out["move4"].iloc[9] == pytest.approx(
        frame["close"].iloc[9] / frame["close"].iloc[5] - 1.0
    )
    assert np.isnan(out["volume4"].iloc[4])
    assert out["volume4"].iloc[5] == pytest.approx(frame["volume"].iloc[2:6].sum())
    assert np.isnan(out["perp_flow"].iloc[4])
    assert not np.isinf(out[list(NEW_COLUMNS)].to_numpy(dtype=float)).any()


def test_quantile_thresholds_with_constant_series():
    out = features(constant_frame(2800))

    # Flows / volume4 are first valid at row 3, so the 2736th valid prior
    # observation is reached at row 2739.
    assert np.isnan(out["q_volume"].iloc[2738])
    assert out["q_volume"].iloc[2739] == pytest.approx(40.0)
    assert np.isnan(out["q_flow"].iloc[2738])
    assert out["q_flow"].iloc[2739] == pytest.approx(0.4)
    assert out["q_sell"].iloc[2739] == pytest.approx(0.2)

    # move4 / oi4 are first valid at row 4, so their threshold is row 2740.
    assert np.isnan(out["q_move"].iloc[2739])
    assert out["q_move"].iloc[2740] == pytest.approx(0.0)
    assert out["q_small"].iloc[2740] == pytest.approx(0.0)
    assert np.isnan(out["q_oi"].iloc[2739])
    assert out["q_oi"].iloc[2740] == pytest.approx(0.0)


def test_quantiles_match_prior_2880_slice():
    out = features(make_frame(3200))

    for i in (2740, 2880, 3000, 3199):
        start = max(0, i - 2880)
        flow_gap = (out["spot_flow"] - out["perp_flow"]).abs().iloc[start:i].dropna()
        perp_abs = out["perp_flow"].abs().iloc[start:i].dropna()
        volume4 = out["volume4"].iloc[start:i].dropna()
        move_abs = out["move4"].abs().iloc[start:i].dropna()
        oi_abs = out["oi4"].abs().iloc[start:i].dropna()

        assert out["q_flow"].iloc[i] == pytest.approx(np.quantile(flow_gap, 0.9))
        assert out["q_sell"].iloc[i] == pytest.approx(np.quantile(perp_abs, 0.9))
        assert out["q_volume"].iloc[i] == pytest.approx(np.quantile(volume4, 0.9))
        assert out["q_move"].iloc[i] == pytest.approx(np.quantile(move_abs, 0.9))
        assert out["q_small"].iloc[i] == pytest.approx(np.quantile(move_abs, 0.25))
        assert out["q_oi"].iloc[i] == pytest.approx(np.quantile(oi_abs, 0.9))


def test_quantile_min_periods_with_missing_block():
    frame = make_frame(3200)
    frame.iloc[1000:1150, frame.columns.get_loc("volume")] = np.nan

    out = features(frame)

    # Prior volume4 slots for row 3000 are rows 120..2999; the 150 missing
    # perp volumes invalidate 153 volume4 values, leaving 2727 < 2736.
    assert out["volume4"].iloc[120:3000].notna().sum() == 2727
    assert np.isnan(out["q_volume"].iloc[3000])


def test_future_perturbation_does_not_change_past():
    frame = make_frame(3200)
    cut = 2900
    perturbed = frame.copy()
    perturbed.iloc[cut + 1:, :] = perturbed.iloc[cut + 1:, :].to_numpy(dtype=float) * 10.0 + 999.0

    expected = features(frame)
    actual = features(perturbed)

    pd.testing.assert_frame_equal(
        actual.iloc[: cut + 1], expected.iloc[: cut + 1]
    )


def test_quantiles_and_prior_range_exclude_current_row():
    frame = make_frame(3200)
    row = 3000
    modified = frame.copy()
    modified.iloc[row, :] = modified.iloc[row, :].to_numpy(dtype=float) * 100.0

    expected = features(frame)
    actual = features(modified)

    # The current row does change its own flow/change features...
    assert actual["volume4"].iloc[row] != expected["volume4"].iloc[row]
    assert actual["move4"].iloc[row] != expected["move4"].iloc[row]
    # ...but not prior range or any quantile at that row.
    for column in ("prior_low", "prior_high", "q_flow", "q_sell", "q_volume",
                   "q_move", "q_small", "q_oi"):
        assert actual[column].iloc[row] == pytest.approx(expected[column].iloc[row])


def test_short_frame_has_all_features_as_nan():
    out = features(make_frame(3))

    assert list(out.columns) == list(REQUIRED) + list(NEW_COLUMNS)
    assert out[list(NEW_COLUMNS)].isna().all().all()


def test_reject_unsorted_index():
    frame = make_frame(10).iloc[::-1]
    with pytest.raises(ValueError, match="sorted"):
        features(frame)


def test_reject_duplicate_index():
    frame = make_frame(10)
    index = list(frame.index)
    index[1] = index[0]
    frame.index = index
    with pytest.raises(ValueError, match="duplicates"):
        features(frame)


def test_reject_missing_index_value():
    frame = make_frame(10)
    index = list(frame.index)
    index[0] = pd.NaT
    frame.index = index
    with pytest.raises(ValueError, match="missing"):
        features(frame)


def test_reject_missing_column():
    frame = make_frame(10).drop(columns=["oi"])
    with pytest.raises(ValueError, match="missing required columns"):
        features(frame)
