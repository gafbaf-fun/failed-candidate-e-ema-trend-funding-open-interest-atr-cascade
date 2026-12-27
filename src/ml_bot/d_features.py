"""Causal features for a regular 30-minute bar frame.

The input is assumed to lie on a regular 30-minute grid, with missing bars
present as rows whose values are NaN.  Positional rolling windows therefore
correspond to half-hour slots.  Every added feature at a row uses only that
row and earlier rows; the prior-range and quantile features exclude the
current row entirely.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["features"]

_REQUIRED_COLUMNS = (
    "high",
    "low",
    "close",
    "volume",
    "delta",
    "spot_volume",
    "spot_delta",
    "oi",
)

_NEW_COLUMNS = (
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

_PRIOR_BARS = 48
_FLOW_BARS = 4
_CHANGE_SHIFT = 4
_CHANGE_BARS = 5
_QUANTILE_WINDOW = 2880
_QUANTILE_MIN_PERIODS = 2736


def _finite(series: pd.Series) -> pd.Series:
    """Replace +/-inf with NaN, leaving NaN and finite values untouched."""
    return series.replace([np.inf, -np.inf], np.nan)


def _clean_numeric(series: pd.Series) -> pd.Series:
    """Coerce a column to float, mapping non-numeric and non-finite to NaN."""
    try:
        numeric = pd.to_numeric(series, errors="coerce")
    except (TypeError, ValueError) as exc:
        raise ValueError("required columns must be numeric") from exc
    if pd.api.types.is_complex_dtype(numeric.dtype):
        raise ValueError("required columns must be real numeric")
    return _finite(numeric.astype("float64"))


def _validate(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.columns.has_duplicates:
        raise ValueError("duplicate columns are not supported")
    missing = [column for column in _REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if frame.index.has_duplicates:
        raise ValueError("index must not contain duplicates")
    if bool(frame.index.isna().any()):
        raise ValueError("index must not contain missing values")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("index must be sorted in increasing order")


def _prior_quantile(series: pd.Series, quantile: float) -> pd.Series:
    """Quantile of the prior 2880 slots, excluding the current row."""
    return _finite(
        series.shift(1)
        .rolling(window=_QUANTILE_WINDOW, min_periods=_QUANTILE_MIN_PERIODS)
        .quantile(quantile, interpolation="linear")
    )


def features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return `frame` plus causal D features, preserving index and columns.

    Required input columns are ``high``, ``low``, ``close``, ``volume``,
    ``delta`` (perpetual), ``spot_volume``, ``spot_delta`` and ``oi``.
    Non-numeric or non-finite values in those columns become NaN.  The input
    frame is not mutated.
    """
    _validate(frame)

    result = frame.copy(deep=True)
    cleaned_columns = {}
    for column in _REQUIRED_COLUMNS:
        original = result[column]
        cleaned = _clean_numeric(original)
        cleaned_columns[column] = cleaned
        # Preserve the original column (dtype included) unless cleaning
        # actually replaced a non-finite / non-numeric entry with NaN.
        if bool((cleaned.isna() & ~original.isna()).any()):
            result[column] = cleaned

    high = cleaned_columns["high"]
    low = cleaned_columns["low"]
    close = cleaned_columns["close"]
    volume = cleaned_columns["volume"]
    delta = cleaned_columns["delta"]
    spot_volume = cleaned_columns["spot_volume"]
    spot_delta = cleaned_columns["spot_delta"]
    oi = cleaned_columns["oi"]

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        prior_low = _finite(
            low.shift(1).rolling(window=_PRIOR_BARS, min_periods=_PRIOR_BARS).min()
        )
        prior_high = _finite(
            high.shift(1).rolling(window=_PRIOR_BARS, min_periods=_PRIOR_BARS).max()
        )

        spot_volume_sum = spot_volume.rolling(
            window=_FLOW_BARS, min_periods=_FLOW_BARS
        ).sum()
        perp_volume_sum = volume.rolling(window=_FLOW_BARS, min_periods=_FLOW_BARS).sum()
        spot_flow = _finite(
            spot_delta.rolling(window=_FLOW_BARS, min_periods=_FLOW_BARS).sum()
            / spot_volume_sum.where(spot_volume_sum != 0)
        )
        perp_flow = _finite(
            delta.rolling(window=_FLOW_BARS, min_periods=_FLOW_BARS).sum()
            / perp_volume_sum.where(perp_volume_sum != 0)
        )
        volume4 = _finite(perp_volume_sum)

        # A 4-bar change needs all five endpoint-window observations present,
        # not just the current and shifted values.
        close_valid = (
            close.rolling(window=_CHANGE_BARS, min_periods=_CHANGE_BARS).count().eq(_CHANGE_BARS)
        )
        close_shifted = close.shift(_CHANGE_SHIFT)
        move4 = _finite(
            (close / close_shifted.where(close_shifted != 0) - 1.0).where(close_valid)
        )

        oi_valid = (
            oi.rolling(window=_CHANGE_BARS, min_periods=_CHANGE_BARS).count().eq(_CHANGE_BARS)
        )
        oi_shifted = oi.shift(_CHANGE_SHIFT)
        oi4 = _finite((oi / oi_shifted.where(oi_shifted != 0) - 1.0).where(oi_valid))

        abs_move4 = move4.abs()
        new_columns = {
            "prior_low": prior_low,
            "prior_high": prior_high,
            "spot_flow": spot_flow,
            "perp_flow": perp_flow,
            "volume4": volume4,
            "move4": move4,
            "oi4": oi4,
            "q_flow": _prior_quantile((spot_flow - perp_flow).abs(), 0.9),
            "q_sell": _prior_quantile(perp_flow.abs(), 0.9),
            "q_volume": _prior_quantile(volume4, 0.9),
            "q_move": _prior_quantile(abs_move4, 0.9),
            "q_small": _prior_quantile(abs_move4, 0.25),
            "q_oi": _prior_quantile(oi4.abs(), 0.9),
        }

    for column in _NEW_COLUMNS:
        result[column] = new_columns[column]

    return result
