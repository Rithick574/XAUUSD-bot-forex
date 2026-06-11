"""
Shared feature engineering for the ML filter.

CRITICAL: training (train_ml.py) and live scoring (ml_filter.py) and the
backtest all build features through THIS module, so there is no train/serve
skew. Every feature is causal — computed only from data up to and including
the signal bar.

Features are *direction-aware*: they are oriented to the trade direction so a
long and a short setup that are equally good look the same to the model. This
also lets longs and shorts share one dataset (twice the samples).
"""
import math

import numpy as np
import pandas as pd

import config
from indicators import ema, atr, adx, rsi

# Order matters — the model is trained and queried with these in this order.
FEATURE_NAMES = [
    "adx",            # trend strength (direction-agnostic)
    "adx_slope",      # is the trend strengthening?
    "atr_pct",        # volatility regime (ATR as % of price)
    "rsi_dir",        # RSI oriented to trade direction
    "ema_gap_dir",    # EMA separation / ATR, oriented
    "dist_slow_dir",  # distance of price from slow EMA / ATR, oriented
    "ret5_dir",       # 5-bar return, oriented
    "ret10_dir",      # 10-bar return, oriented
    "body_dir",       # signal candle body / ATR, oriented
    "hour_sin",       # time-of-day (gold has session effects)
    "hour_cos",
]


def add_base_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Attach all raw indicator columns the features are derived from."""
    df = df.copy()
    df["ema_fast"] = ema(df["close"], config.EMA_FAST)
    df["ema_slow"] = ema(df["close"], config.EMA_SLOW)
    df["adx"] = adx(df, config.ADX_PERIOD)
    df["atr"] = atr(df, config.ATR_PERIOD)
    df["rsi"] = rsi(df["close"], 14)

    df["adx_slope"] = df["adx"].diff(3)
    df["atr_pct"] = df["atr"] / df["close"]
    df["ema_gap"] = (df["ema_fast"] - df["ema_slow"]) / df["atr"]
    df["dist_slow"] = (df["close"] - df["ema_slow"]) / df["atr"]
    df["ret5"] = df["close"].pct_change(5)
    df["ret10"] = df["close"].pct_change(10)
    df["body"] = (df["close"] - df["open"]) / df["atr"]
    df["hour"] = df.index.hour if isinstance(df.index, pd.DatetimeIndex) else 0
    return df


def _get(row, key):
    """Read a column from either a namedtuple (itertuples) or a dict/Series."""
    if isinstance(row, dict):
        return row[key]
    return getattr(row, key)


def feature_vector(row, direction: int) -> list:
    """Build the ordered feature list for one bar + trade direction.

    `row` must come from a frame that passed through add_base_columns().
    """
    rsi_v = _get(row, "rsi")
    rsi_dir = rsi_v if direction > 0 else 100.0 - rsi_v
    hour = _get(row, "hour")
    values = {
        "adx": _get(row, "adx"),
        "adx_slope": _get(row, "adx_slope"),
        "atr_pct": _get(row, "atr_pct"),
        "rsi_dir": rsi_dir,
        "ema_gap_dir": direction * _get(row, "ema_gap"),
        "dist_slow_dir": direction * _get(row, "dist_slow"),
        "ret5_dir": direction * _get(row, "ret5"),
        "ret10_dir": direction * _get(row, "ret10"),
        "body_dir": direction * _get(row, "body"),
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
    }
    return [values[name] for name in FEATURE_NAMES]


def find_crossovers(df: pd.DataFrame, require_adx: bool = True):
    """Yield (integer_index, direction) for every EMA crossover bar.

    Mirrors strategy.compute_signal so training events == live events.
    With require_adx=True only crossovers that pass the ADX filter are
    returned — exactly the ones that reach the ML gate live.
    """
    ef, es, ax = df["ema_fast"], df["ema_slow"], df["adx"]
    events = []
    for i in range(1, len(df)):
        up = ef.iloc[i - 1] <= es.iloc[i - 1] and ef.iloc[i] > es.iloc[i]
        dn = ef.iloc[i - 1] >= es.iloc[i - 1] and ef.iloc[i] < es.iloc[i]
        if not (up or dn):
            continue
        if require_adx and not (ax.iloc[i] > config.ADX_MIN):
            continue
        events.append((i, +1 if up else -1))
    return events


def label_trade(df: pd.DataFrame, i: int, direction: int) -> int:
    """Simulate the ATR stop/target from bar i forward.

    Returns 1 (TP hit first = win), 0 (SL hit first = loss), or -1 (undecided
    within the holding window -> drop from training). When both levels fall in
    the same bar we assume the STOP filled first (conservative).
    """
    atr_val = df["atr"].iloc[i]
    if not np.isfinite(atr_val) or atr_val <= 0:
        return -1
    entry = df["close"].iloc[i]
    sl = entry - direction * config.ATR_SL_MULT * atr_val
    tp = entry + direction * config.ATR_TP_MULT * atr_val

    end = min(i + 1 + config.ML_MAX_HOLD_BARS, len(df))
    highs, lows = df["high"].values, df["low"].values
    for j in range(i + 1, end):
        if direction > 0:
            if lows[j] <= sl:
                return 0
            if highs[j] >= tp:
                return 1
        else:
            if highs[j] >= sl:
                return 0
            if lows[j] <= tp:
                return 1
    return -1
