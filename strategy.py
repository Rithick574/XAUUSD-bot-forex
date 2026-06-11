"""
Trend-following strategy for XAUUSD.

Rules
-----
LONG  when: EMA_fast crosses ABOVE EMA_slow  AND  ADX > ADX_MIN  (strong trend)
SHORT when: EMA_fast crosses BELOW EMA_slow  AND  ADX > ADX_MIN

Exits are handled by an ATR-based stop-loss / take-profit attached at entry,
plus an opposite crossover closes the position early.

The signal is evaluated only on CLOSED bars to avoid repainting.
"""
from dataclasses import dataclass

import config
from indicators import ema, atr, adx


@dataclass
class Signal:
    direction: int          # +1 long, -1 short, 0 none
    sl_distance: float      # stop distance in price units (for sizing & SL)
    tp_distance: float      # take-profit distance in price units
    reason: str


def compute_signal(df) -> Signal:
    """df: OHLC DataFrame oldest->newest. Returns signal for the LAST closed bar."""
    df = df.copy()
    df["ema_fast"] = ema(df["close"], config.EMA_FAST)
    df["ema_slow"] = ema(df["close"], config.EMA_SLOW)
    df["adx"] = adx(df, config.ADX_PERIOD)
    df["atr"] = atr(df, config.ATR_PERIOD)

    if len(df) < config.EMA_SLOW + 2:
        return Signal(0, 0.0, 0.0, "not enough bars")

    last = df.iloc[-1]
    prev = df.iloc[-2]

    crossed_up = prev["ema_fast"] <= prev["ema_slow"] and last["ema_fast"] > last["ema_slow"]
    crossed_dn = prev["ema_fast"] >= prev["ema_slow"] and last["ema_fast"] < last["ema_slow"]
    strong_trend = last["adx"] > config.ADX_MIN

    atr_val = last["atr"]
    sl_dist = config.ATR_SL_MULT * atr_val
    tp_dist = config.ATR_TP_MULT * atr_val

    if crossed_up and strong_trend:
        return Signal(+1, sl_dist, tp_dist, f"EMA cross up, ADX={last['adx']:.1f}")
    if crossed_dn and strong_trend:
        return Signal(-1, sl_dist, tp_dist, f"EMA cross down, ADX={last['adx']:.1f}")

    return Signal(0, sl_dist, tp_dist, f"no signal (ADX={last['adx']:.1f})")


def exit_signal(df, position_direction: int) -> bool:
    """Close early if EMA crosses back against the open position."""
    df = df.copy()
    df["ema_fast"] = ema(df["close"], config.EMA_FAST)
    df["ema_slow"] = ema(df["close"], config.EMA_SLOW)
    last, prev = df.iloc[-1], df.iloc[-2]

    if position_direction > 0:  # long -> exit on cross down
        return prev["ema_fast"] >= prev["ema_slow"] and last["ema_fast"] < last["ema_slow"]
    if position_direction < 0:  # short -> exit on cross up
        return prev["ema_fast"] <= prev["ema_slow"] and last["ema_fast"] > last["ema_slow"]
    return False
