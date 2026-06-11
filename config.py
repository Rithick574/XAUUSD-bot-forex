"""
Configuration for the XAUUSD trend-following bot.

Fill in your MT5 login details, OR leave them as None and the bot will
attach to an already-running, already-logged-in MT5 terminal (recommended:
log in manually in the terminal first, then run the bot).
"""

# ---- MT5 connection -------------------------------------------------------
# Leave as None to attach to a terminal you've already logged into manually.
MT5_LOGIN = None          # e.g. 12345678  (int)
MT5_PASSWORD = None       # e.g. "your-password"
MT5_SERVER = None         # e.g. "MetaQuotes-Demo"
MT5_TERMINAL_PATH = None  # e.g. r"C:\Program Files\MetaTrader 5\terminal64.exe"

# ---- Instrument -----------------------------------------------------------
# IMPORTANT: the symbol name is broker-specific. It may be "XAUUSD",
# "XAUUSD.r", "GOLD", "XAUUSDm", etc. Check Market Watch in your terminal.
SYMBOL = "XAUUSD"
TIMEFRAME = "M15"         # one of: M1 M5 M15 M30 H1 H4 D1

# ---- Strategy parameters --------------------------------------------------
EMA_FAST = 21             # fast EMA period
EMA_SLOW = 55             # slow EMA period
ADX_PERIOD = 14           # ADX trend-strength filter period
ADX_MIN = 20.0            # only trade when ADX above this (real trend)
ATR_PERIOD = 14           # ATR period for stops/targets
ATR_SL_MULT = 2.0         # stop-loss = entry -/+ ATR * this
ATR_TP_MULT = 3.0         # take-profit = entry +/- ATR * this (1.5 R:R)

# ---- Risk management ------------------------------------------------------
RISK_PER_TRADE = 0.01     # risk 1% of equity per trade
MAX_OPEN_POSITIONS = 1    # only one XAUUSD position at a time
MAGIC = 20240611          # unique id so the bot only manages its own trades
DEVIATION = 20            # max slippage in points

# ---- ML filter ------------------------------------------------------------
# The ML model is a *filter*: it never creates trades, it only vetoes
# crossovers it scores as low-probability. Set ML_ENABLED=False to fall back
# to the pure rule-based strategy.
ML_ENABLED = True
ML_MODEL_PATH = "model.joblib"  # produced by train_ml.py
ML_MIN_PROBA = 0.55             # only take trades the model scores >= this
ML_MAX_HOLD_BARS = 96           # bars to look ahead when labeling win/loss
                                # (96 * M15 = ~1 day); also caps trade horizon

# ---- Loop -----------------------------------------------------------------
POLL_SECONDS = 5          # how often to check for a new closed bar
