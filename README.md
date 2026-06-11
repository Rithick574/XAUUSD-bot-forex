# XAUUSD Trend-Following Bot (MetaTrader 5 + Python)

An automated gold (XAUUSD) trading bot for MetaTrader 5. Strategy: EMA
crossover confirmed by an ADX trend filter, with ATR-based stop-loss /
take-profit and fixed-fractional (% risk) position sizing.

> ⚠️ **Trading risk.** This is educational software. Algorithmic trading can
> lose money fast. **Run on a DEMO account first** and only consider real
> funds after thorough backtesting + weeks of forward testing.

## Requirements

- **Windows** (the `MetaTrader5` Python package only works on Windows — it
  drives the Windows MT5 terminal). On Mac/Linux use a Windows VM or a cheap
  Windows VPS. You're on macOS, so this is the one setup step you can't skip.
- Python 3.9–3.12
- MetaTrader 5 terminal installed and **logged into your broker account**

## Setup

```bash
pip install -r requirements.txt
```

1. Open MT5, log into your (demo) account.
2. In **Market Watch**, find the exact gold symbol name — brokers vary
   (`XAUUSD`, `XAUUSD.r`, `GOLD`, `XAUUSDm`…). Put it in `config.py` → `SYMBOL`.
3. (Optional) set `MT5_LOGIN/PASSWORD/SERVER` in `config.py`, or just leave
   them `None` and let the bot attach to the already-logged-in terminal.

## Backtest first

```bash
python backtest.py 5000      # replay last 5000 bars
```

Tune `EMA_FAST`, `EMA_SLOW`, `ADX_MIN`, `ATR_SL_MULT`, `ATR_TP_MULT` in
`config.py` and re-run. Look for: profit factor > 1.3, sane max drawdown,
enough trades to be meaningful (50+). The built-in backtester is simplified
(rough spread, bar-range fills) — also use MT5's own Strategy Tester for a
second opinion.

## ML filter (scores each crossover as likely-win/lose)

The bot can run a machine-learning model as a **filter**: it never invents
trades, it only vetoes crossovers it scores below `ML_MIN_PROBA`. Pure rule
strategy still runs underneath — set `ML_ENABLED = False` to disable.

How it learns: every historical EMA-crossover (that passes the ADX filter) is
labeled a **win** or **loss** by simulating its ATR stop/target forward in
time. A gradient-boosting classifier then learns, from direction-aware
features (ADX, ATR regime, RSI, EMA separation, recent momentum, time-of-day),
which setups tend to win.

```bash
python train_ml.py 40000      # train on the last 40k bars
```

It prints the metric that actually matters — **does filtering beat taking
every trade?**:

```
Baseline win rate (take every crossover): 41.2%
Holdout ROC-AUC:  0.612   (0.5 = no skill, >0.55 is useful)
With filter threshold 0.55 on the holdout set:
  Trades kept:        58/121 (48%)
  Filtered win rate:  49.7%  (vs 41.0% unfiltered)
  Lift:               +8.7%   ✅ filter helps
```

If the lift is ~0 or negative, the model has no edge — don't deploy it
(`ML_ENABLED = False`) until you've improved features or have more data.
After training, `backtest.py` and `bot.py` automatically use `model.joblib`.

**Honest caveats.** You need a healthy sample (≥150 labeled crossovers) or
the model just memorizes noise. The split is chronological (train on the
past, test on the future) — never shuffle time series. A good holdout result
is necessary but not sufficient: always forward-test on demo. Retrain
periodically as market regimes shift.

> Both `train_ml.py` and the feature engineering live in `features.py`, which
> is the SINGLE source of features for training, backtest, and live — so the
> model sees identical inputs in all three (no train/serve skew).

## Run live (demo!)

```bash
python bot.py
```

It evaluates the strategy once per closed bar, opens at most one position,
and attaches an ATR stop & target. Closes early on an opposite EMA cross.
`Ctrl+C` to stop. The `MAGIC` number isolates the bot's trades from anything
you do manually.

## Files

| File | Purpose |
|------|---------|
| `config.py`     | All settings: connection, symbol, strategy, risk, ML |
| `indicators.py` | EMA / ATR / ADX / RSI (pure pandas, no TA-Lib) |
| `features.py`   | Shared feature engineering + labeling (single source) |
| `strategy.py`   | Entry & exit signal logic |
| `mt5_client.py` | Connect, fetch bars, size & place/close orders |
| `train_ml.py`   | Label crossovers, train the win/loss filter |
| `ml_filter.py`  | Load model, score live signals |
| `bot.py`        | Live trading loop |
| `backtest.py`   | Historical replay + stats |

## Ideas to improve

- Trade only during high-liquidity hours (London/NY overlap)
- Trailing stop instead of fixed TP
- Higher-timeframe trend filter (only long if H4 trend is up)
- ML signal *filter*: train a model to score crossovers as likely-win/lose
- News blackout (gold reacts violently to CPI/FOMC/NFP)
