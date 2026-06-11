"""
Simple bar-by-bar backtest of the trend strategy on historical XAUUSD data.

Pulls history from MT5 (so run it on Windows too), replays each closed bar,
and reports win rate, profit factor, max drawdown and an equity curve summary.

This is a SIMPLIFIED simulator (next-bar-open fills, ATR SL/TP checked on
bar high/low, no spread/commission unless you add it). Treat results as a
sanity check, not gospel. Always forward-test on demo afterwards.

    python backtest.py 5000      # backtest the last 5000 bars
"""
import sys

import MetaTrader5 as mt5
import pandas as pd

import config
import mt5_client as broker
import features as feat

SPREAD_PRICE = 0.20   # approximate XAUUSD spread in price units; tune to broker
START_EQUITY = 10_000.0


def load(count):
    broker.connect()
    tf = broker._TIMEFRAME_MAP[config.TIMEFRAME]
    rates = mt5.copy_rates_from_pos(config.SYMBOL, tf, 0, count)
    broker.shutdown()
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.set_index("time")


def backtest(df, ml=None):
    df = feat.add_base_columns(df).dropna()

    equity = START_EQUITY
    pos = None          # dict: dir, entry, sl, tp, size, equity_curve idx
    trades = []
    curve = []
    vetoed = 0

    rows = df.itertuples()
    prev = next(rows)
    for r in rows:
        # ---- manage open position against this bar's range ----
        if pos:
            hit = None
            if pos["dir"] > 0:
                if r.low <= pos["sl"]:
                    hit = pos["sl"]
                elif r.high >= pos["tp"]:
                    hit = pos["tp"]
            else:
                if r.high >= pos["sl"]:
                    hit = pos["sl"]
                elif r.low <= pos["tp"]:
                    hit = pos["tp"]
            # opposite crossover exit at close
            crossed_up = prev.ema_fast <= prev.ema_slow and r.ema_fast > r.ema_slow
            crossed_dn = prev.ema_fast >= prev.ema_slow and r.ema_fast < r.ema_slow
            opp_exit = (pos["dir"] > 0 and crossed_dn) or (pos["dir"] < 0 and crossed_up)
            if hit is None and opp_exit:
                hit = r.close

            if hit is not None:
                pnl = pos["dir"] * (hit - pos["entry"]) * pos["size"]
                pnl -= SPREAD_PRICE * pos["size"]   # rough cost
                equity += pnl
                trades.append(pnl)
                pos = None

        # ---- look for new entry on the closed bar ----
        if pos is None:
            crossed_up = prev.ema_fast <= prev.ema_slow and r.ema_fast > r.ema_slow
            crossed_dn = prev.ema_fast >= prev.ema_slow and r.ema_fast < r.ema_slow
            strong = r.adx > config.ADX_MIN
            direction = 0
            if crossed_up and strong:
                direction = +1
            elif crossed_dn and strong:
                direction = -1

            # ML filter: veto low-probability crossovers
            if direction != 0 and ml is not None:
                if ml.win_proba_row(r, direction) < config.ML_MIN_PROBA:
                    vetoed += 1
                    direction = 0

            if direction != 0:
                entry = r.close
                sl_dist = config.ATR_SL_MULT * r.atr
                tp_dist = config.ATR_TP_MULT * r.atr
                risk_cash = equity * config.RISK_PER_TRADE
                # size in "price units" terms: loss at SL = sl_dist * size = risk_cash
                size = risk_cash / sl_dist if sl_dist > 0 else 0
                pos = {
                    "dir": direction, "entry": entry,
                    "sl": entry - direction * sl_dist,
                    "tp": entry + direction * tp_dist,
                    "size": size,
                }
        curve.append(equity)
        prev = r

    return trades, curve, equity, vetoed


def report(trades, curve, equity, vetoed=0):
    if not trades:
        print("No trades generated. Loosen filters or use more data.")
        return
    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]
    gross_win = sum(wins)
    gross_loss = -sum(losses)
    pf = gross_win / gross_loss if gross_loss else float("inf")
    peak, max_dd = curve[0], 0.0
    for v in curve:
        peak = max(peak, v)
        max_dd = max(max_dd, (peak - v) / peak)

    print("\n=== Backtest results ===")
    print(f"Trades:        {len(trades)}")
    print(f"Win rate:      {len(wins) / len(trades):.1%}")
    print(f"Profit factor: {pf:.2f}")
    print(f"Net P/L:       {equity - START_EQUITY:,.2f}  "
          f"({(equity / START_EQUITY - 1):.1%})")
    print(f"Max drawdown:  {max_dd:.1%}")
    print(f"Final equity:  {equity:,.2f}")
    if vetoed:
        print(f"ML vetoed:     {vetoed} crossover(s) skipped by the filter")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    print(f"Loading last {n} {config.TIMEFRAME} bars of {config.SYMBOL}...")
    data = load(n)

    ml = None
    if config.ML_ENABLED:
        from ml_filter import MLFilter
        try:
            ml = MLFilter()
            print(f"ML filter ON (min win-proba {config.ML_MIN_PROBA:.2f}).")
        except FileNotFoundError:
            print("No model.joblib yet — backtesting the rule-only strategy. "
                  "Run train_ml.py to add the ML filter.")

    report(*backtest(data, ml))
