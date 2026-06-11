"""
Live trading loop for the XAUUSD trend-following bot.

Run on a Windows machine with MT5 installed and logged in:
    python bot.py

It checks once per new CLOSED bar, evaluates the strategy, and places /
manages a single position with ATR-based stop & target. Risk per trade is
capped at RISK_PER_TRADE of equity.

START ON A DEMO ACCOUNT. Verify behavior before risking real money.
"""
import time
import traceback

import MetaTrader5 as mt5

import config
import mt5_client as broker
from strategy import compute_signal, exit_signal


def run():
    broker.connect()

    ml = None
    if config.ML_ENABLED:
        from ml_filter import MLFilter
        ml = MLFilter()
        print(f"ML filter ON (min win-proba {config.ML_MIN_PROBA:.2f}).")

    print(f"Trading {config.SYMBOL} on {config.TIMEFRAME}. "
          f"Risk {config.RISK_PER_TRADE:.1%}/trade. Ctrl+C to stop.\n")

    last_bar_time = None
    try:
        while True:
            df = broker.get_bars(500)
            current_bar_time = df.index[-1]

            # only act once per newly closed bar
            if current_bar_time == last_bar_time:
                time.sleep(config.POLL_SECONDS)
                continue
            last_bar_time = current_bar_time

            positions = broker.open_positions()
            signal = compute_signal(df)
            print(f"[{current_bar_time}] close={df['close'].iloc[-1]:.2f} "
                  f"| {signal.reason} | open={len(positions)}")

            # --- manage existing position ---
            if positions:
                pos = positions[0]
                pos_dir = +1 if pos.type == mt5.POSITION_TYPE_BUY else -1
                if exit_signal(df, pos_dir):
                    print("  exit signal -> closing")
                    broker.close_position(pos)
                continue  # one position at a time; don't open a new one this bar

            # --- look for entry ---
            if signal.direction != 0 and len(positions) < config.MAX_OPEN_POSITIONS:
                if ml is not None:
                    allowed, proba = ml.passes(df, signal.direction)
                    print(f"  ML win-proba {proba:.2f} -> "
                          f"{'TAKE' if allowed else 'VETO'}")
                    if not allowed:
                        time.sleep(config.POLL_SECONDS)
                        continue
                broker.place_order(signal.direction, signal.sl_distance, signal.tp_distance)

            time.sleep(config.POLL_SECONDS)

    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception:
        traceback.print_exc()
    finally:
        broker.shutdown()


if __name__ == "__main__":
    run()
