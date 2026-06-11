"""
Smoke test: place ONE trade immediately, no signal required.

Use this to verify the full order pipeline on a DEMO account — connection,
risk-based position sizing, order placement, and ATR stop/target attachment —
without waiting for a real crossover. It calls the SAME mt5_client.place_order
the live bot uses, so a clean run here proves the live path works.

    python test_trade.py buy            # open a BUY, leave it running
    python test_trade.py sell           # open a SELL, leave it running
    python test_trade.py buy --close 10 # open a BUY, auto-close after 10s

SAFETY: aborts on a REAL/live account unless you pass --force. Don't.
"""
import sys
import time

import MetaTrader5 as mt5

import config
import mt5_client as broker
from indicators import atr
from strategy import compute_signal  # reused only for ATR-based distances


def main():
    args = sys.argv[1:]
    if not args or args[0] not in ("buy", "sell"):
        print("Usage: python test_trade.py buy|sell [--close SECONDS] [--force]")
        return
    direction = +1 if args[0] == "buy" else -1
    force = "--force" in args
    close_after = None
    if "--close" in args:
        close_after = int(args[args.index("--close") + 1])

    info = broker.connect()

    # --- safety: refuse real money unless forced ---
    if info.trade_mode == mt5.ACCOUNT_TRADE_MODE_REAL and not force:
        print("\n🛑 This is a REAL/live account. test_trade.py is for DEMO only.")
        print("   Switch MT5 to a demo account. (Override with --force at your "
              "own risk — NOT recommended.)")
        broker.shutdown()
        return
    if info.trade_mode == mt5.ACCOUNT_TRADE_MODE_REAL:
        print("⚠️  --force used on a REAL account. Placing a live trade!")

    # --- distances from current ATR, same as the live strategy ---
    df = broker.get_bars(200)
    atr_val = atr(df, config.ATR_PERIOD).iloc[-1]
    sl_dist = config.ATR_SL_MULT * atr_val
    tp_dist = config.ATR_TP_MULT * atr_val
    print(f"ATR={atr_val:.2f} -> SL distance {sl_dist:.2f}, TP distance {tp_dist:.2f}")

    print(f"Placing test {args[0].upper()} on {config.SYMBOL}...")
    result = broker.place_order(direction, sl_dist, tp_dist, comment="SMOKE-TEST")

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        print("Order did not go through — see retcode above. Common causes: "
              "Algo Trading button off, market closed (weekend), or wrong symbol.")
        broker.shutdown()
        return

    positions = broker.open_positions()
    print(f"Open positions now: {len(positions)}")

    if close_after is not None:
        print(f"Closing in {close_after}s...")
        time.sleep(close_after)
        for p in broker.open_positions():
            if p.comment == "SMOKE-TEST" or p.magic == config.MAGIC:
                broker.close_position(p)
        print("Closed. Pipeline verified end-to-end.")
    else:
        print("Trade left open. Close it manually in MT5, or run with --close N.")

    broker.shutdown()


if __name__ == "__main__":
    main()