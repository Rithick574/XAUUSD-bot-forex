"""Thin wrapper around the MetaTrader5 package: connect, fetch bars, trade."""
import MetaTrader5 as mt5
import pandas as pd

import config

_TIMEFRAME_MAP = {
    "M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30, "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
}


def connect():
    """Initialize and (optionally) log into the terminal."""
    kwargs = {}
    if config.MT5_TERMINAL_PATH:
        kwargs["path"] = config.MT5_TERMINAL_PATH
    if config.MT5_LOGIN:
        kwargs.update(login=config.MT5_LOGIN,
                      password=config.MT5_PASSWORD,
                      server=config.MT5_SERVER)
    if not mt5.initialize(**kwargs):
        raise RuntimeError(f"MT5 initialize() failed: {mt5.last_error()}")

    # Make sure the symbol is visible in Market Watch
    if not mt5.symbol_select(config.SYMBOL, True):
        raise RuntimeError(f"Could not select symbol {config.SYMBOL}: {mt5.last_error()}")

    info = mt5.account_info()
    print(f"Connected. Account {info.login} | balance {info.balance} {info.currency} "
          f"| equity {info.equity}")
    return info


def shutdown():
    mt5.shutdown()


def get_bars(count: int = 500) -> pd.DataFrame:
    """Most recent `count` bars, oldest->newest. Drops the still-forming last bar."""
    tf = _TIMEFRAME_MAP[config.TIMEFRAME]
    rates = mt5.copy_rates_from_pos(config.SYMBOL, tf, 0, count)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No rates for {config.SYMBOL}: {mt5.last_error()}")
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("time")
    return df.iloc[:-1]  # drop the open/unfinished bar -> only closed bars


def open_positions():
    """Bot's own positions for this symbol (filtered by MAGIC)."""
    positions = mt5.positions_get(symbol=config.SYMBOL) or []
    return [p for p in positions if p.magic == config.MAGIC]


def _lot_for_risk(sl_distance: float) -> float:
    """Position size so that hitting the stop loses ~RISK_PER_TRADE of equity."""
    info = mt5.account_info()
    sym = mt5.symbol_info(config.SYMBOL)
    risk_cash = info.equity * config.RISK_PER_TRADE

    # value of a 1.0 lot move of `sl_distance` price units:
    # ticks = sl_distance / tick_size ; loss = ticks * tick_value * lots
    ticks = sl_distance / sym.trade_tick_size
    loss_per_lot = ticks * sym.trade_tick_value
    if loss_per_lot <= 0:
        return sym.volume_min

    lots = risk_cash / loss_per_lot
    # clamp to broker constraints
    step = sym.volume_step
    lots = max(sym.volume_min, min(sym.volume_max, round(lots / step) * step))
    return round(lots, 2)


def place_order(direction: int, sl_distance: float, tp_distance: float, comment="trend-bot"):
    sym = mt5.symbol_info_tick(config.SYMBOL)
    if direction > 0:
        order_type, price = mt5.ORDER_TYPE_BUY, sym.ask
        sl = price - sl_distance
        tp = price + tp_distance
    else:
        order_type, price = mt5.ORDER_TYPE_SELL, sym.bid
        sl = price + sl_distance
        tp = price - tp_distance

    lots = _lot_for_risk(sl_distance)
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": config.SYMBOL,
        "volume": lots,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": config.DEVIATION,
        "magic": config.MAGIC,
        "comment": comment,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(request)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        print(f"  ORDER FAILED retcode={result.retcode} {result.comment}")
    else:
        side = "BUY" if direction > 0 else "SELL"
        print(f"  {side} {lots} lots @ {price:.2f}  SL {sl:.2f}  TP {tp:.2f}")
    return result


def close_position(position):
    tick = mt5.symbol_info_tick(config.SYMBOL)
    if position.type == mt5.POSITION_TYPE_BUY:
        order_type, price = mt5.ORDER_TYPE_SELL, tick.bid
    else:
        order_type, price = mt5.ORDER_TYPE_BUY, tick.ask
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": config.SYMBOL,
        "volume": position.volume,
        "type": order_type,
        "position": position.ticket,
        "price": price,
        "deviation": config.DEVIATION,
        "magic": config.MAGIC,
        "comment": "trend-bot close",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(request)
    print(f"  CLOSE ticket {position.ticket} retcode={result.retcode}")
    return result
