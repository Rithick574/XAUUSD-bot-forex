"""
Train the ML win/loss filter for EMA crossovers on XAUUSD.

What it does
------------
1. Pull historical bars from MT5 (run on Windows).
2. Find every EMA crossover that passes the ADX filter — the exact events
   that reach the ML gate live.
3. Label each by simulating its ATR stop/target forward (win=1, loss=0).
4. Train a gradient-boosting classifier on direction-aware features.
5. Report holdout AUC and — the metric that actually matters — whether
   filtering by the model beats taking every crossover.
6. Save model.joblib for the bot/backtest to use.

    python train_ml.py 40000     # train on the last 40k bars

NOTE: trees split on raw feature values, so no scaling is needed. The split
is CHRONOLOGICAL (train on older bars, test on newer) — never shuffle time
series, it leaks the future into the past.
"""
import sys

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

import MetaTrader5 as mt5

import config
import mt5_client as broker
import features as feat


def load_history(count: int) -> pd.DataFrame:
    broker.connect()
    tf = broker._TIMEFRAME_MAP[config.TIMEFRAME]
    rates = mt5.copy_rates_from_pos(config.SYMBOL, tf, 0, count)
    broker.shutdown()
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No history for {config.SYMBOL}: {mt5.last_error()}")
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.set_index("time")


def build_dataset(df: pd.DataFrame):
    """Return X (n, features), y (n,), and the integer bar index of each event."""
    df = feat.add_base_columns(df)
    events = feat.find_crossovers(df, require_adx=True)

    X, y, idx = [], [], []
    rows = df.reset_index(drop=True)
    for i, direction in events:
        label = feat.label_trade(df, i, direction)
        if label < 0:
            continue  # undecided within holding window — drop
        vec = feat.feature_vector(rows.iloc[i], direction)
        if not all(np.isfinite(v) for v in vec):
            continue  # warmup bars with NaN indicators
        X.append(vec)
        y.append(label)
        idx.append(i)
    return np.array(X, dtype=float), np.array(y, dtype=int), np.array(idx)


def main():
    n_bars = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    print(f"Loading last {n_bars} {config.TIMEFRAME} bars of {config.SYMBOL}...")
    df = load_history(n_bars)

    X, y, _ = build_dataset(df)
    n = len(y)
    print(f"\nCrossover events labeled: {n}")
    if n < 80:
        print("⚠️  Very few samples. Use more bars, a faster timeframe, or lower "
              "ADX_MIN. The model will be unreliable below ~150 events.")
        if n < 30:
            print("Aborting — not enough data to train.")
            return
    base_winrate = y.mean()
    print(f"Baseline win rate (take every crossover): {base_winrate:.1%}")

    # chronological split: train on the first 75%, test on the most recent 25%
    cut = int(n * 0.75)
    X_tr, X_te = X[:cut], X[cut:]
    y_tr, y_te = y[:cut], y[cut:]
    print(f"Train: {len(y_tr)}  |  Holdout: {len(y_te)}")

    model = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, random_state=42,
    )
    model.fit(X_tr, y_tr)

    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    try:
        auc = roc_auc_score(y_te, proba)
    except ValueError:
        auc = float("nan")  # holdout had a single class
    print(f"\nHoldout accuracy: {accuracy_score(y_te, pred):.1%}")
    print(f"Holdout ROC-AUC:  {auc:.3f}   (0.5 = no skill, >0.55 is useful)")

    # ---- the metric that matters: does the filter improve win rate? ----
    thr = config.ML_MIN_PROBA
    taken = proba >= thr
    print(f"\nWith filter threshold {thr:.2f} on the holdout set:")
    if taken.sum() == 0:
        print("  Model would take ZERO trades — lower ML_MIN_PROBA.")
    else:
        filt_winrate = y_te[taken].mean()
        kept = taken.mean()
        print(f"  Trades kept:        {taken.sum()}/{len(y_te)} ({kept:.0%})")
        print(f"  Filtered win rate:  {filt_winrate:.1%}  "
              f"(vs {y_te.mean():.1%} unfiltered)")
        lift = filt_winrate - y_te.mean()
        verdict = "✅ filter helps" if lift > 0.01 else "⚠️ little/no edge — retune"
        print(f"  Lift:               {lift:+.1%}   {verdict}")

    # ---- feature importances ----
    print("\nFeature importance:")
    for name, imp in sorted(zip(feat.FEATURE_NAMES, model.feature_importances_),
                            key=lambda t: -t[1]):
        print(f"  {name:<14} {imp:.3f}")

    # ---- retrain on ALL data and save (more data -> better live model) ----
    model.fit(X, y)
    joblib.dump(
        {"model": model, "feature_names": feat.FEATURE_NAMES,
         "n_samples": n, "symbol": config.SYMBOL, "timeframe": config.TIMEFRAME},
        config.ML_MODEL_PATH,
    )
    print(f"\nSaved {config.ML_MODEL_PATH}. The bot/backtest will use it when "
          f"ML_ENABLED=True.")


if __name__ == "__main__":
    main()
