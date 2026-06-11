"""Loads the trained model and scores a live signal's win probability."""
import os

import joblib

import config
import features as feat


class MLFilter:
    def __init__(self, path: str = None):
        path = path or config.ML_MODEL_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model '{path}' not found. Train it first: python train_ml.py"
            )
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.feature_names = bundle["feature_names"]
        self.min_proba = config.ML_MIN_PROBA
        # guard against silent skew if features.py changed after training
        if self.feature_names != feat.FEATURE_NAMES:
            raise RuntimeError(
                "Feature set changed since training — retrain: python train_ml.py"
            )

    def win_proba(self, df, direction: int) -> float:
        """Probability the trade in `direction` wins, scored on the last bar."""
        df = feat.add_base_columns(df)
        row = df.iloc[-1].to_dict()
        x = [feat.feature_vector(row, direction)]
        return float(self.model.predict_proba(x)[0][1])

    def win_proba_row(self, row, direction: int) -> float:
        """Score a single row that already has base columns (used by backtest)."""
        x = [feat.feature_vector(row, direction)]
        return float(self.model.predict_proba(x)[0][1])

    def passes(self, df, direction: int):
        """Return (allowed, probability)."""
        p = self.win_proba(df, direction)
        return p >= self.min_proba, p
