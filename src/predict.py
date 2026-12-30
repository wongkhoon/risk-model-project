import hashlib
import json
from functools import cache

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import MODELS_DIR


class RiskModel:
    def __init__(self):
        cfg = json.loads((MODELS_DIR / "best_params_xgboost_v1.json").read_bytes())
        raw = (MODELS_DIR / "risk_model_xgboost_v1.ubj").read_bytes()
        if hashlib.sha256(raw).hexdigest() != cfg["source_model_sha256"] or xgb.__version__ != cfg["xgboost_version"]:
            raise ValueError("Check model or XGBoost version")
        self.model = xgb.Booster({"nthread": 4}, model_file=bytearray(raw))
        self.expected_features = cfg["feature_columns"]
        if self.model.feature_names != self.expected_features or json.loads(self.model.attr("categories")) != cfg["categories"]:
            raise ValueError("Model and schema disagree")
        self.types = dict.fromkeys(self.expected_features, "Float32")
        self.types.update({c: pd.CategoricalDtype(v) for c, v in cfg["categories"].items()})

    def predict_batch(self, df: pd.DataFrame) -> pd.Series:
        if df.empty or not df.columns.is_unique or set(df) != self.types.keys():
            raise ValueError("Supply a nonempty batch with exactly the trained columns")
        # Recode labels in training order. Reject any new nulls caused by conversion.
        raw = df[self.expected_features]
        X = raw.astype(object).astype(self.types)
        if not X.isna().equals(raw.isna()) or X.isna().all(axis=1).any() or np.isinf(X.select_dtypes("number")).any(axis=None):
            raise ValueError("Invalid value, unknown category or empty row")
        p = self.model.predict(xgb.DMatrix(X, enable_categorical=True, nthread=4))
        if not ((0 <= p) & (p <= 1)).all():
            raise ValueError("Invalid probabilities")
        return pd.Series(p, index=df.index, name="risk_probability")

    def predict_single(self, features: dict) -> float:
        return float(self.predict_batch(pd.DataFrame([features])).iloc[0])


get_model_instance = cache(RiskModel)  # Load once, on first use.
