"""
Prediction drift monitoring utilities.
"""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import ks_2samp

from src.config import MONITORING_LOG_PATH


def check_prediction_drift(baseline_predictions, new_predictions) -> dict:
    """Compare baseline and new prediction distributions using a KS test."""
    # Reject invalid probability vectors before testing for drift.
    for a in map(np.asarray, (baseline_predictions, new_predictions)):
        if a.ndim != 1 or not a.size or a.dtype.kind not in "iuf" or not ((0 <= a) & (a <= 1)).all():
            raise ValueError("Expected a nonempty vector of finite probabilities in [0, 1].")
    stat, p_value = ks_2samp(baseline_predictions, new_predictions)
    if not (0 <= stat <= 1 and 0 <= p_value <= 1): raise ValueError("Invalid KS result")

    return {
        "timestamp_malaysia": datetime.now(ZoneInfo("Asia/Kuala_Lumpur")).isoformat(),
        "ks_statistic": float(stat),
        "p_value": float(p_value),
        "drift_detected": bool(p_value < 0.05),
    }


def save_monitoring_result(result: dict) -> None:
    """Append a monitoring result to the monitoring log JSON."""
    if MONITORING_LOG_PATH.exists():
        history = json.loads(MONITORING_LOG_PATH.read_text(encoding="utf-8"))
    else:
        history = []

    history.append(result)
    MONITORING_LOG_PATH.write_text(json.dumps(history, indent=4), encoding="utf-8")
