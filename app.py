"""
FastAPI application for internal batch model serving.

This endpoint expects model-ready engineered features, not raw user input.
Because the trained model contains many features, this API is intended for
internal/system use rather than manual human entry.

Run
---
python -m uvicorn app:app --reload
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException

from src.predict import get_model_instance

app = FastAPI(
    title="Risk Model Batch Prediction API",
    description="Internal model-serving endpoint expecting full model-ready feature schema.",
)


@app.post("/predict-batch")
def predict_batch(data: List[Dict]) -> dict:
    """
    Generate predictions for a batch of model-ready records.

    Request body format:
    [
        {"feature_1": value, "feature_2": value, ...},
        {"feature_1": value, "feature_2": value, ...}
    ]
    """
    try:
        if not data:
            raise ValueError("Input batch is empty.")

        # Check keys before pandas fills omitted fields. Explicit nulls are allowed.
        model = get_model_instance()
        expected = set(model.expected_features)
        if any(row.keys() != expected for row in data):
            raise ValueError("Each loan must include exactly the expected features.")
        predictions = model.predict_batch(pd.DataFrame(data))
        return {"predictions": predictions.tolist()}

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
