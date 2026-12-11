"""Serve the trained Nepal tabular flood/landslide hazard model.

Run after ml/train_nepal_hazard_model.py:
  DISASTERSENSE_HAZARD_MODEL_PATH=models/nepal-hazard-model/nepal_hazard_pipeline.joblib \
  DISASTERSENSE_HAZARD_API_KEY=private-secret \
  python -m uvicorn ml.nepal_hazard_inference_api:app --host 127.0.0.1 --port 8002

This is separate from the image model service. It serves only the actual target
classes and numeric feature schema exported by the trainer.
"""

from __future__ import annotations

import hmac
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path(os.environ.get("DISASTERSENSE_HAZARD_MODEL_PATH", "models/nepal-hazard-model/nepal_hazard_pipeline.joblib")).expanduser()
METADATA_PATH = Path(os.environ.get("DISASTERSENSE_HAZARD_METADATA_PATH", str(MODEL_PATH.parent / "hazard_model_metadata.json"))).expanduser()
API_KEY = os.environ.get("DISASTERSENSE_HAZARD_API_KEY", "")
_state: dict[str, Any] = {"pipeline": None, "metadata": None, "error": None}


class HazardRequest(BaseModel):
    features: dict[str, float | int | None]


def load_model() -> None:
    if not MODEL_PATH.is_file() or not METADATA_PATH.is_file():
        _state.update(pipeline=None, metadata=None, error=f"Model or metadata not found: {MODEL_PATH}")
        return
    try:
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        pipeline = joblib.load(MODEL_PATH)
        _state.update(pipeline=pipeline, metadata=metadata, error=None)
    except Exception as error:
        _state.update(pipeline=None, metadata=None, error=str(error))


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield
    _state.update(pipeline=None)


app = FastAPI(title="DisasterSense Nepal hazard model", version="1.0.0", lifespan=lifespan)


def check_key(value: str | None) -> None:
    if API_KEY and (not value or not hmac.compare_digest(value, API_KEY)):
        raise HTTPException(status_code=401, detail="Invalid or missing hazard model API key")


@app.get("/health")
def health(x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
    check_key(x_api_key)
    metadata = _state["metadata"] or {}
    return {
        "ok": True,
        "model_loaded": _state["pipeline"] is not None,
        "model_version": metadata.get("model_version"),
        "target_column": metadata.get("target_column"),
        "classes": metadata.get("classes", []),
        "feature_columns": metadata.get("feature_columns", []),
        "capability": metadata.get("capability"),
        "can_predict_no_hazard": metadata.get("can_predict_no_hazard"),
        "error": _state["error"],
    }


@app.post("/predict")
def predict(request: HazardRequest, x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
    check_key(x_api_key)
    pipeline = _state["pipeline"]
    metadata = _state["metadata"]
    if pipeline is None or metadata is None:
        raise HTTPException(status_code=503, detail="No trained Nepal hazard pipeline is loaded.")
    feature_columns = metadata.get("feature_columns", [])
    if not feature_columns:
        raise HTTPException(status_code=503, detail="Model metadata has no feature schema.")
    row = {column: request.features.get(column) for column in feature_columns}
    frame = pd.DataFrame([row], columns=feature_columns)
    predicted = str(pipeline.predict(frame)[0])
    probabilities: dict[str, float] = {}
    if hasattr(pipeline, "predict_proba"):
        values = pipeline.predict_proba(frame)[0]
        classes = [str(value) for value in pipeline.classes_]
        probabilities = {label: float(values[index]) for index, label in enumerate(classes)}
    top_score = max(probabilities.values()) if probabilities else None
    return {
        "predicted_class": predicted,
        "probabilities": probabilities,
        "top_score": top_score,
        "model_version": metadata.get("model_version"),
        "capability": metadata.get("capability"),
        "can_predict_no_hazard": metadata.get("can_predict_no_hazard"),
        "disclaimer": "Historical hazard-type model output only. Validate against official weather/gauge data and field reports.",
    }
