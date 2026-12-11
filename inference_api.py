"""Optional local inference API for a trained disaster image classifier.

Run from the repository root after training:
  DISASTERSENSE_MODEL_PATH=models/disaster-classifier/best.pt \
  DISASTERSENSE_VISION_API_KEY=your-private-key \
  uvicorn ml.inference_api:app --host 127.0.0.1 --port 8001

The service serves exactly the classes stored in the checkpoint and refuses
prediction requests until a real trained checkpoint is loaded. Its top softmax
value is an uncalibrated model score, not a calibrated probability.
"""

from __future__ import annotations

import hmac
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from ml.model import ARCHITECTURE, IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE, build_model

MODEL_PATH = Path(os.environ.get("DISASTERSENSE_MODEL_PATH", "models/disaster-classifier/best.pt")).expanduser()
# Serve an externally-downloaded Kaggle model (e.g. raxitgupta/disaster-models)
# by pointing this at the downloaded .pt and listing its class names in order.
EXTERNAL_MODEL_PATH = os.environ.get("DISASTERSENSE_EXTERNAL_MODEL", "").strip()
EXTERNAL_MODEL_CLASSES = os.environ.get("DISASTERSENSE_MODEL_CLASSES", "").strip()
EXTERNAL_MODEL_ARCH = os.environ.get("DISASTERSENSE_MODEL_ARCH", "").strip() or None
API_KEY = os.environ.get("DISASTERSENSE_VISION_API_KEY", "")
MAX_IMAGE_BYTES = 10 * 1024 * 1024
_state: dict[str, Any] = {"model": None, "device": None, "class_names": None, "metadata": None, "error": None}


def _load_external_model() -> bool:
    """Load the externally downloaded Kaggle model. Returns True on success."""
    from ml.external_model import load_external_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = [c.strip() for c in EXTERNAL_MODEL_CLASSES.split(",") if c.strip()] or None
    model, names, meta = load_external_model(EXTERNAL_MODEL_PATH, class_names, EXTERNAL_MODEL_ARCH)
    model.to(device)
    meta.setdefault("model_version", f"external:{Path(EXTERNAL_MODEL_PATH).name}")
    meta.setdefault("architecture", meta.get("format"))
    _state.update(model=model, device=device, class_names=names, metadata=meta, error=None)
    return True


def load_model() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Priority 1: externally downloaded Kaggle model, if configured.
    if EXTERNAL_MODEL_PATH:
        try:
            _load_external_model()
            return
        except Exception as error:
            _state.update(model=None, device=None, class_names=None, metadata=None,
                          error=f"External model load failed: {error}")
            return

    # Priority 2: native EfficientNet checkpoint produced by ml/train.py.
    if not MODEL_PATH.is_file():
        _state.update(model=None, device=None, class_names=None, metadata=None, error=f"Checkpoint not found: {MODEL_PATH}")
        return
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        class_names = checkpoint.get("class_names")
        if not isinstance(class_names, list) or len(class_names) < 2:
            raise ValueError("Checkpoint does not contain a valid class_names list.")
        if checkpoint.get("architecture") != ARCHITECTURE:
            raise ValueError(f"Unsupported checkpoint architecture: {checkpoint.get('architecture')}")
        model = build_model(num_classes=len(class_names), pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        model.eval()
        _state.update(model=model, device=device, class_names=class_names, metadata=checkpoint, error=None)
    except Exception as error:  # Keep health reachable for diagnostics.
        _state.update(model=None, device=None, class_names=None, metadata=None, error=str(error))


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield
    _state.update(model=None, device=None)


app = FastAPI(title="DisasterSense vision inference", version="2.0.0", lifespan=lifespan)


def check_api_key(provided: str | None) -> None:
    if API_KEY and (not provided or not hmac.compare_digest(provided, API_KEY)):
        raise HTTPException(status_code=401, detail="Invalid or missing inference service key")


def inference_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


@app.get("/health")
def health(x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
    check_api_key(x_api_key)
    metadata = _state["metadata"] or {}
    return {
        "ok": True,
        "model_loaded": _state["model"] is not None,
        "model_version": metadata.get("model_version"),
        "architecture": metadata.get("architecture"),
        "class_names": _state["class_names"] or [],
        "error": _state["error"],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
    check_api_key(x_api_key)
    if _state["model"] is None:
        raise HTTPException(status_code=503, detail="No trained checkpoint is loaded. Train a model and point DISASTERSENSE_MODEL_PATH at best.pt.")
    if file.content_type not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, WEBP, or BMP image.")
    payload = await file.read(MAX_IMAGE_BYTES + 1)
    if not payload or len(payload) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be between 1 byte and 10 MB.")
    try:
        with Image.open(io.BytesIO(payload)) as opened:
            image = opened.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="Uploaded file is not a readable image.") from error

    class_names: list[str] = _state["class_names"]
    tensor = inference_transform()(image).unsqueeze(0).to(_state["device"])
    with torch.inference_mode():
        probabilities = torch.softmax(_state["model"](tensor), dim=1)[0].cpu().tolist()
    top_index = max(range(len(probabilities)), key=probabilities.__getitem__)
    metadata = _state["metadata"]
    return {
        "predicted_class": class_names[top_index],
        "top_score": probabilities[top_index],
        "probabilities": {name: probabilities[index] for index, name in enumerate(class_names)},
        "class_names": class_names,
        "model_version": metadata.get("model_version"),
        "architecture": ARCHITECTURE,
        "score_semantics": "uncalibrated_softmax_score",
        "severity_prediction": None,
        "message": "Image classification only; categories do not encode severity, location, or emergency need.",
    }
