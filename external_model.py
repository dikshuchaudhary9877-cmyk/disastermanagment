"""Flexible loader for an externally-downloaded PyTorch disaster model.

Supports the three common formats a Kaggle model can ship as:
  1. TorchScript  (torch.jit.load) — self-contained, best case.
  2. state_dict   (a dict of tensors) — we rebuild a matching torchvision
                  backbone from the inferred architecture + class count.
  3. full module  (a pickled nn.Module) — loaded directly if its class is importable.

Class names are supplied by the operator (same order the model was trained in),
via DISASTERSENSE_MODEL_CLASSES or a classes.json sidecar. We never invent them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def _build_backbone(arch: str, num_classes: int) -> nn.Module:
    """Rebuild a torchvision backbone with the right head for a state_dict."""
    import torchvision.models as m

    arch = arch.lower()
    if "efficientnet" in arch:
        model = m.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif "resnet50" in arch:
        model = m.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif "resnet" in arch:
        model = m.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif "mobilenet" in arch:
        model = m.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif "densenet" in arch:
        model = m.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif "vgg" in arch:
        model = m.vgg16(weights=None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture '{arch}'. Set DISASTERSENSE_MODEL_ARCH explicitly.")
    return model


def _infer_classes_from_state(state: dict[str, Any]) -> int | None:
    for key in reversed(list(state.keys())):
        value = state[key]
        if hasattr(value, "shape") and len(value.shape) == 2:
            return int(value.shape[0])
    return None


def _infer_arch_from_state(state: dict[str, Any]) -> str | None:
    joined = " ".join(list(state.keys())[:60]).lower()
    for arch in ("efficientnet", "resnet50", "resnet", "mobilenet", "densenet", "vgg", "convnext"):
        if arch in joined:
            return arch
    # Heuristic: classic resnet has "layer1.0.conv1.weight".
    if any(k.startswith("layer1.") for k in state.keys()):
        return "resnet"
    if any("features." in k for k in state.keys()):
        return "efficientnet"
    return None


def load_external_model(
    model_path: str | Path,
    class_names: list[str] | None,
    arch_override: str | None = None,
) -> tuple[nn.Module, list[str], dict[str, Any]]:
    """Load a model from any of the supported formats.

    Returns (model, class_names, meta). Raises with a clear message on failure.
    """
    path = Path(model_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"External model not found: {path}")

    meta: dict[str, Any] = {"path": str(path)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Optional sidecar class list.
    if not class_names:
        sidecar = path.parent / "classes.json"
        if sidecar.is_file():
            try:
                class_names = json.loads(sidecar.read_text())
                meta["class_source"] = "classes.json"
            except Exception:
                class_names = None

    # 1) TorchScript
    try:
        model = torch.jit.load(str(path), map_location=device)
        model.eval()
        meta["format"] = "torchscript"
        if not class_names:
            raise ValueError(
                "TorchScript model loaded but no class names were provided. "
                "Set DISASTERSENSE_MODEL_CLASSES or add classes.json."
            )
        return model, class_names, meta
    except ValueError:
        raise
    except Exception:
        pass  # not torchscript; continue

    obj = torch.load(str(path), map_location=device, weights_only=False)

    # 3) Full pickled module
    if isinstance(obj, nn.Module):
        obj.eval().to(device)
        meta["format"] = "full_module"
        if not class_names:
            raise ValueError("Pickled nn.Module loaded but no class names were provided.")
        return obj, class_names, meta

    # 2) state_dict (optionally wrapped in a checkpoint)
    if isinstance(obj, dict):
        state = obj["state_dict"] if "state_dict" in obj and isinstance(obj["state_dict"], dict) else obj
        # Strip common "module." prefixes from DataParallel training.
        state = { (k[7:] if k.startswith("module.") else k): v for k, v in state.items() }

        checkpoint_classes = obj.get("class_names") if isinstance(obj, dict) else None
        if not class_names and isinstance(checkpoint_classes, list):
            class_names = checkpoint_classes
            meta["class_source"] = "checkpoint"

        num_classes = _infer_classes_from_state(state)
        arch = arch_override or obj.get("architecture") or _infer_arch_from_state(state)
        if not arch:
            raise ValueError("Could not infer architecture from the state_dict. Set DISASTERSENSE_MODEL_ARCH.")
        if not num_classes:
            raise ValueError("Could not infer the number of classes from the state_dict.")
        if class_names and len(class_names) != num_classes:
            raise ValueError(
                f"Provided {len(class_names)} class names but the model has {num_classes} output classes."
            )
        if not class_names:
            raise ValueError(
                f"Model has {num_classes} classes but no class names were provided. "
                f"Set DISASTERSENSE_MODEL_CLASSES with {num_classes} comma-separated labels in training order."
            )

        model = _build_backbone(arch, num_classes)
        missing, unexpected = model.load_state_dict(state, strict=False)
        model.eval().to(device)
        meta.update({
            "format": "state_dict",
            "architecture": arch,
            "num_classes": num_classes,
            "missing_keys": len(missing),
            "unexpected_keys": len(unexpected),
        })
        if len(missing) > 20:
            raise ValueError(
                f"state_dict did not match a {arch} backbone ({len(missing)} missing keys). "
                "Set DISASTERSENSE_MODEL_ARCH to the correct architecture."
            )
        return model, class_names, meta

    raise ValueError(f"Unsupported model object type: {type(obj).__name__}")
