"""Download and INSPECT the Kaggle pre-trained disaster model.

This downloads `raxitgupta/disaster-models/pyTorch/default` with kagglehub and
reports exactly what is inside it (files, format, and — if it is a PyTorch
state_dict — its layer names and the size of the final classification layer).

Run locally (needs your Kaggle credentials configured for kagglehub):
  python -m pip install -r ml/requirements.txt
  python ml/download_model.py

IMPORTANT: This is a *pre-trained model download*, not training and not a
dataset. Use ml/external_model.py + ml/inference_api.py to serve it, or
ml/train.py (with an image-folder dataset) if you instead want to train/fine-tune.
"""

from __future__ import annotations

import json
from pathlib import Path

MODEL_HANDLE = "raxitgupta/disaster-models/pyTorch/default"


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def inspect_torch_file(path: Path) -> dict:
    """Best-effort inspection of a .pt/.pth file without assuming its format."""
    info: dict = {"file": str(path), "size": human_size(path.stat().st_size)}
    try:
        import torch
    except ImportError:
        info["note"] = "Install torch to inspect tensor contents."
        return info

    # 1) Try TorchScript (a self-contained, ready-to-run model).
    try:
        scripted = torch.jit.load(str(path), map_location="cpu")
        info["format"] = "torchscript"
        info["note"] = "Self-contained TorchScript model — can be served directly."
        del scripted
        return info
    except Exception:
        pass

    # 2) Try a normal torch.load (state_dict or full pickled model).
    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as error:
        info["format"] = "unknown"
        info["error"] = f"Could not torch.load: {error}"
        return info

    import torch.nn as nn

    if isinstance(obj, nn.Module):
        info["format"] = "full_module"
        info["note"] = "Pickled nn.Module — loadable but requires the original class on PYTHONPATH."
        return info

    # It is likely a dict: either a raw state_dict or a checkpoint wrapper.
    if isinstance(obj, dict):
        state = obj
        wrapper_keys = [k for k in obj.keys() if not hasattr(obj[k], "shape")]
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            info["checkpoint_keys"] = list(obj.keys())
            state = obj["state_dict"]
        info["format"] = "state_dict"
        tensor_keys = [k for k in state.keys() if hasattr(state[k], "shape")]
        info["num_tensors"] = len(tensor_keys)
        info["first_layers"] = tensor_keys[:6]
        info["last_layers"] = tensor_keys[-6:]
        # The final 2D weight usually reveals the number of output classes.
        final_classes = None
        for k in reversed(tensor_keys):
            shape = tuple(state[k].shape)
            if len(shape) == 2:
                final_classes = shape[0]
                info["final_layer"] = {"name": k, "shape": list(shape)}
                break
        if final_classes is not None:
            info["inferred_num_classes"] = final_classes
        # Rough architecture hint from key prefixes.
        joined = " ".join(tensor_keys[:40]).lower()
        for arch in ("efficientnet", "resnet", "vgg", "densenet", "mobilenet", "vit", "convnext", "inception"):
            if arch in joined:
                info["architecture_hint"] = arch
                break
        if wrapper_keys:
            info["non_tensor_keys"] = wrapper_keys[:10]
        return info

    info["format"] = f"other:{type(obj).__name__}"
    return info


def main() -> None:
    try:
        import kagglehub
    except ImportError:
        raise SystemExit("Install requirements first: python -m pip install -r ml/requirements.txt")

    print(f"Downloading Kaggle model: {MODEL_HANDLE}")
    print("kagglehub may require your Kaggle credentials/consent for this model.\n")
    path = Path(kagglehub.model_download(MODEL_HANDLE)).resolve()
    print(f"Path to model files: {path}\n")

    files = sorted(p for p in path.rglob("*") if p.is_file())
    print(f"Found {len(files)} file(s):")
    report = {"model_handle": MODEL_HANDLE, "path": str(path), "files": []}
    for f in files:
        entry = {"name": str(f.relative_to(path)), "size": human_size(f.stat().st_size)}
        if f.suffix.lower() in {".pt", ".pth", ".bin", ".ckpt"}:
            entry.update(inspect_torch_file(f))
        report["files"].append(entry)
        print(f"  - {entry['name']} ({entry['size']})"
              + (f" [{entry.get('format','')}" + (f", ~{entry['inferred_num_classes']} classes" if entry.get('inferred_num_classes') else "") + "]" if entry.get('format') else ""))

    # Look for any sidecar class list (classes.json / labels.txt).
    for candidate in ("classes.json", "labels.json", "labels.txt", "class_names.json"):
        hit = next((p for p in files if p.name.lower() == candidate), None)
        if hit:
            print(f"\nFound class list file: {hit.name}")
            report["class_file"] = str(hit.relative_to(path))

    out = path / "inspection_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote inspection report: {out}")
    print("\nNEXT STEPS:")
    print("  • If a .pt is 'torchscript' or 'state_dict' with inferred classes, serve it with:")
    print("      DISASTERSENSE_EXTERNAL_MODEL=<path to the .pt> \\")
    print("      DISASTERSENSE_MODEL_CLASSES='flood,earthquake,cyclone,wildfire' \\")
    print("      uvicorn ml.inference_api:app --host 127.0.0.1 --port 8001")
    print("  • Provide the class names IN THE SAME ORDER the model was trained on.")
    print("  • This is inference with a pre-trained model, not training.")


if __name__ == "__main__":
    main()
