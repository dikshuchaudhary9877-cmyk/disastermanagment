"""Train a tabular Nepal flood/landslide historical hazard classifier.

This trainer is for the Kaggle dataset:
  anittharu/nepal-landslide-and-flood-historical-data

It classifies the dataset's available INCIDENT/Hazard labels (typically flood
vs landslide) from meteorological/numeric features. It does NOT claim to predict
"no disaster" unless the downloaded dataset has an explicit non-event class.

Example after downloading:
  python ml/train_nepal_hazard_model.py \
    --data-dir data/kaggle/nepal-landslide-flood-historical \
    --target event_type

If target detection fails, first run ml/download_nepal_historical_dataset.py to
inspect the real column names, then pass --target explicitly.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATASET_HANDLE = "anittharu/nepal-landslide-and-flood-historical-data"
TARGET_CANDIDATES = [
    "event_type", "hazard_type", "disaster_type", "incident_type", "label",
    "target", "class", "hazard", "disaster",
]


def normalize(name: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix == ".xlsx":
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def discover_tables(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in {".csv", ".tsv", ".xlsx", ".parquet"})


def select_table(paths: list[Path], explicit: str | None) -> Path:
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"Specified data file does not exist: {candidate}")
    # Prefer files whose name includes historical, incident, flood, landslide, data.
    scored = sorted(paths, key=lambda path: sum(token in path.name.lower() for token in ["histor", "incident", "flood", "landslide", "data"]), reverse=True)
    if not scored:
        raise FileNotFoundError("No CSV/TSV/XLSX/Parquet files found under data directory.")
    return scored[0]


def choose_target(frame: pd.DataFrame, explicit: str | None) -> str:
    normalized = {normalize(column): str(column) for column in frame.columns}
    if explicit:
        if explicit in frame.columns:
            return explicit
        if normalize(explicit) in normalized:
            return normalized[normalize(explicit)]
        raise ValueError(f"Target column {explicit!r} not found. Columns: {list(frame.columns)}")
    for candidate in TARGET_CANDIDATES:
        if candidate in normalized:
            return normalized[candidate]
    raise ValueError("Could not automatically identify a target label column. Re-run the inspect script and pass --target explicitly.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/kaggle/nepal-landslide-flood-historical")
    parser.add_argument("--data-file", default=None, help="Optional explicit CSV/TSV/XLSX/Parquet path")
    parser.add_argument("--target", default=None, help="Exact target/incident label column")
    parser.add_argument("--output-dir", default="models/nepal-hazard-model")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=300)
    args = parser.parse_args()

    if not 0.1 <= args.test_size < 0.5:
        raise SystemExit("--test-size must be in [0.1, 0.5).")

    data_dir = Path(args.data_dir).expanduser().resolve()
    table_path = select_table(discover_tables(data_dir), args.data_file)
    frame = read_table(table_path)
    target_column = choose_target(frame, args.target)
    frame = frame.dropna(subset=[target_column]).copy()
    target = frame[target_column].astype(str).str.strip()
    counts = Counter(target)
    if len(counts) < 2:
        raise SystemExit(f"Target {target_column!r} has fewer than 2 classes: {dict(counts)}")
    if min(counts.values()) < 3:
        raise SystemExit(f"Every target class needs at least 3 rows for a stratified split: {dict(counts)}")

    # Numeric inputs only: meteorology/hydrology fields are the validated scope
    # for this baseline. Drop target plus likely leakage/ID columns.
    normalized_target = normalize(target_column)
    leakage_terms = ("id", "incident", "event", "disaster", "hazard", "label", "target", "casualt", "death", "damage")
    candidate_features = []
    for column in frame.select_dtypes(include=[np.number]).columns:
        normalized = normalize(column)
        if normalized == normalized_target or any(term in normalized for term in leakage_terms):
            continue
        candidate_features.append(str(column))
    if len(candidate_features) < 2:
        raise SystemExit(
            "Fewer than 2 safe numeric feature columns remained after leakage filtering. "
            f"Found numeric columns: {list(frame.select_dtypes(include=[np.number]).columns)}"
        )

    X = frame[candidate_features]
    y = target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    pipeline = Pipeline([
        ("features", ColumnTransformer([( "numeric", Pipeline([( "imputer", SimpleImputer(strategy="median"))]), candidate_features)], remainder="drop")),
        ("classifier", RandomForestClassifier(n_estimators=args.trees, random_state=args.seed, class_weight="balanced", n_jobs=-1, min_samples_leaf=2)),
    ])
    pipeline.fit(X_train, y_train)
    predicted = pipeline.predict(X_test)
    labels = sorted(counts)
    metrics = {
        "accuracy": accuracy_score(y_test, predicted),
        "macro_precision": precision_score(y_test, predicted, labels=labels, average="macro", zero_division=0),
        "macro_recall": recall_score(y_test, predicted, labels=labels, average="macro", zero_division=0),
        "macro_f1": f1_score(y_test, predicted, labels=labels, average="macro", zero_division=0),
        "classification_report": classification_report(y_test, predicted, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=labels).tolist(),
        "labels": labels,
        "test_rows": int(len(y_test)),
    }

    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "nepal_hazard_pipeline.joblib"
    joblib.dump(pipeline, model_path)

    explicit_non_event = any(normalize(label) in {"no_hazard", "no_disaster", "normal", "none", "negative"} for label in labels)
    metadata = {
        "dataset_handle": DATASET_HANDLE,
        "data_file": str(table_path),
        "target_column": target_column,
        "classes": labels,
        "class_counts": dict(counts),
        "feature_columns": candidate_features,
        "algorithm": "RandomForestClassifier(class_weight=balanced)",
        "model_version": f"nepal-hazard-rf-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "capability": "historical incident hazard-type classification",
        "can_predict_no_hazard": explicit_non_event,
        "limitations": [
            "This model only learns labels available in the downloaded data.",
            "If the data contains historical flood/landslide incidents only, it cannot estimate general no-event probability.",
            "Random train/test splits may overestimate performance if nearby or temporally related incidents leak across sets.",
            "Use time-based and geographic holdout validation before early-warning use.",
            "Prediction outputs require human and official-source validation.",
        ],
    }
    evaluation = {"metadata": metadata, "held_out_test": metrics}
    (output / "hazard_model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

    print("TRAINING COMPLETE (only for the downloaded data)")
    print(f"Data file: {table_path}")
    print(f"Target: {target_column}")
    print(f"Classes: {dict(counts)}")
    print(f"Features: {candidate_features}")
    print(f"Held-out accuracy: {metrics['accuracy']:.4f}")
    print(f"Held-out macro recall: {metrics['macro_recall']:.4f}")
    print(f"Held-out macro F1: {metrics['macro_f1']:.4f}")
    print(f"Saved model: {model_path}")
    print(f"Saved evaluation: {output / 'evaluation.json'}")
    if not explicit_non_event:
        print("WARNING: Dataset has no explicit non-event class. Present this as flood-vs-landslide/hazard-type classification, NOT flood occurrence prediction.")


if __name__ == "__main__":
    main()
