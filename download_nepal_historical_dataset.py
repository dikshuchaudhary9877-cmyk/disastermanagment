"""Download and inspect the Nepal Landslide/Flood historical Kaggle dataset.

Dataset: anittharu/nepal-landslide-and-flood-historical-data

This is tabular historical incident + meteorology data, intended for a separate
flood/landslide hazard-type model. It is NOT compatible with the image classifier.

Run locally after configuring KaggleHub credentials:
  python -m pip install -r ml/requirements.txt
  python ml/download_nepal_historical_dataset.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

DATASET_HANDLE = "anittharu/nepal-landslide-and-flood-historical-data"
TARGET_CANDIDATES = {
    "event_type", "hazard_type", "disaster_type", "incident_type", "label",
    "target", "class", "hazard", "disaster",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/kaggle/nepal-landslide-flood-historical")
    args = parser.parse_args()
    destination = Path(args.output_dir).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    try:
        import kagglehub
        import pandas as pd
    except ImportError as error:
        raise SystemExit("Install requirements first: python -m pip install -r ml/requirements.txt") from error

    print(f"Downloading Kaggle dataset: {DATASET_HANDLE}")
    print("KaggleHub may ask for account credentials or dataset consent.\n")
    dataset_path = Path(kagglehub.dataset_download(DATASET_HANDLE, output_dir=str(destination))).resolve()
    print(f"Path to dataset files: {dataset_path}\n")

    files = sorted(path for path in dataset_path.rglob("*") if path.is_file())
    csv_files = [path for path in files if path.suffix.lower() in {".csv", ".tsv", ".xlsx", ".parquet"}]
    if not csv_files:
        print("No tabular CSV/TSV/XLSX/Parquet files were found. Inspect the downloaded folder manually.")
        return

    print("Tabular files discovered:")
    for path in csv_files:
        print(f"  - {path.relative_to(dataset_path)}")
        try:
            if path.suffix.lower() == ".tsv":
                frame = pd.read_csv(path, sep="\t", nrows=5)
            elif path.suffix.lower() == ".xlsx":
                frame = pd.read_excel(path, nrows=5)
            elif path.suffix.lower() == ".parquet":
                frame = pd.read_parquet(path).head(5)
            else:
                frame = pd.read_csv(path, nrows=5)
            columns = list(frame.columns)
            normalized = {str(column).strip().lower().replace(" ", "_") for column in columns}
            targets = sorted(normalized & TARGET_CANDIDATES)
            numeric = [str(column) for column in frame.select_dtypes(include="number").columns]
            print(f"    columns: {columns}")
            print(f"    likely targets: {targets or 'none detected'}")
            print(f"    numeric candidate features: {numeric}")
        except Exception as error:
            print(f"    could not preview file: {error}")

    print("\nNEXT STEPS")
    print("1. Read the exact target column printed above and verify its classes.")
    print("2. Train the tabular hazard model with:")
    print(f"   python ml/train_nepal_hazard_model.py --data-dir {dataset_path}")
    print("3. The trainer refuses to claim no-hazard prediction if the dataset has only historical incident rows.")
    print("4. It exports a real evaluation.json only after it trains on your downloaded data.")


if __name__ == "__main__":
    main()
