"""Download the public Disaster Damage 5-class Kaggle dataset locally.

The upstream project documents five hazards plus the Normal comparison class.
Kaggle may ask for login/consent; configure KaggleHub credentials locally.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dataset_index import DATASET_SLUG


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="data/kaggle/disaster-damage-5class",
        help="Directory where KaggleHub should store the dataset (default: %(default)s)",
    )
    args = parser.parse_args()
    destination = Path(args.output_dir).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    try:
        import kagglehub
    except ImportError as error:
        raise SystemExit("Install requirements first: python -m pip install -r ml/requirements.txt") from error

    print(f"Downloading Kaggle dataset: {DATASET_SLUG}")
    print("KaggleHub may require your Kaggle account credentials or consent for this dataset.")
    downloaded_path = kagglehub.dataset_download(DATASET_SLUG, output_dir=str(destination))
    resolved = Path(downloaded_path).resolve()
    print(f"Path to dataset files: {resolved}")

    from collections import Counter

    from dataset_index import scan_dataset

    samples = scan_dataset(resolved)
    counts = Counter(sample.label for sample in samples)
    print(f"Recognized {len(samples)} labeled images across {len(counts)} class folders:")
    for label in sorted(counts):
        print(f"  {label}: {counts[label]}")
    if not samples:
        print("No class-folder images were recognized. Inspect the extracted directory and pass its class-folder root to ml/train.py via --data-dir.")
    else:
        print("Add more category folders (e.g. cyclone/, wildfire/, tsunami/, dust_storm/) to train on additional disaster types.")


if __name__ == "__main__":
    main()
