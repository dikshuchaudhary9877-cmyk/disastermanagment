"""Folder-driven class indexing for disaster image datasets.

Classes are discovered from the dataset's subfolder names. You can train on any
set of categories (including all of the extended climate/disaster taxonomy) by
creating one folder per category and placing images inside it.

Only the Python standard library is used so this can be unit-tested without
PyTorch or a downloaded dataset.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DATASET_SLUG = "sarthaktandulje/disaster-damage-5class"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Canonical snake_case labels the web app understands. Folder names are mapped to
# these when recognized; unknown folders become a safe snake_case label so truly
# new categories still train without code changes.
CANONICAL_LABELS = (
    "heavy_rainfall", "flood", "flash_flood", "cyclone", "thunderstorm", "cloudburst",
    "landslide", "avalanche", "extreme_heat", "extreme_cold", "drought",
    "forest_fire", "fire", "smoke", "dense_fog", "hailstorm", "strong_winds",
    "storm_surge", "tsunami", "earthquake", "volcanic_eruption", "lightning",
    "dust_storm", "non_disaster",
)

# Folder-name aliases (compared after lowercasing and stripping non-alphanumerics).
_ALIASES: dict[str, str] = {
    "heavyrainfall": "heavy_rainfall", "heavyrain": "heavy_rainfall", "rainfall": "heavy_rainfall", "rain": "heavy_rainfall",
    "flood": "flood", "floods": "flood", "flooding": "flood", "urbanflood": "flood",
    "flashflood": "flash_flood", "flashfloods": "flash_flood",
    "cyclone": "cyclone", "cyclones": "cyclone", "hurricane": "cyclone", "typhoon": "cyclone",
    "thunderstorm": "thunderstorm", "thunderstorms": "thunderstorm", "storm": "thunderstorm", "storms": "thunderstorm",
    "cloudburst": "cloudburst",
    "landslide": "landslide", "landslides": "landslide", "mudslide": "landslide", "rockfall": "landslide",
    "avalanche": "avalanche", "avalanches": "avalanche",
    "extremeheat": "extreme_heat", "heatwave": "extreme_heat", "heat": "extreme_heat",
    "extremecold": "extreme_cold", "coldwave": "extreme_cold", "cold": "extreme_cold", "snow": "extreme_cold",
    "drought": "drought", "droughts": "drought",
    "forestfire": "forest_fire", "wildfire": "forest_fire", "wildfires": "forest_fire", "bushfire": "forest_fire",
    "fire": "fire", "fires": "fire", "flames": "fire", "urbanfire": "fire", "buildingfire": "fire",
    "smoke": "smoke", "smokeonly": "smoke", "onlysmoke": "smoke",
    "densefog": "dense_fog", "fog": "dense_fog", "mist": "dense_fog",
    "hailstorm": "hailstorm", "hail": "hailstorm",
    "strongwinds": "strong_winds", "strongwind": "strong_winds", "windstorm": "strong_winds", "gale": "strong_winds",
    "stormsurge": "storm_surge", "surge": "storm_surge",
    "tsunami": "tsunami", "tsunamis": "tsunami",
    "earthquake": "earthquake", "earthquakes": "earthquake", "quake": "earthquake", "seismic": "earthquake",
    "volcaniceruption": "volcanic_eruption", "volcano": "volcanic_eruption", "volcanic": "volcanic_eruption", "eruption": "volcanic_eruption", "lava": "volcanic_eruption",
    "lightning": "lightning", "lightningstrike": "lightning",
    "duststorm": "dust_storm", "sandstorm": "dust_storm", "dust": "dust_storm", "sand": "dust_storm",
    "normal": "non_disaster", "nondisaster": "non_disaster", "nodisaster": "non_disaster", "none": "non_disaster", "other": "non_disaster", "clear": "non_disaster",
}


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str


def slugify_label(folder_name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", folder_name.strip().lower()).strip("_")
    return cleaned or "unlabeled"


def normalize_label(folder_name: str) -> str:
    """Map a folder name to a canonical label, or to a safe slug if unknown."""
    compact = re.sub(r"[^a-z0-9]+", "", folder_name.strip().lower())
    if compact in _ALIASES:
        return _ALIASES[compact]
    return slugify_label(folder_name)


def _label_from_parents(image_path: Path, root: Path) -> str | None:
    try:
        relative_parent = image_path.parent.relative_to(root)
    except ValueError:
        return None
    parts = relative_parent.parts
    if not parts:
        return None  # Images directly in the root have no class folder.
    # Use the closest directory to the image as its class folder.
    return normalize_label(parts[-1])


def scan_dataset(root: str | Path) -> list[Sample]:
    """Index images under class-named subfolders. Symlinks are not followed."""
    root_path = Path(root).expanduser().resolve()
    if not root_path.exists() or not root_path.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root_path}")

    samples: list[Sample] = []
    for path in root_path.rglob("*"):
        if not path.is_file() or path.is_symlink() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = _label_from_parents(path, root_path)
        if label:
            samples.append(Sample(path=path, label=label))
    return sorted(samples, key=lambda sample: str(sample.path).lower())


def discover_classes(samples: list[Sample]) -> list[str]:
    """Return the sorted set of class labels present in the dataset."""
    labels = sorted({sample.label for sample in samples})
    if not labels:
        raise ValueError("No class folders with images were found.")
    return labels


def stratified_split(
    samples: list[Sample],
    class_names: list[str],
    seed: int = 42,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Return deterministic class-stratified train/validation/test lists."""
    import random

    if validation_fraction <= 0 or test_fraction <= 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must be positive and sum to less than 1.")

    grouped: dict[str, list[Sample]] = {label: [] for label in class_names}
    for sample in samples:
        if sample.label not in grouped:
            raise ValueError(f"Sample label {sample.label!r} is not in the provided class list.")
        grouped[sample.label].append(sample)

    too_small = {label: len(items) for label, items in grouped.items() if len(items) < 3}
    if too_small:
        raise ValueError(
            "Each class needs at least 3 images for train/validation/test splits. "
            f"Classes below the minimum: {too_small}"
        )

    rng = random.Random(seed)
    train: list[Sample] = []
    validation: list[Sample] = []
    test: list[Sample] = []
    for label in class_names:
        items = list(grouped[label])
        rng.shuffle(items)
        count = len(items)
        test_count = max(1, round(count * test_fraction))
        validation_count = max(1, round(count * validation_fraction))
        while test_count + validation_count >= count:
            if test_count >= validation_count and test_count > 1:
                test_count -= 1
            elif validation_count > 1:
                validation_count -= 1
            else:
                raise ValueError(f"Not enough {label!r} images to build all three splits.")
        test.extend(items[:test_count])
        validation.extend(items[test_count : test_count + validation_count])
        train.extend(items[test_count + validation_count :])

    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)
    return train, validation, test
