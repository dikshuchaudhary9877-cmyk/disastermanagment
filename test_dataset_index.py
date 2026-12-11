import tempfile
import unittest
from pathlib import Path

from ml.dataset_index import Sample, discover_classes, normalize_label, scan_dataset, stratified_split


class DatasetIndexTests(unittest.TestCase):
    def test_alias_and_unknown_label_mapping(self):
        self.assertEqual(normalize_label("Smoke (Only)"), "smoke")
        self.assertEqual(normalize_label("Wildfire"), "forest_fire")
        self.assertEqual(normalize_label("Volcano"), "volcanic_eruption")
        self.assertEqual(normalize_label("Sandstorm"), "dust_storm")
        self.assertEqual(normalize_label("Normal"), "non_disaster")
        # Unknown categories become a safe slug so new folders still train.
        self.assertEqual(normalize_label("Meteor Shower"), "meteor_shower")

    def test_scan_uses_nearest_class_folder(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            flood = root / "Flood"
            flood.mkdir()
            (flood / "a.jpg").write_bytes(b"x")
            nested = root / "train" / "Earthquake"
            nested.mkdir(parents=True)
            (nested / "b.png").write_bytes(b"x")
            samples = scan_dataset(root)
            labels = sorted(sample.label for sample in samples)
            self.assertEqual(labels, ["earthquake", "flood"])

    def test_discover_and_split_are_deterministic_and_complete(self):
        classes = ["flood", "earthquake", "cyclone", "wildfire"]
        samples = [Sample(Path(f"{label}/{i}.jpg"), label) for label in classes for i in range(10)]
        discovered = discover_classes(samples)
        self.assertEqual(discovered, sorted(classes))
        first = stratified_split(samples, discovered, seed=11)
        second = stratified_split(samples, discovered, seed=11)
        self.assertEqual(first, second)
        self.assertEqual(sum(map(len, first)), len(samples))
        for split in first:
            self.assertEqual({sample.label for sample in split}, set(classes))

    def test_classes_with_too_few_images_raise(self):
        classes = ["flood", "earthquake"]
        samples = [Sample(Path("flood/0.jpg"), "flood")]
        with self.assertRaises(ValueError):
            stratified_split(samples, classes)


if __name__ == "__main__":
    unittest.main()
