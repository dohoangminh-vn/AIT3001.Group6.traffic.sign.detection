import csv
import hashlib
import json
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image

from eda import _iou, analyze
from src.annotation_inspection import candidate_metrics


class GalleryParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.assets = []
        self.cards = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img":
            self.assets.append(attrs["src"])
        if tag == "article":
            self.cards.append(attrs)


class CandidateMetricTests(unittest.TestCase):
    def metrics(self, a, b):
        xyxy = lambda box: (box[0], box[1], box[0] + box[2], box[1] + box[3])
        return candidate_metrics(a, b, _iou(xyxy(a), xyxy(b)))

    def test_containment_is_priority_without_size_ratio_limit(self):
        result = self.metrics((0, 0, 10, 10), (0, 0, 30, 30))
        self.assertEqual(result["ios"], 1)
        self.assertEqual(result["tier"], "priority")
        self.assertEqual(result["reasons"], "high_ios")
        self.assertEqual(result["width_ratio"], 3)

    def test_ios_boundary_is_inclusive(self):
        first = (0, 0, 10, 10)
        self.assertEqual(self.metrics(first, (2, 0, 30, 30))["ios"], 0.8)
        self.assertIsNone(self.metrics(first, (2.01, 0, 30, 30)))

    def test_center_boundaries_are_inclusive_and_reasons_are_complete(self):
        first = (0, 0, 10, 10)
        close = self.metrics(first, (5, 0, 10, 10))
        self.assertEqual(close["center_distance"], 0.5)
        self.assertEqual(close["tier"], "priority")
        self.assertEqual(close["reasons"], "close_center;near_center")
        extended = self.metrics(first, (7.5, 0, 10, 10))
        self.assertEqual(extended["center_distance"], 0.75)
        self.assertEqual(extended["tier"], "extended")
        self.assertEqual(extended["reasons"], "near_center")
        self.assertIsNone(self.metrics(first, (7.51, 0, 10, 10)))

    def test_each_dimension_ratio_is_limited_inclusively(self):
        first = (0, 0, 10, 10)
        for second, field in (((-5, 6, 20, 10), "width_ratio"), ((6, -5, 10, 20), "height_ratio")):
            with self.subTest(field=field):
                result = self.metrics(first, second)
                self.assertEqual(result[field], 2)
                self.assertEqual(result["tier"], "extended")
        self.assertIsNone(self.metrics(first, (-5.05, 6, 20.1, 10)))
        self.assertIsNone(self.metrics(first, (6, -5.05, 10, 20.1)))

    def test_iou_half_identical_and_separate_objects_are_excluded(self):
        first = (0, 0, 10, 10)
        for other in ((0, 0, 10, 5), first, (10, 0, 10, 10), (50, 0, 10, 10)):
            with self.subTest(other=other):
                self.assertIsNone(self.metrics(first, other))

    def test_both_independent_rules_are_recorded(self):
        result = self.metrics((10, 10, 10, 10), (5, 5, 20, 20))
        self.assertEqual(result["tier"], "priority")
        self.assertEqual(result["reasons"], "high_ios;close_center;near_center")


class InspectionExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.root = self.folder / "dataset"
        self.source = self.folder / "effective_annotations.csv"
        self.output = self.folder / "eda"
        self.image_dir = self.root / "traffic_train" / "images"
        self.image_dir.mkdir(parents=True)

    def write_annotations(self, rows):
        with self.source.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "image_id", "street_id", "category_id", "supercategory", "width", "height",
                "bbox", "box_id", "file_name",
            ])
            writer.writeheader()
            for index, (image_id, category, bbox) in enumerate(rows):
                writer.writerow({
                    "image_id": image_id, "street_id": image_id, "category_id": category,
                    "supercategory": f"Biển cấm <{category}>", "width": 100, "height": 100,
                    "bbox": str(bbox), "box_id": index, "file_name": f"{image_id}.png",
                })
                image_path = self.image_dir / f"{image_id}.png"
                if not image_path.exists():
                    Image.new("RGB", (100, 100), "#e7effa").save(image_path)

    def analyze(self, output=None, inspect=True):
        return analyze(self.root, output or self.output, annotation_csv=self.source, inspect_low_iou=inspect)

    def read_csv(self, name):
        with (self.output / name).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            return reader.fieldnames, list(reader)

    def test_export_retains_all_pairs_identity_and_existing_eda(self):
        self.write_annotations([
            (1, 1, [10, 10, 10, 10]),
            (1, 1, [10, 10, 10, 10]),  # Exact dedup keeps first source row.
            (1, 2, [15, 10, 10, 10]),  # Priority center rule.
            (1, 1, [17.5, 10, 10, 10]),  # Extended relative to the first.
            (1, 2, [60, 60, 10, 10]),
            (1, 3, [60, 60, 10, 10]),  # High-IoU pair must not exclude image.
            (2, 1, [10, 10, 10, 10]),
            (2, 2, [10, 10, 30, 30]),  # Priority IoS, sorted first.
        ])
        baseline = self.folder / "baseline"
        self.analyze(baseline, inspect=False)
        old_tables = {p.name: p.read_bytes() for p in baseline.glob("*.csv")}
        original = self.source.read_bytes()
        image_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.image_dir.iterdir()}
        patch = self.folder / "annotation_patches" / "cross_class_v1" / "decisions.csv"
        patch.parent.mkdir(parents=True)
        patch.write_bytes(b"existing decisions\r\n")
        result = self.analyze()
        self.assertEqual(result["low_iou_candidate_pairs"], 3)
        self.assertEqual(result["low_iou_candidate_images"], 2)
        self.assertEqual(result["low_iou_priority_pairs"], 2)
        self.assertEqual(result["low_iou_extended_pairs"], 1)
        self.assertEqual(result["low_iou_same_class_pairs"], 1)
        self.assertEqual(result["low_iou_cross_class_pairs"], 2)
        _, pairs = self.read_csv("low_iou_candidate_pairs.csv")
        self.assertEqual([p["image_id"] for p in pairs], ["2", "1", "1"])
        self.assertEqual([p["tier"] for p in pairs], ["priority", "priority", "extended"])
        keys = [(p["image_id"], p["first_source_row"], p["second_source_row"]) for p in pairs]
        self.assertEqual(len(keys), len(set(keys)))
        with self.source.open(encoding="utf-8", newline="") as stream:
            source_rows = list(csv.DictReader(stream))
        for pair in pairs:
            for prefix in ("first", "second"):
                row = source_rows[int(pair[f"{prefix}_source_row"]) - 2]
                self.assertEqual(pair[f"{prefix}_box_id"], row["box_id"])
                self.assertEqual(pair[f"{prefix}_source_category_id"], row["category_id"])
                self.assertEqual(pair[f"{prefix}_class_name"], row["supercategory"])
        _, image_rows = self.read_csv("low_iou_candidate_images.csv")
        self.assertEqual([p["image_id"] for p in image_rows], ["1", "2"])
        self.assertEqual([int(p["pair_count"]) for p in image_rows], [2, 1])
        metadata = json.loads((self.output / "inspection" / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["annotation_csv_sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(metadata["annotation_csv"], str(self.source.resolve()))
        self.assertEqual(metadata["thresholds"]["extended_center_max_inclusive"], 0.75)
        page = (self.output / "inspection" / "index.html").read_text(encoding="utf-8")
        self.assertIn("Biển cấm &lt;1&gt;", page)
        self.assertIn("data-relation=", page)
        self.assertIn("image.addEventListener('input',filter)", page)
        parser = GalleryParser()
        parser.feed(page)
        self.assertEqual(len(parser.cards), 3)
        for filename in parser.assets:
            asset = self.output / "inspection" / filename
            self.assertTrue(asset.is_file(), filename)
            with Image.open(asset) as rendered:
                self.assertEqual(rendered.size, (1000, 1000) if filename.startswith("overview") else (1440, 510))
        for name, content in old_tables.items():
            self.assertEqual((self.output / name).read_bytes(), content, name)
        self.assertFalse((baseline / "inspection").exists())
        self.assertFalse((baseline / "low_iou_candidate_pairs.csv").exists())
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(patch.read_bytes(), b"existing decisions\r\n")
        for path, expected in image_hashes.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        self.assertIn("3 pairs across 2 images", (self.output / "summary.md").read_text(encoding="utf-8"))
        summary = (self.output / "summary.md").read_text(encoding="utf-8")
        self.assertIn("Box lồng / gần lồng nhau", summary)
        self.assertIn("1 fully contained pairs (IoS = 1)", summary)
        self.assertNotIn("](", summary)
        for priority in (1, 2, 3):
            self.assertIn(f"Ưu tiên {priority}", summary)
        for pair in pairs:
            self.assertIn(f"| {pair['image_id']} | {pair['first_box_id']} / {pair['second_box_id']} |", summary)
            self.assertIn(f"{float(pair['center_distance']):.6f}", summary)

    def test_empty_candidates_export_headers_and_empty_gallery(self):
        self.write_annotations([(1, 1, [0, 0, 10, 10]), (2, 1, [0, 0, 10, 10])])
        result = self.analyze()
        self.assertEqual(result["low_iou_candidate_pairs"], 0)
        for name in ("pairs", "images"):
            fields, rows = self.read_csv(f"low_iou_candidate_{name}.csv")
            self.assertIn("image_id", fields)
            self.assertEqual(rows, [])
        parser = GalleryParser()
        parser.feed((self.output / "inspection" / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(parser.cards, [])
        self.assertEqual(parser.assets, [])
        summary = (self.output / "summary.md").read_text(encoding="utf-8")
        self.assertIn("0 fully contained pairs (IoS = 1)", summary)
        self.assertIn("No qualifying pairs.", summary)

    def test_existing_output_and_source_dataset_are_protected(self):
        self.write_annotations([(1, 1, [0, 0, 10, 10])])
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("preserve", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "new, empty"):
            self.analyze()
        self.assertEqual(sentinel.read_text(), "preserve")
        with self.assertRaisesRegex(ValueError, "outside the source"):
            self.analyze(self.root / "report")

    def test_candidate_images_require_valid_image_metadata(self):
        self.write_annotations([(1, 1, [0, 0, 10, 10]), (1, 2, [0, 0, 30, 30])])
        Image.new("RGB", (50, 50)).save(self.image_dir / "1.png")
        with self.assertRaisesRegex(ValueError, "dimensions disagree"):
            self.analyze()


if __name__ == "__main__":
    unittest.main()
