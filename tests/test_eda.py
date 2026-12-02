import ast
import csv
import tempfile
import unittest
from pathlib import Path

from eda import analyze


class EdaTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "dataset"
        self.output = Path(temporary.name) / "eda"
        self.source = self.root / "traffic_train" / "annotation.csv"
        self.source.parent.mkdir(parents=True)

    def write_annotations(self, annotations):
        with self.source.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "image_id", "street_id", "category_id", "supercategory",
                "width", "height", "bbox", "box_id",
            ])
            writer.writeheader()
            for box_id, (image_id, category_id, bbox) in enumerate(annotations):
                writer.writerow({
                    "image_id": image_id, "street_id": image_id,
                    "category_id": category_id, "supercategory": f"class{category_id}",
                    "width": 100, "height": 100, "bbox": str(bbox), "box_id": box_id,
                })

    def read_csv(self, name):
        with (self.output / name).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            return reader.fieldnames, list(reader)

    def test_cross_class_pairs_preserve_source_and_deduplicate_before_counting(self):
        self.write_annotations([
            (10, 1, [0, 0, 4, 4]),
            (10, 1, [0.0, 0, 4, 4]),  # Same-class duplicate uses the first source row.
            (10, 2, [0, 0, 4, 4]),    # Exact cross-class conflict is retained.
            (2, 1, [0, 0, 4, 4]),
            (2, 2, [0, 0, 3, 4]),     # IoU exactly 0.75 is included.
            (2, 2, [1, 0, 3, 4]),
        ])
        original = self.source.read_bytes()
        result = analyze(self.root, self.output)
        self.assertEqual(result["duplicates_removed"], 1)
        self.assertEqual(result["cross_class_conflicts"], 1)
        self.assertEqual(result["cross_class_overlap_pairs"], 3)
        self.assertEqual(result["cross_class_overlap_images"], 2)
        _, pairs = self.read_csv("cross_class_overlap_pairs.csv")
        self.assertEqual([float(pair["iou"]) for pair in pairs], [1.0, 0.75, 0.75])
        self.assertEqual(pairs[0]["image_id"], "10")
        self.assertEqual(pairs[0]["first_box_id"], "0")
        self.assertEqual(pairs[0]["first_source_row"], "2")
        self.assertEqual(pairs[0]["second_box_id"], "2")
        self.assertEqual(pairs[0]["second_source_row"], "4")
        with self.source.open(encoding="utf-8", newline="") as stream:
            source_rows = list(csv.DictReader(stream))
        for pair in pairs:
            self.assertNotEqual(pair["first_source_category_id"], pair["second_source_category_id"])
            for prefix in ("first", "second"):
                source = source_rows[int(pair[f"{prefix}_source_row"]) - 2]
                self.assertEqual(pair["image_id"], source["image_id"])
                self.assertEqual(pair["street_id"], source["street_id"])
                self.assertEqual(pair[f"{prefix}_source_category_id"], source["category_id"])
                self.assertEqual(pair[f"{prefix}_class_name"], source["supercategory"])
                self.assertEqual(pair[f"{prefix}_box_id"], source["box_id"])
                self.assertEqual(ast.literal_eval(pair[f"{prefix}_bbox_xywh"]),
                                 tuple(ast.literal_eval(source["bbox"])))
        _, images = self.read_csv("cross_class_overlap_images.csv")
        self.assertEqual([row["image_id"] for row in images], ["2", "10"])
        self.assertEqual([int(row["pair_count"]) for row in images], [2, 1])
        self.assertEqual([float(row["iou_min"]) for row in images], [0.75, 1.0])
        self.assertEqual([float(row["iou_max"]) for row in images], [0.75, 1.0])
        summary = (self.output / "summary.md").read_text(encoding="utf-8")
        self.assertIn("3 pairs across 2 images", summary)
        self.assertIn("Image IDs: 2, 10.", summary)
        self.assertIn("| 2 | 2 | 2 | 0.750000 | 0.750000 |", summary)
        self.assertEqual(self.source.read_bytes(), original)

    def test_same_class_other_image_and_below_threshold_pairs_are_excluded(self):
        self.write_annotations([
            (1, 1, [0, 0, 4, 4]),
            (1, 1, [0, 0, 4, 3]),  # Same class, IoU 0.75.
            (1, 2, [0, 0, 1, 4]),  # Different class, IoU below 0.50 with both boxes.
            (2, 2, [0, 0, 4, 4]),  # Same geometry, different image.
        ])
        result = analyze(self.root, self.output)
        self.assertEqual(result["cross_class_overlap_pairs"], 0)
        self.assertEqual(result["cross_class_overlap_images"], 0)
        for name, required_columns in (
            ("cross_class_overlap_pairs.csv", ["image_id", "iou", "first_source_category_id"]),
            ("cross_class_overlap_images.csv", ["image_id", "pair_count", "iou_min", "iou_max"]),
            ("cross_class_overlap_ge_050_pairs.csv", ["image_id", "iou", "first_source_row"]),
            ("cross_class_overlap_ge_050_images.csv", ["image_id", "pair_count", "iou_min", "iou_max"]),
            ("cross_class_overlap_050_to_075_pairs.csv", ["image_id", "iou", "first_box_id"]),
            ("cross_class_overlap_050_to_075_images.csv", ["image_id", "pair_count", "iou_min", "iou_max"]),
        ):
            with self.subTest(name=name):
                columns, rows = self.read_csv(name)
                self.assertEqual(rows, [])
                for column in required_columns:
                    self.assertIn(column, columns)
        summary = (self.output / "summary.md").read_text(encoding="utf-8")
        self.assertIn("0 pairs across 0 images", summary)
        self.assertIn("Image IDs: none.", summary)
        self.assertEqual(result["cross_class_overlap_ge_050_pairs"], 0)
        self.assertEqual(result["cross_class_overlap_ge_050_images"], 0)

    def test_cross_class_inspection_retains_lower_pairs_in_strong_overlap_images(self):
        self.write_annotations([
            (1, 1, [0, 0, 5, 4]),
            (1, 2, [0, 0, 3, 4]),      # IoU 0.60 must remain despite a strong pair in this image.
            (1, 1, [20, 0, 4, 4]),
            (1, 3, [20, 0, 3, 4]),     # Separate pair at exactly 0.75 belongs only to the high band.
            (10, 1, [0, 0, 5, 4]),
            (10, 2, [0, 0, 3, 4]),     # IoU 0.60.
            (10, 2, [0.0, 0, 3, 4]),   # Exact duplicate must not add a pair.
            (10, 2, [0, 0, 3.5, 4]),   # IoU 0.70; high same-class overlap is allowed.
            (2, 1, [0, 0, 5, 4]),
            (2, 2, [0, 0, 3, 4]),      # IoU 0.60; sort image 2 before image 10.
            (3, 1, [0, 0, 4, 4]),
            (3, 2, [0, 0, 2, 4]),      # IoU exactly 0.50 must be included.
        ])
        original = self.source.read_bytes()
        result = analyze(self.root, self.output)
        self.assertEqual(result["duplicates_removed"], 1)
        self.assertEqual(result["cross_class_overlap_pairs"], 1)
        self.assertEqual(result["cross_class_overlap_images"], 1)
        self.assertEqual(result["cross_class_overlap_ge_050_pairs"], 6)
        self.assertEqual(result["cross_class_overlap_ge_050_images"], 4)
        self.assertEqual(result["cross_class_overlap_050_to_075_pairs"], 5)
        self.assertEqual(result["cross_class_overlap_050_to_075_images"], 4)
        _, pairs = self.read_csv("cross_class_overlap_ge_050_pairs.csv")
        self.assertEqual([float(pair["iou"]) for pair in pairs], [0.75, 0.7, 0.6, 0.6, 0.6, 0.5])
        self.assertEqual({pair["image_id"] for pair in pairs}, {"1", "2", "3", "10"})
        _, lower_pairs = self.read_csv("cross_class_overlap_050_to_075_pairs.csv")
        self.assertEqual([float(pair["iou"]) for pair in lower_pairs], [0.7, 0.6, 0.6, 0.6, 0.5])
        _, high_pairs = self.read_csv("cross_class_overlap_pairs.csv")
        key = lambda row: (row["image_id"], row["first_box_id"], row["second_box_id"])
        self.assertEqual({key(row) for row in pairs}, {key(row) for row in high_pairs + lower_pairs})
        self.assertTrue({key(row) for row in high_pairs}.isdisjoint({key(row) for row in lower_pairs}))
        with self.source.open(encoding="utf-8", newline="") as stream:
            source_rows = list(csv.DictReader(stream))
        for pair in pairs:
            self.assertNotEqual(pair["first_source_category_id"], pair["second_source_category_id"])
            for prefix in ("first", "second"):
                source = source_rows[int(pair[f"{prefix}_source_row"]) - 2]
                self.assertEqual(pair["image_id"], source["image_id"])
                self.assertEqual(pair[f"{prefix}_box_id"], source["box_id"])
                self.assertEqual(pair[f"{prefix}_source_category_id"], source["category_id"])
        _, images = self.read_csv("cross_class_overlap_ge_050_images.csv")
        self.assertEqual([row["image_id"] for row in images], ["1", "2", "3", "10"])
        self.assertEqual([int(row["pair_count"]) for row in images], [2, 1, 1, 2])
        self.assertEqual(float(images[0]["iou_min"]), 0.6)
        self.assertEqual(float(images[0]["iou_max"]), 0.75)
        self.assertEqual(float(images[2]["iou_min"]), 0.5)
        self.assertEqual(float(images[2]["iou_max"]), 0.5)
        _, lower_images = self.read_csv("cross_class_overlap_050_to_075_images.csv")
        self.assertEqual([int(row["pair_count"]) for row in lower_images], [1, 1, 1, 2])
        summary = (self.output / "summary.md").read_text(encoding="utf-8")
        self.assertIn("No images are excluded", summary)
        self.assertIn("Images appearing in both cross-class bands: 1", summary)
        self.assertIn("Complete review: 6 pairs across 4 images.", summary)
        self.assertIn("| 1 | 0 | 1 | 0.600000 | yes |", summary)
        self.assertIn("IoU exactly 0.50 is included", summary)
        self.assertIn("(1 different-class pairs).", summary)
        self.assertEqual(self.source.read_bytes(), original)

    def test_same_class_inspection_separates_pairs_and_allows_shared_images(self):
        self.write_annotations([
            (1, 1, [0, 0, 5, 4]),
            (1, 1, [0, 0, 3, 4]),      # IoU 0.60 remains even with a high pair in this image.
            (1, 1, [20, 0, 4, 4]),
            (1, 1, [20, 0, 3, 4]),     # IoU exactly 0.75 belongs only to the high band.
            (10, 1, [0, 0, 5, 4]),
            (10, 1, [0.0, 0, 5, 4]),   # Exact duplicate must not add a pair.
            (10, 1, [0, 0, 3, 4]),     # IoU 0.60.
            (2, 2, [0, 0, 4, 4]),
            (2, 2, [0, 0, 2, 4]),      # IoU exactly 0.50 belongs to the lower band.
            (2, 2, [20, 0, 4, 4]),
            (2, 3, [20, 0, 4, 4]),     # Different-class overlap must not exclude this image.
            (3, 1, [0, 0, 4, 4]),
            (3, 1, [0, 0, 1, 4]),      # Same-class IoU below 0.50 must not appear.
            (4, 1, [0, 0, 5, 4]),      # Same geometry in another image is independent.
        ])
        original = self.source.read_bytes()
        result = analyze(self.root, self.output)
        self.assertEqual(result["duplicates_removed"], 1)
        self.assertEqual(result["same_class_overlap_pairs"], 1)
        self.assertEqual(result["same_class_overlap_images"], 1)
        self.assertEqual(result["same_class_overlap_050_to_075_pairs"], 3)
        self.assertEqual(result["same_class_overlap_050_to_075_images"], 3)
        _, high = self.read_csv("same_class_overlap_pairs.csv")
        _, lower = self.read_csv("same_class_overlap_050_to_075_pairs.csv")
        self.assertEqual([float(row["iou"]) for row in high], [0.75])
        self.assertEqual([float(row["iou"]) for row in lower], [0.6, 0.6, 0.5])
        high_keys = {(row["image_id"], row["first_box_id"], row["second_box_id"]) for row in high}
        lower_keys = {(row["image_id"], row["first_box_id"], row["second_box_id"]) for row in lower}
        self.assertTrue(high_keys.isdisjoint(lower_keys))
        self.assertEqual({row["image_id"] for row in high} & {row["image_id"] for row in lower}, {"1"})
        with self.source.open(encoding="utf-8", newline="") as stream:
            source_rows = list(csv.DictReader(stream))
        for pair in high + lower:
            self.assertEqual(pair["first_source_category_id"], pair["second_source_category_id"])
            self.assertNotEqual(pair["first_bbox_xywh"], pair["second_bbox_xywh"])
            for prefix in ("first", "second"):
                source = source_rows[int(pair[f"{prefix}_source_row"]) - 2]
                self.assertEqual(pair["image_id"], source["image_id"])
                self.assertEqual(pair[f"{prefix}_box_id"], source["box_id"])
                self.assertEqual(pair[f"{prefix}_source_category_id"], source["category_id"])
                self.assertEqual(ast.literal_eval(pair[f"{prefix}_bbox_xywh"]),
                                 tuple(ast.literal_eval(source["bbox"])))
        image_columns, images = self.read_csv("same_class_overlap_050_to_075_images.csv")
        self.assertEqual([row["image_id"] for row in images], ["1", "2", "10"])
        self.assertEqual([int(row["pair_count"]) for row in images], [1, 1, 1])
        self.assertEqual(float(images[1]["iou_min"]), 0.5)
        self.assertEqual(float(images[1]["iou_max"]), 0.5)
        summary = (self.output / "summary.md").read_text(encoding="utf-8")
        self.assertIn("disjoint by box pair, not by image", summary)
        self.assertIn("Images appearing in both same-class groups: 1.", summary)
        self.assertIn("| 0.50 <= IoU < 0.75 | 3 | 3 |", summary)
        self.assertEqual(self.source.read_bytes(), original)

    def test_same_class_reports_exclude_exact_duplicates_and_keep_empty_headers(self):
        self.write_annotations([
            (1, 1, [0, 0, 4, 4]),
            (1, 1, [0.0, 0, 4, 4]),
            (1, 2, [0, 0, 4, 4]),
            (2, 1, [0, 0, 4, 4]),
        ])
        result = analyze(self.root, self.output)
        self.assertEqual(result["duplicates_removed"], 1)
        for prefix in ("same_class_overlap", "same_class_overlap_050_to_075"):
            self.assertEqual(result[f"{prefix}_pairs"], 0)
            self.assertEqual(result[f"{prefix}_images"], 0)
            for suffix in ("pairs", "images"):
                with self.subTest(prefix=prefix, suffix=suffix):
                    fields, rows = self.read_csv(f"{prefix}_{suffix}.csv")
                    self.assertIn("image_id", fields)
                    self.assertEqual(rows, [])

    def test_image_summary_reports_iou_range(self):
        self.write_annotations([
            (1, 1, [0, 0, 4, 4]),
            (1, 2, [0, 0, 3, 4]),
            (1, 3, [0, 0, 4, 4]),
        ])
        result = analyze(self.root, self.output)
        self.assertEqual(result["cross_class_overlap_pairs"], 3)
        self.assertEqual(result["cross_class_overlap_images"], 1)
        _, images = self.read_csv("cross_class_overlap_images.csv")
        self.assertEqual(len(images), 1)
        self.assertEqual(int(images[0]["pair_count"]), 3)
        self.assertEqual(float(images[0]["iou_min"]), 0.75)
        self.assertEqual(float(images[0]["iou_max"]), 1.0)


if __name__ == "__main__":
    unittest.main()
