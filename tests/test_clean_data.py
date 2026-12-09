import copy
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from omegaconf import OmegaConf

from src.analysis import _copy_split_context, prepare_analysis
from src.data import prepare, prepared_annotation_csv, read_annotations
from src.small_object_metrics import _load_validation_ground_truth


class CleanDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.root = self.folder / "raw"
        self.source = self.root / "traffic_train" / "annotation.csv"
        images = self.source.parent / "images"
        images.mkdir(parents=True)
        fields = ["image_id", "street_id", "category_id", "box_id", "file_name",
                  "width", "height", "bbox", "supercategory"]
        with self.source.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            box_id = 0
            for image_id in range(1, 8):
                Image.new("RGB", (64, 64), "white").save(images / f"{image_id}.png")
                for bbox in ([10, 10, 20, 20], [10, 10, 21, 20]):
                    writer.writerow(dict(image_id=image_id, street_id=image_id, category_id=image_id,
                                         box_id=box_id, file_name=f"{image_id}.png", width=64, height=64,
                                         bbox=str(bbox), supercategory=f"class{image_id}"))
                    box_id += 1
            for category in (1, 2):
                writer.writerow(dict(image_id=1, street_id=1, category_id=category, box_id=box_id,
                                     file_name="1.png", width=64, height=64, bbox="[10, 10, 20, 20]",
                                     supercategory=f"class{category}"))
                box_id += 1

    def manifest(self, directory):
        return json.loads((directory / "split.json").read_text(encoding="utf-8"))

    def test_cleaning_keeps_split_and_validation_ground_truth_uses_snapshot(self):
        before = self.source.read_bytes()
        baseline, cleaned = self.folder / "baseline", self.folder / "cleaned"
        prepare(self.root, baseline)
        prepare(self.root, cleaned, same_class_merge_iou=0.5)
        original, actual = self.manifest(baseline), self.manifest(cleaned)
        self.assertEqual(original["splits"], actual["splits"])
        self.assertEqual(actual["annotation_stats"]["unique_annotation_count"], 8)
        self.assertEqual(actual["annotation_stats"]["near_duplicate_annotations_removed"], 7)
        effective = prepared_annotation_csv(self.root, cleaned)
        images, _ = read_annotations(self.root, annotation_csv=effective)
        self.assertEqual(sum(len(row["labels"]) for row in images.values()), 8)
        from eda import analyze
        from visualize_image import _read_annotations
        self.assertEqual(analyze(self.root, self.folder / "eda", annotation_csv=effective)["boxes"], 8)
        self.assertEqual(sum(map(len, _read_annotations(self.root, annotation_csv=effective).values())), 8)
        dataset, _ = _load_validation_ground_truth(self.root, cleaned)
        val_ids = actual["splits"]["val"]
        self.assertEqual(len(dataset["annotations"]), sum(len(images[i]["labels"]) for i in val_ids))
        for subset, ids in actual["splits"].items():
            for image_id in ids:
                label = cleaned / "labels" / subset / f"{image_id}.txt"
                self.assertEqual(len(label.read_text().splitlines()), len(images[image_id]["labels"]))
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(prepare(self.root, cleaned, same_class_merge_iou=0.5), (cleaned / "data.yaml").resolve())
        changed_label = next((cleaned / "labels").rglob("*.txt"))
        label_bytes = changed_label.read_bytes()
        changed_label.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "label differs"):
            prepare(self.root, cleaned, same_class_merge_iou=0.5)
        changed_label.write_bytes(label_bytes)
        for options in ({}, {"same_class_merge_iou": 0.75}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "differs"):
                prepare(self.root, cleaned, **options)
        destination = self.folder / "artifact" / "split"
        _copy_split_context(cleaned, destination)
        self.assertEqual((destination / "effective_annotations.csv").read_bytes(), effective.read_bytes())
        self.assertTrue((destination / "cleaning_audit.csv").is_file())
        effective.write_text("altered", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "snapshot"):
            _load_validation_ground_truth(self.root, cleaned)
        with self.assertRaisesRegex(ValueError, "snapshot"):
            prepare(self.root, cleaned, same_class_merge_iou=0.5)

    def test_explicit_split_manifest_is_validated_and_retained(self):
        baseline = self.folder / "baseline"
        prepare(self.root, baseline)
        original = self.manifest(baseline)
        target = self.folder / "reused"
        prepare(self.root, target, same_class_merge_iou=0.5, split_manifest=baseline / "split.json")
        self.assertEqual(original["splits"], self.manifest(target)["splits"])
        for case in ("overlap", "missing", "duplicate", "source", "street"):
            broken = copy.deepcopy(original)
            if case == "overlap":
                broken["splits"]["val"].append(broken["splits"]["train"][0])
            elif case == "missing":
                broken["splits"]["train"].pop()
            elif case == "duplicate":
                broken["splits"]["train"].append(broken["splits"]["train"][0])
            elif case == "source":
                broken["preparation"]["csv_sha256"] = "different"
            else:
                from src.data import _reuse_split
                images, _ = read_annotations(self.root)
                train_id, val_id = original["splits"]["train"][0], original["splits"]["val"][0]
                images[train_id]["street_id"] = images[val_id]["street_id"]
                with self.assertRaisesRegex(ValueError, "same street"):
                    _reuse_split(images, broken, original["preparation"]["csv_sha256"])
                continue
            with self.subTest(case=case), self.assertRaises(ValueError):
                prepare(self.root, self.folder / case, same_class_merge_iou=0.5, split_manifest=broken)

    def test_analysis_rebuild_uses_saved_split_and_checks_cleaning_identity(self):
        cleaned = self.folder / "cleaned"
        prepare(self.root, cleaned, same_class_merge_iou=0.5)
        expected = self.manifest(cleaned)
        output = self.folder / "analysis"
        output.mkdir()
        (output / "run_manifest.json").write_text("{}", encoding="utf-8")
        cfg = OmegaConf.create({"seed": 42, "data": {
            "root": str(self.root), "prepared_dir": str(self.folder / "relocated"), "val_fraction": 0.2,
            "same_class_merge_iou": 0.5, "split_manifest": None,
        }, "analysis": {"run_dir": str(output)}})
        prepare_analysis(cfg, expected)
        self.assertEqual(self.manifest(Path(cfg.data.prepared_dir))["splits"], expected["splits"])
        self.assertTrue((output / "analysis_context" / "split" / "effective_annotations.csv").is_file())
        altered = copy.deepcopy(expected)
        altered["preparation"]["effective_csv_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "cleaning policy"):
            prepare_analysis(cfg, altered)

    def test_prepare_only_hydra_command_accepts_cleaning_option(self):
        output = self.folder / "cli"
        result = subprocess.run([
            sys.executable, "train.py", "prepare_only=true", "data.same_class_merge_iou=0.5",
            f'data.root="{self.root.as_posix()}"', f'data.prepared_dir="{output.as_posix()}"',
            f'output_dir="{(self.folder / "outputs").as_posix()}"',
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        manifest = self.manifest(output)
        self.assertEqual(manifest["annotation_stats"]["unique_annotation_count"], 8)
        self.assertEqual(manifest["preparation"]["effective_csv_sha256"],
                         hashlib.sha256((output / "effective_annotations.csv").read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
