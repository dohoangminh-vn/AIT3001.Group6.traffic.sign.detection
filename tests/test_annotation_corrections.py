import copy
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from omegaconf import OmegaConf
from PIL import Image

from review_annotations import export_review
from src.analysis import _copy_split_context, prepare_analysis, resolve_analysis
from src.annotation_cleaning import csv_text
from src.annotation_corrections import DECISION_FIELDS
from src.data import prepare, read_annotations
from src.small_object_metrics import _load_validation_ground_truth


class AnnotationCorrectionTests(unittest.TestCase):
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
        rows = []
        for category in range(1, 8):
            Image.new("RGB", (64, 64), "gray").save(images / f"{category}.png")
            rows.append(dict(image_id=category, street_id=category, category_id=category,
                             box_id=category * 100, file_name=f"{category}.png", width=64, height=64,
                             bbox="[10, 10, 20, 20]", supercategory=f"class {category}"))
        for box_id, category, bbox in ((101, 1, "[10, 10, 21, 20]"),
                                        (110, 2, "[10, 10, 20, 20]"),
                                        (120, 3, "[10, 10, 19, 20]")):
            rows.append({**rows[0], "box_id": box_id, "category_id": category,
                         "supercategory": f"class {category}", "bbox": bbox})
        self.source.write_bytes(csv_text(fields, rows).encode("utf-8"))
        self.before = self.source.read_bytes()
        self.base = self.folder / "base"
        split = {"preparation": {"csv_sha256": hashlib.sha256(self.before).hexdigest()},
                 "splits": {"train": list(range(2, 8)), "val": [1]}}
        prepare(self.root, self.base, same_class_merge_iou=0.5, split_manifest=split)
        self.patch_dir = self.folder / "patch"
        self.review_dir = self.folder / "review"
        self.review = export_review(self.root, self.base, self.patch_dir, self.review_dir)
        self.decisions = self.patch_dir / "decisions.csv"
        self.manifest_file = self.decisions.with_suffix(".manifest.json")

    def fill(self, actions=None):
        actions = actions or {100: ("keep", ""), 110: ("delete", ""), 120: ("relabel", "4")}
        with self.decisions.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row["action"], row["new_category_id"] = actions[int(row["box_id"])]
            row["note"] = "human review"
        self.write_decisions(rows)
        return rows

    def write_decisions(self, rows):
        self.decisions.write_bytes(csv_text(DECISION_FIELDS, rows).encode("utf-8-sig"))

    def prepared_manifest(self, directory):
        return json.loads((directory / "split.json").read_text(encoding="utf-8"))

    def corrected(self, target=None, **kwargs):
        target = target or self.folder / "corrected"
        prepare(self.root, target, same_class_merge_iou=0.5,
                annotation_corrections=self.decisions, **kwargs)
        return target

    def test_review_covers_shared_boxes_once_and_renders_separate_comparisons(self):
        self.assertEqual(self.review["review_box_keys"], [[1, 100], [1, 110], [1, 120]])
        self.assertEqual(len(list(self.review_dir.glob("image_1_boxes_*.png"))), 3)
        page = (self.review_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn("3 pairs / 1 images / 3 boxes", page)
        self.assertIn("new_category_id", page)
        self.assertNotIn(str(self.root), self.manifest_file.read_text(encoding="utf-8"))
        self.assertNotIn(b"\r\n", self.manifest_file.read_bytes())
        self.assertNotIn(b"\r\n", self.decisions.read_bytes())
        with Image.open(next(self.review_dir.glob("image_1_boxes_*.png"))) as image:
            self.assertEqual(image.size, (1440, 510))
        with self.assertRaisesRegex(ValueError, "not empty"):
            export_review(self.root, self.base, self.patch_dir, self.review_dir)

    def test_review_lists_lower_pairs_in_images_that_also_have_strong_overlap(self):
        other_root = self.folder / "mixed_bands_raw"
        shutil.copytree(self.root, other_root)
        source = other_root / "traffic_train" / "annotation.csv"
        with source.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        for row in rows:
            if row["box_id"] == "120":
                row["bbox"] = "[10, 10, 12, 20]"  # IoU 0.60 with each of the coincident strong boxes.
        source.write_bytes(csv_text(fields, rows).encode("utf-8"))
        baseline, patch_dir, report_dir = [self.folder / name for name in ("mixed_base", "mixed_patch", "mixed_report")]
        prepare(other_root, baseline, same_class_merge_iou=0.5)
        manifest = export_review(other_root, baseline, patch_dir, report_dir)
        self.assertEqual(manifest["review_box_keys"], [[1, 100], [1, 110], [1, 120]])
        with (report_dir / "pairs.csv").open(encoding="utf-8-sig", newline="") as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual(len(pairs), 3)
        lower = [pair for pair in pairs if pair["iou_band"] == "below_075"]
        self.assertEqual(len(lower), 2)
        self.assertTrue(all(pair["image_has_strong_overlap"] == "True" for pair in lower))
        page = (report_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn("Images in both bands: 1", page)
        self.assertIn("Boxes 100 / 120 | IoU=0.600000", page)
        self.assertTrue((report_dir / "image_1_boxes_100_120.png").is_file())

    def test_refresh_report_preserves_decisions_and_rejects_a_different_review(self):
        self.fill()
        original = self.decisions.read_bytes(), self.manifest_file.read_bytes()
        export_review(self.root, self.base, self.patch_dir, self.review_dir, refresh_report=True)
        self.assertEqual((self.decisions.read_bytes(), self.manifest_file.read_bytes()), original)
        self.assertTrue((self.review_dir / "pairs.csv").is_file())
        page = (self.review_dir / "index.html").read_bytes()
        with self.assertRaisesRegex(ValueError, "different review"):
            export_review(self.root, self.base, self.patch_dir, self.review_dir, iou=0.75, refresh_report=True)
        self.assertEqual((self.review_dir / "index.html").read_bytes(), page)
        self.assertEqual((self.decisions.read_bytes(), self.manifest_file.read_bytes()), original)

    def test_apply_keeps_geometry_source_and_split_and_updates_all_label_consumers(self):
        self.fill()
        target = self.corrected()
        original, actual = self.prepared_manifest(self.base), self.prepared_manifest(target)
        self.assertEqual(actual["splits"], original["splits"])
        self.assertEqual(self.source.read_bytes(), self.before)
        source_images, names = read_annotations(self.root, annotation_csv=target / "effective_annotations.csv")
        self.assertEqual(names[3], "class 4")
        self.assertEqual([label[0] for label in source_images[1]["labels"]], [0, 3])
        with (target / "effective_annotations.csv").open(encoding="utf-8", newline="") as stream:
            retained = {int(row["box_id"]): row for row in csv.DictReader(stream)}
        self.assertNotIn(101, retained)  # Removed by automatic cleaning before manual review.
        self.assertNotIn(110, retained)
        self.assertEqual(retained[120]["bbox"], "[10, 10, 19, 20]")
        self.assertEqual(retained[120]["category_id"], "4")
        self.assertEqual(retained[120]["supercategory"], "class 4")
        self.assertEqual(actual["annotation_stats"]["manual_annotations_deleted"], 1)
        self.assertEqual(actual["annotation_stats"]["manual_annotations_relabeled"], 1)
        for subset, ids in actual["splits"].items():
            for image_id in ids:
                label = target / "labels" / subset / f"{image_id}.txt"
                self.assertEqual(len(label.read_text().splitlines()), len(source_images[image_id]["labels"]))
        dataset, _ = _load_validation_ground_truth(self.root, target)
        self.assertEqual([row["category_id"] for row in dataset["annotations"]], [0, 3])
        self.assertEqual(len(dataset["annotations"]),
                         sum(len(source_images[i]["labels"]) for i in actual["splits"]["val"]))
        # Reuse validates both generated labels and the bundled decisions.
        self.corrected(target)
        (target / "annotation_corrections" / "decisions.csv").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "missing or altered"):
            self.corrected(target)

    def extra_review_fixture(self):
        with self.source.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        for image_id, box_id, category, bbox in ((2, 201, 2, "[18, 10, 20, 20]"),
                                                  (3, 310, 4, "[10, 10, 6, 6]")):
            base = next(row for row in rows if int(row["image_id"]) == image_id)
            rows.append({**base, "box_id": box_id, "category_id": category,
                         "supercategory": f"class {category}", "bbox": bbox})
        self.source.write_bytes(csv_text(fields, rows).encode("utf-8"))
        self.base = self.folder / "extra_base"
        prepare(self.root, self.base, same_class_merge_iou=0.5)
        self.patch_dir, self.review_dir = self.folder / "extra_patch", self.folder / "extra_report"
        self.review = export_review(self.root, self.base, self.patch_dir, self.review_dir)
        self.decisions = self.patch_dir / "decisions.csv"
        self.manifest_file = self.decisions.with_suffix(".manifest.json")

    def test_extend_review_preserves_decisions_and_applies_selected_same_class_low_iou_pairs(self):
        self.extra_review_fixture()
        self.fill()
        original = self.decisions.read_bytes()
        old_rows = list(csv.DictReader(original.decode("utf-8-sig").splitlines()))
        selected = [[2, 200, 201], [3, 300, 310]]
        manifest = export_review(self.root, self.base, self.patch_dir, self.review_dir, add_pairs=selected)
        self.assertEqual(manifest["additional_review_pairs"], selected)
        self.assertEqual(len(manifest["review_box_keys"]), 7)
        self.assertTrue(self.decisions.read_bytes().startswith(original))
        with self.decisions.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[:3], old_rows)
        self.assertEqual([row["action"] for row in rows[3:]], ["pending"] * 4)
        with self.assertRaisesRegex(ValueError, "pending"):
            self.corrected()
        page = (self.review_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn("Additional selected pairs", page)
        self.assertIn("center_distance=", page)
        self.assertTrue((self.review_dir / "image_2_boxes_200_201.png").is_file())
        self.assertTrue((self.review_dir / "image_3_boxes_300_310.png").is_file())
        with (self.review_dir / "pairs.csv").open(encoding="utf-8-sig", newline="") as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual(len(pairs), 5)
        self.assertEqual(sum(p["iou_band"] == "additional" for p in pairs), 2)
        self.assertEqual({p["class_relation"] for p in pairs if p["explicitly_selected"] == "True"}, {"same", "cross"})
        preserved = self.decisions.read_bytes(), self.manifest_file.read_bytes()
        export_review(self.root, self.base, self.patch_dir, self.review_dir, refresh_report=True)
        self.assertEqual((self.decisions.read_bytes(), self.manifest_file.read_bytes()), preserved)
        # Repeated/reversed selections are idempotent.
        export_review(self.root, self.base, self.patch_dir, self.review_dir,
                      add_pairs=[[2, 201, 200], [3, 300, 310], [2, 200, 201]])
        self.assertEqual((self.decisions.read_bytes(), self.manifest_file.read_bytes()), preserved)
        for row in rows[3:]:
            row["action"] = "delete" if int(row["box_id"]) in (201, 310) else "keep"
        self.write_decisions(rows)
        target = self.corrected()
        with (target / "effective_annotations.csv").open(encoding="utf-8-sig", newline="") as stream:
            remaining = {int(row["box_id"]) for row in csv.DictReader(stream)}
        self.assertTrue({200, 300}.issubset(remaining))
        self.assertTrue({201, 310}.isdisjoint(remaining))
        self.assertEqual(self.prepared_manifest(target)["annotation_stats"]["manual_reviewed_boxes"], 7)

    def test_invalid_additional_pairs_and_stale_coverage_do_not_modify_decisions(self):
        self.extra_review_fixture()
        original = self.decisions.read_bytes(), self.manifest_file.read_bytes()
        for selected in ([[2, 200, 999]], [[2, 200, 200]], [[2, 200, 300]], [[1, True, 110]]):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                export_review(self.root, self.base, self.patch_dir, self.review_dir, add_pairs=selected)
            self.assertEqual((self.decisions.read_bytes(), self.manifest_file.read_bytes()), original)
        self.fill()
        tampered = {**self.review, "additional_review_pairs": [[2, 200, 201]]}
        self.manifest_file.write_text(json.dumps(tampered), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "review coverage"):
            self.corrected()

    def test_new_review_can_start_with_explicit_pairs_without_duplicate_decisions(self):
        self.extra_review_fixture()
        selected = [[2, 200, 201], [1, 100, 110]]  # Second pair is already automatic.
        patch, report = self.folder / "new_selected_patch", self.folder / "new_selected_report"
        manifest = export_review(self.root, self.base, patch, report, add_pairs=selected)
        self.assertEqual(len(manifest["review_box_keys"]), 5)
        with (report / "pairs.csv").open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 4)

    def test_pending_missing_and_duplicate_decisions_fail_before_writing(self):
        with self.assertRaisesRegex(ValueError, "pending"):
            self.corrected()
        self.assertFalse((self.folder / "corrected").exists())
        rows = self.fill()
        for bad, message in ((rows[:-1], "every review box"), (rows + rows[:1], "Duplicate decision")):
            self.write_decisions(bad)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.corrected()

    def test_unknown_ids_stale_classes_and_invalid_categories_are_rejected(self):
        rows = self.fill()
        cases = (("box_id", "999", "Unknown review box"), ("image_id", "7", "Unknown review box"),
                 ("category_id", "7", "Original class"), ("class_name", "wrong", "Original class"),
                 ("new_category_id", "8", "Invalid category"))
        for field, value, message in cases:
            invalid = copy.deepcopy(rows)
            invalid[-1][field] = value
            self.write_decisions(invalid)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                self.corrected()

    def test_hash_cleaning_and_review_coverage_are_checked(self):
        self.fill()
        for field, value, message in (("source_csv_sha256", "bad", "source CSV hash"),
                                       ("base_effective_csv_sha256", "bad", "base snapshot"),
                                       ("same_class_merge_iou", 0.75, "cleaning policy"),
                                       ("review_box_keys", [[1, 100]], "review coverage")):
            manifest = {**self.review, field: value}
            self.manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                self.corrected()

    def test_deleting_last_box_and_creating_exact_duplicates_requires_explicit_resolution(self):
        self.fill({100: ("delete", ""), 110: ("delete", ""), 120: ("delete", "")})
        with self.assertRaisesRegex(ValueError, "every annotation"):
            self.corrected()
        self.fill({100: ("keep", ""), 110: ("relabel", "1"), 120: ("keep", "")})
        with self.assertRaisesRegex(ValueError, "exact same-class duplicate"):
            self.corrected()

    def test_no_second_automatic_merge_after_relabeling(self):
        self.fill({100: ("keep", ""), 110: ("delete", ""), 120: ("relabel", "1")})
        target = self.corrected()
        images, _ = read_annotations(self.root, annotation_csv=target / "effective_annotations.csv")
        self.assertEqual([label[0] for label in images[1]["labels"]], [0, 0])

    def test_evaluation_predictions_and_diagnostic_report_use_corrected_ground_truth(self):
        from src.diagnostics import _run_diagnostics
        from src.evaluation import collect_predictions

        self.fill()
        target = self.corrected()
        section = SimpleNamespace(device="cpu", imgsz=640, batch_size=1, amp=False, tile=False)
        cfg = SimpleNamespace(model=SimpleNamespace(imgsz=640),
                              evaluation=SimpleNamespace(inference=SimpleNamespace(max_detections=300)))
        model = MagicMock()
        model.predict.return_value = iter([SimpleNamespace(orig_shape=(64, 64), boxes=None)])
        records, _ = collect_predictions(model, target / "data.yaml", cfg, 0.001, 0.75, section)
        self.assertEqual([box["class_id"] for box in records[0]["ground_truths"]], [0, 3])
        checkpoint = self.folder / "best.pt"
        checkpoint.write_bytes(b"mock weights")
        cfg.diagnostic = SimpleNamespace(checkpoint=str(checkpoint), conf=0.25, match_iou=0.5,
                                         device="cpu", imgsz=640, batch_size=1, amp=False, tile=False)
        cfg.output_dir, cfg.seed = str(self.folder / "diagnostic_output"), 42
        model.predict.return_value = iter([SimpleNamespace(orig_shape=(64, 64), boxes=None)])
        with patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=MagicMock(return_value=model))}):
            output = _run_diagnostics(cfg, prepared_yaml=target / "data.yaml", checkpoint=checkpoint)
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["totals"]["ground_truths"], 2)
        self.assertEqual(report["totals"]["false_negatives"], 2)
        self.assertEqual(report["effective_csv_sha256"],
                         self.prepared_manifest(target)["preparation"]["effective_csv_sha256"])
        with (output / "errors.csv").open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual({row["ground_truth_class"] for row in csv.DictReader(stream)}, {"class 1", "class 4"})

    def test_explicit_different_split_is_rejected(self):
        self.fill()
        split = self.prepared_manifest(self.base)
        split["splits"]["train"], split["splits"]["val"] = split["splits"]["val"], split["splits"]["train"]
        with self.assertRaisesRegex(ValueError, "split differs"):
            self.corrected(split_manifest=split)

    def test_portable_patch_and_artifact_rebuild_without_original_paths(self):
        self.fill()
        target = self.corrected()
        expected = self.prepared_manifest(target)
        output = self.folder / "analysis"
        _copy_split_context(target, output / "split")
        (output / "run_manifest.json").write_text("{}", encoding="utf-8")
        relocated_root = self.folder / "new_mount"
        shutil.copytree(self.root, relocated_root)
        shutil.rmtree(self.patch_dir)
        cfg = OmegaConf.create({"seed": 42, "data": {
            "root": str(relocated_root), "prepared_dir": str(self.folder / "rebuilt"), "val_fraction": 0.2,
            "same_class_merge_iou": 0.5, "annotation_corrections": "/old/local/decisions.csv",
        }, "analysis": {"run_dir": str(output)}})
        prepare_analysis(cfg, expected)
        rebuilt = self.prepared_manifest(Path(cfg.data.prepared_dir))
        self.assertEqual(rebuilt["preparation"]["effective_csv_sha256"],
                         expected["preparation"]["effective_csv_sha256"])
        self.assertEqual(rebuilt["splits"], expected["splits"])
        self.assertEqual((Path(cfg.data.prepared_dir) / "effective_annotations.csv").read_bytes(),
                         (target / "effective_annotations.csv").read_bytes())
        saved = output / "split" / "annotation_corrections" / "decisions.csv"
        saved.write_bytes(saved.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "differ from the training manifest"):
            prepare_analysis(cfg, expected)

    def test_wandb_resolution_restores_decisions_for_both_post_training_stages(self):
        self.fill()
        target = self.corrected()
        artifact_root = self.folder / "artifact"
        _copy_split_context(target, artifact_root / "split")
        (artifact_root / "best.pt").write_bytes(b"checkpoint")
        (artifact_root / "run_manifest.json").write_text(json.dumps({"run_id": "abc", "run_name": "reviewed"}))
        saved = OmegaConf.load("configs/config.yaml")
        del saved.defaults
        del saved.hydra
        saved.model = OmegaConf.load("configs/model/yolov8.yaml")
        saved.data.annotation_corrections = "/gone/machine/decisions.csv"
        saved.data.same_class_merge_iou = 0.5
        OmegaConf.save(saved, artifact_root / "resolved_config.yaml", resolve=True)
        artifact = SimpleNamespace(entity="team", project="project", name="run_abc_model:v1",
                                   download=MagicMock(return_value=str(artifact_root)))
        wandb = MagicMock()
        wandb.Api.return_value.artifact.return_value = artifact
        shutil.rmtree(self.patch_dir)
        for section in ("evaluation", "diagnostic"):
            cfg = copy.deepcopy(saved)
            cfg.data.root = str(self.root)
            cfg.data.prepared_dir = str(self.folder / f"rebuilt_{section}")
            cfg.analysis.checkpoint = "wandb://team/project/run_abc_model:v1"
            cfg.analysis.run_dir = str(self.folder / section)
            cfg.analysis.cache_dir = str(self.folder / "cache")
            with patch.dict("sys.modules", {"wandb": wandb}):
                inherited, _, _, expected = resolve_analysis(cfg, section)
            prepare_analysis(inherited, expected)
            self.assertEqual(self.prepared_manifest(Path(inherited.data.prepared_dir))["preparation"]["effective_csv_sha256"],
                             self.prepared_manifest(target)["preparation"]["effective_csv_sha256"])

    def test_hydra_prepare_command_accepts_portable_patch(self):
        self.fill()
        target = self.folder / "cli"
        result = subprocess.run([
            sys.executable, "train.py", "prepare_only=true", "data.same_class_merge_iou=0.5",
            f'data.root="{self.root.as_posix()}"', f'data.prepared_dir="{target.as_posix()}"',
            f'data.annotation_corrections="{self.decisions.as_posix()}"',
            f'output_dir="{(self.folder / "outputs").as_posix()}"',
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.prepared_manifest(target)["preparation"]["annotation_corrections_sha256"],
                         hashlib.sha256(self.decisions.read_bytes()).hexdigest())

    def test_old_artifact_ignores_new_runtime_corrections(self):
        artifact_root = self.folder / "old_artifact"
        _copy_split_context(self.base, artifact_root / "split")
        (artifact_root / "best.pt").write_bytes(b"old checkpoint")
        (artifact_root / "run_manifest.json").write_text(json.dumps({"run_id": "old", "run_name": "original"}))
        saved = OmegaConf.load("configs/config.yaml")
        del saved.defaults
        del saved.hydra
        del saved.data.annotation_corrections  # A config written before this feature existed.
        saved.model = OmegaConf.load("configs/model/yolov8.yaml")
        saved.data.same_class_merge_iou = 0.5
        OmegaConf.save(saved, artifact_root / "resolved_config.yaml", resolve=True)
        cfg = copy.deepcopy(saved)
        cfg.data.annotation_corrections = str(self.decisions)  # Still pending; must not affect this old run.
        cfg.data.root = str(self.root)
        cfg.data.prepared_dir = str(self.folder / "old_rebuilt")
        cfg.analysis.checkpoint = "wandb://team/project/run_old_model:v0"
        cfg.analysis.run_dir = str(self.folder / "old_analysis")
        cfg.analysis.cache_dir = str(self.folder / "cache")
        artifact = SimpleNamespace(entity="team", project="project", name="run_old_model:v0",
                                   download=MagicMock(return_value=str(artifact_root)))
        wandb = MagicMock()
        wandb.Api.return_value.artifact.return_value = artifact
        with patch.dict("sys.modules", {"wandb": wandb}):
            inherited, _, _, expected = resolve_analysis(cfg)
        self.assertIsNone(inherited.data.annotation_corrections)
        prepare_analysis(inherited, expected)
        self.assertEqual(self.prepared_manifest(Path(inherited.data.prepared_dir))["preparation"]["effective_csv_sha256"],
                         self.prepared_manifest(self.base)["preparation"]["effective_csv_sha256"])

    def test_small_clean_gt_is_identical_for_raw_and_clean_trained_artifacts(self):
        from test_analysis import config
        from src.analysis import analysis_manifest_path, read_json, write_json
        from src.small_evaluation import _clean_config, _digest, _validate
        self.fill()
        corrected = self.corrected()
        split_path = self.folder / "fixed_split.json"
        write_json(split_path, self.review["split_manifest"])
        raw = self.folder / "raw_prepared"
        prepare(self.root, raw, split_manifest=split_path)
        raw_bytes = (raw / "split.json").read_bytes()
        clean_preparation = self.prepared_manifest(corrected)["preparation"]
        datasets, caches = [], []
        for name, training in (("raw", raw), ("reviewed", corrected)):
            source = self.folder / f"artifact_{name}"
            _copy_split_context(training, source / "split")
            (source / "best.pt").write_bytes(name.encode())
            write_json(source / "run_manifest.json", {"run_id": name, "run_name": name})
            saved = config()
            saved.data.same_class_merge_iou = None if name == "raw" else .5
            saved.data.annotation_corrections = None if name == "raw" else "/gone/decisions.csv"
            OmegaConf.save(saved, source / "resolved_config.yaml", resolve=True)
            cfg = config()
            cfg.small_evaluation.ground_truth = "clean"
            cfg.data.root = str(self.root)
            cfg.data.prepared_dir = str(raw)  # Existing raw cache must remain intact.
            cfg.data.same_class_merge_iou = .5
            cfg.data.annotation_corrections = str(self.decisions)
            cfg.data.split_manifest = str(split_path)
            cfg.analysis.run_dir = str(self.folder / f"analysis_{name}")
            cfg.analysis.checkpoint = f"wandb://e/p/run_{name}_model:v1"
            artifact = SimpleNamespace(entity="e", project="p", name=f"run_{name}_model:v1",
                                       download=MagicMock(return_value=str(source)))
            wandb = MagicMock()
            wandb.Api.return_value.artifact.return_value = artifact
            with patch.dict("sys.modules", {"wandb": wandb}):
                resolved, output, checkpoint, expected = resolve_analysis(cfg, "small_evaluation")
            self.assertEqual(resolved.data.same_class_merge_iou, .5)
            self.assertEqual(resolved.data.annotation_corrections, str(self.decisions))
            _validate(resolved)
            manifest_path = analysis_manifest_path(output, resolved)
            checkpoint_hash = read_json(manifest_path)["checkpoint_sha256"]
            clean = _clean_config(resolved, checkpoint_hash)
            caches.append(clean.data.prepared_dir)
            self.assertEqual(clean.data.prepared_dir, _clean_config(resolved, checkpoint_hash).data.prepared_dir)
            prepared = prepare_analysis(clean, expected, ground_truth="clean")
            self.assertTrue(prepared.is_file())
            manifest = read_json(manifest_path)
            self.assertEqual(manifest["ground_truth_source"], "clean")
            self.assertTrue(manifest["train_membership_verified"])
            self.assertEqual(manifest["training_annotation_preparation"], expected["preparation"])
            self.assertEqual(manifest["evaluation_annotation_preparation"]["effective_csv_sha256"],
                             clean_preparation["effective_csv_sha256"])
            self.assertEqual(read_json(output / "split/split.json"), expected)
            snapshot = output / "analysis_context/split"
            self.assertEqual((snapshot / "effective_annotations.csv").read_bytes(),
                             (corrected / "effective_annotations.csv").read_bytes())
            dataset, _ = _load_validation_ground_truth(self.root, clean.data.prepared_dir)
            datasets.append(_digest(dataset))
            self.assertEqual(len(dataset["annotations"]), 2)
            self.assertEqual(checkpoint.read_bytes(), name.encode())
            if name == "raw":
                # The explicit override is scoped to small evaluation only.
                for section in ("evaluation", "tuning", "diagnostic"):
                    cfg.analysis.run_dir = str(self.folder / f"normal_{section}")
                    with patch.dict("sys.modules", {"wandb": wandb}):
                        normal, _, _, _ = resolve_analysis(cfg, section)
                    self.assertIsNone(normal.data.same_class_merge_iou)
                    self.assertIsNone(normal.data.annotation_corrections)
                cfg.small_evaluation.ground_truth = "artifact"
                cfg.analysis.run_dir = str(self.folder / "normal_small")
                with patch.dict("sys.modules", {"wandb": wandb}):
                    normal, _, _, _ = resolve_analysis(cfg, "small_evaluation")
                self.assertIsNone(normal.data.same_class_merge_iou)
                self.assertIsNone(normal.data.annotation_corrections)
        self.assertEqual(datasets[0], datasets[1])
        self.assertNotEqual(caches[0], caches[1])
        self.assertEqual((raw / "split.json").read_bytes(), raw_bytes)

    def test_clean_override_keeps_source_train_and_review_guards(self):
        from test_analysis import config
        from src.analysis import write_json
        self.fill()
        cfg = config()
        cfg.data.root = str(self.root)
        cfg.data.prepared_dir = str(self.folder / "new_cache")
        cfg.data.same_class_merge_iou = .5
        cfg.data.annotation_corrections = str(self.decisions)
        cfg.analysis.run_dir = str(self.folder / "analysis")
        expected = self.prepared_manifest(self.base)
        split_path = self.folder / "fixed.json"
        write_json(split_path, expected)
        cfg.data.split_manifest = str(split_path)
        for problem in ("source", "train"):
            wrong = copy.deepcopy(expected)
            if problem == "source":
                wrong["preparation"]["csv_sha256"] = "changed"
            else:
                wrong["splits"]["train"], wrong["splits"]["val"] = wrong["splits"]["val"], wrong["splits"]["train"]
            with patch("src.data.prepare") as build:
                with self.assertRaisesRegex(ValueError, "differs from the training run"):
                    prepare_analysis(cfg, wrong, ground_truth="clean")
                build.assert_not_called()
        # Pending decisions still fail while preparing GT, before any inference.
        rows = self.fill()
        rows[0]["action"] = "pending"
        self.write_decisions(rows)
        with self.assertRaisesRegex(ValueError, "pending"):
            prepare_analysis(cfg, expected, ground_truth="clean")
        self.assertFalse(Path(cfg.data.prepared_dir).exists())

    def test_overall_fasterrcnn_evaluation_applies_requested_review_to_raw_checkpoint(self):
        from test_analysis import config
        from src.analysis import analysis_manifest_path, read_json, write_json
        from src.diagnostics import _load_dataset, _read_ground_truth
        from src.evaluation import run_evaluation
        self.fill()
        split_path = self.folder / "fixed.json"
        write_json(split_path, self.review["split_manifest"])
        raw = self.folder / "raw_prepared"
        prepare(self.root, raw, split_manifest=split_path)
        raw_bytes = (raw / "split.json").read_bytes()
        source = self.folder / "artifact_raw"
        _copy_split_context(raw, source / "split")
        (source / "best.pt").write_bytes(b"raw-trained weights")
        write_json(source / "run_manifest.json", {"run_id": "raw", "run_name": "raw"})
        saved = config()
        saved.model = OmegaConf.load("configs/model/fasterrcnn.yaml")
        OmegaConf.save(saved, source / "resolved_config.yaml", resolve=True)
        cfg = config()
        cfg.model = saved.model
        cfg.evaluation.ground_truth = "clean"
        cfg.evaluation.device = "cpu"
        cfg.tracking.mode = "disabled"
        cfg.data.root, cfg.data.prepared_dir = str(self.root), str(raw)
        cfg.data.split_manifest = str(split_path)
        cfg.data.same_class_merge_iou = .5
        cfg.data.annotation_corrections = str(self.decisions)
        cfg.analysis.run_dir = str(self.folder / "overall")
        cfg.analysis.checkpoint = "wandb://e/p/run_raw_model:v1"
        wandb = MagicMock()
        wandb.Api.return_value.artifact.return_value = SimpleNamespace(
            entity="e", project="p", name="run_raw_model:v1", download=lambda **_: str(source))

        def perfect_predictions(model, data_yaml, *args):
            images, labels, names = _load_dataset(data_yaml)
            rows = []
            for image in images:
                gt = _read_ground_truth(labels / f"{image.stem}.txt", 64, 64)
                rows.append({"image": image.name, "ground_truths": gt,
                             "predictions": [{**box, "confidence": .99} for box in gt]})
            self.assertEqual([box["class_id"] for box in rows[0]["ground_truths"]], [0, 3])
            return rows, names

        with patch.dict("sys.modules", {"wandb": wandb}), \
             patch("src.inference.load_model") as load, \
             patch("src.evaluation.collect_predictions", side_effect=perfect_predictions):
            output = run_evaluation(cfg)
        load.assert_called_once_with(source / "best.pt", "fasterrcnn")
        metrics = read_json(output / "metrics.json")
        self.assertEqual(metrics["ground_truth_source"], "clean")
        self.assertEqual(metrics["operating"]["tp"], 2)
        self.assertAlmostEqual(metrics["ap"]["map50_95"], 1.)
        self.assertNotIn("annotation_corrections_sha256", metrics["training_annotation_preparation"])
        self.assertIn("annotation_corrections_sha256", metrics["evaluation_annotation_preparation"])
        self.assertTrue(metrics["train_membership_verified"])
        manifest = read_json(Path(cfg.analysis.run_dir) / "evaluate_run_manifest.json")
        self.assertEqual(manifest["ground_truth_source"], "clean")
        self.assertEqual(read_json(Path(cfg.analysis.run_dir) / "split/split.json"), self.prepared_manifest(raw))
        self.assertEqual((raw / "split.json").read_bytes(), raw_bytes)
        self.assertEqual((source / "best.pt").read_bytes(), b"raw-trained weights")

        cfg.evaluation.ground_truth = "artifact"
        cfg.analysis.run_dir = str(self.folder / "artifact_policy")
        with patch.dict("sys.modules", {"wandb": wandb}):
            restored, _, _, _ = resolve_analysis(cfg)
        self.assertIsNone(restored.data.annotation_corrections)
        self.assertIsNone(restored.data.same_class_merge_iou)

    def test_clean_gt_with_weights_only_retains_unknown_training_membership(self):
        from test_analysis import config
        from src.analysis import analysis_manifest_path, read_json, write_json
        from src.small_evaluation import _clean_config
        self.fill()
        source = self.folder / "weights_only"
        source.mkdir()
        (source / "best.pt").write_bytes(b"weights")
        split = self.folder / "fixed.json"
        write_json(split, self.review["split_manifest"])
        cfg = config()
        cfg.small_evaluation.ground_truth = "clean"
        cfg.data.root = str(self.root)
        cfg.data.prepared_dir = str(self.folder / "cache")
        cfg.data.split_manifest = str(split)
        cfg.data.same_class_merge_iou = .5
        cfg.data.annotation_corrections = str(self.decisions)
        cfg.analysis.run_dir = str(self.folder / "analysis")
        cfg.analysis.checkpoint = "wandb://e/p/run_old_model:v0"
        wandb = MagicMock()
        wandb.Api.return_value.artifact.return_value = SimpleNamespace(
            entity="e", project="p", name="run_old_model:v0", download=lambda **_: str(source))
        with patch.dict("sys.modules", {"wandb": wandb}), self.assertWarnsRegex(RuntimeWarning, "cannot be verified"):
            resolved, output, _, expected = resolve_analysis(cfg, "small_evaluation")
        self.assertIsNone(expected)
        clean = _clean_config(resolved, "weights")
        prepare_analysis(clean, expected, ground_truth="clean")
        manifest = read_json(analysis_manifest_path(output, clean))
        self.assertIsNone(manifest["training_annotation_preparation"])
        self.assertFalse(manifest["train_membership_verified"])
        self.assertIn("annotation_corrections_sha256", manifest["evaluation_annotation_preparation"])

    def test_exact_only_policy_and_empty_review_are_supported(self):
        baseline = self.folder / "exact"
        prepare(self.root, baseline)
        patch_dir, review_dir = self.folder / "exact_patch", self.folder / "exact_review"
        export_review(self.root, baseline, patch_dir, review_dir)
        decisions = patch_dir / "decisions.csv"
        with decisions.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row["action"] = "keep"
        decisions.write_bytes(csv_text(DECISION_FIELDS, rows).encode("utf-8-sig"))
        prepare(self.root, self.folder / "exact_corrected", annotation_corrections=decisions)
        # A threshold with no candidates still produces a valid header-only package.
        # Remove the cross-class rows from an independent source fixture.
        other_root = self.folder / "without_conflicts"
        shutil.copytree(self.root, other_root)
        source = other_root / "traffic_train" / "annotation.csv"
        with source.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        source.write_bytes(csv_text(fields, [row for row in rows if int(row["box_id"]) not in {110, 120}]).encode("utf-8"))
        prepare(other_root, self.folder / "no_conflicts", same_class_merge_iou=0.5)
        export_review(other_root, self.folder / "no_conflicts", self.folder / "empty_patch", self.folder / "empty_review")
        prepare(other_root, self.folder / "empty_corrected", same_class_merge_iou=0.5,
                annotation_corrections=self.folder / "empty_patch" / "decisions.csv")


if __name__ == "__main__":
    unittest.main()
