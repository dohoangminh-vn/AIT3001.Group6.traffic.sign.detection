import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

from src.diagnostics import (
    diagnose_detections,
    _error_records,
    _write_diagnostic_tables,
    match_detections,
    resolve_diagnostic_checkpoint,
    run_diagnostics,
)
from collections import Counter, defaultdict


class DiagnosticCauseTests(unittest.TestCase):
    def test_all_outcomes_and_no_double_assignment(self):
        gt = [{"class_id": 0, "box": (x, 0, x + 10, 10)} for x in range(0, 100, 20)]
        pred = [{"class_id": cls, "box": (x, 0, x + 10, 10), "confidence": 0.8}
                for cls, x in ((0, 0), (1, 20), (0, 44), (1, 64), (0, 0), (1, 150))]
        result = diagnose_detections(gt, pred)
        self.assertEqual([row["error_type"] for row in result["matches"]],
                         ["true_positive", "misclassification", "localization", "localization_and_classification"])
        self.assertEqual(result["unmatched_ground_truths"], [4])
        self.assertEqual(result["unmatched_predictions"], [4, 5])
        self.assertEqual(result["duplicate_predictions"], [4])
        self.assertEqual(len({row["prediction_index"] for row in result["matches"]}), 4)
        standard = match_detections(gt, pred)
        self.assertEqual(standard["unmatched_ground_truths"], [2, 3, 4])
        records = _error_records("image.png", gt, pred, result, {0: "sign", 1: "other"})
        combined = next(row for row in records if row["error_type"] == "localization_and_classification")
        self.assertTrue(combined["classification_error"])
        self.assertTrue(combined["localization_error"])
        self.assertEqual(combined["gt_area_px2"], 100)
        self.assertEqual([row["prediction_subtype"] for row in records if row["error_type"] == "false_positive"], ["duplicate", "other"])

    def test_threshold_boundaries_empty_inputs_and_competing_boxes(self):
        gt = [{"class_id": 0, "box": (0, 0, 10, 10)}]
        pred = [{"class_id": 0, "box": (0, 0, 5, 10)}]
        self.assertEqual(diagnose_detections(gt, pred)["matches"][0]["error_type"], "true_positive")
        pred[0]["box"] = (0, 0, 1, 10)
        result = diagnose_detections(gt * 2, pred)
        self.assertEqual(len(result["matches"]), 1)
        self.assertEqual(result["unmatched_ground_truths"], [1])
        pred[0]["box"] = (0, 0, 0.99, 10)
        self.assertEqual(diagnose_detections(gt, pred)["matches"], [])
        self.assertEqual(diagnose_detections(gt, [])["unmatched_ground_truths"], [0])
        self.assertEqual(diagnose_detections([], pred)["unmatched_predictions"], [0])
        self.assertEqual(diagnose_detections([], [])["matches"], [])
        for minimum in (0, 0.5, float("nan")):
            with self.assertRaises(ValueError):
                diagnose_detections([], [], localization_min_iou=minimum)

    def test_csv_rates_examples_and_empty_support(self):
        counts = defaultdict(Counter, {
            0: Counter(gt_count=4, tp=1, fp=2, tp_50=1, tp_75=1, false_negative=1,
                       localization=1, misclassification=1),
            2: Counter(gt_count=3, tp=2, tp_50=2, tp_75=1, false_negative=1),
        })
        gt = {"class_id": 0, "box": (0, 0, 10, 10)}
        errors = [_error_records(name, [gt], [], diagnose_detections([gt], []), {0: "sign"})[0]
                  for name in ("z.png", "a.png", "b.png")]
        image_rows = [{"image": row["image"], "overlay": "images/" + row["image"]} for row in errors]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_diagnostic_tables(root, {0: "sign", 1: "absent", 2: "better"}, counts, errors, image_rows, 2)
            def read(name):
                with (root / name).open(encoding="utf-8-sig", newline="") as stream:
                    return list(csv.DictReader(stream))
            summary = read("class_error_summary.csv")
            self.assertEqual(list(summary[0]), ["class_id", "class_name", "gt_count", "precision",
                                              "recall_50", "recall_75", "miss_rate",
                                              "wrong_class_rate", "localization_error_rate"])
            self.assertEqual([row["class_id"] for row in summary], ["0", "2", "1"])
            self.assertEqual(summary[0]["precision"], "0.3333")
            self.assertEqual(summary[0]["miss_rate"], "0.25")
            self.assertEqual(summary[1]["recall_50"], "0.6667")
            self.assertEqual(summary[1]["recall_75"], "0.3333")
            for key in ("precision", "recall_50", "recall_75", "miss_rate",
                        "wrong_class_rate", "localization_error_rate"):
                self.assertEqual(summary[2][key], "")
            self.assertEqual([row["image"] for row in read("error_examples.csv")], ["a.png", "b.png"])
            _write_diagnostic_tables(root, {0: "sign"}, counts, errors, image_rows, 0)
            self.assertEqual(read("error_examples.csv"), [])


class DetectionMatchingTests(unittest.TestCase):
    def test_same_class_overlap_is_true_positive(self):
        ground_truths = [{"class_id": 0, "box": (0, 0, 10, 10)}]
        predictions = [{"class_id": 0, "box": (0, 0, 10, 10), "confidence": 0.9}]

        result = match_detections(ground_truths, predictions)

        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["unmatched_ground_truths"], [])
        self.assertEqual(result["unmatched_predictions"], [])

    def test_wrong_class_overlap_is_one_misclassification(self):
        ground_truths = [{"class_id": 0, "box": (0, 0, 10, 10)}]
        predictions = [{"class_id": 1, "box": (0, 0, 10, 10), "confidence": 0.8}]

        result = match_detections(ground_truths, predictions)

        self.assertEqual(result["misclassifications"], 1)
        self.assertEqual(result["unmatched_ground_truths"], [])
        self.assertEqual(result["unmatched_predictions"], [])
        self.assertEqual(result["matches"][0]["error_type"], "misclassification")

    def test_duplicate_prediction_is_false_positive_and_missing_box_is_false_negative(self):
        ground_truths = [{"class_id": 0, "box": (0, 0, 10, 10)}]
        predictions = [
            {"class_id": 0, "box": (0, 0, 10, 10), "confidence": 0.9},
            {"class_id": 0, "box": (0, 0, 10, 10), "confidence": 0.7},
        ]

        duplicate = match_detections(ground_truths, predictions)
        missed = match_detections(ground_truths, [])

        self.assertEqual(duplicate["true_positives"], 1)
        self.assertEqual(duplicate["unmatched_predictions"], [1])
        self.assertEqual(missed["unmatched_ground_truths"], [0])

    def test_iou_threshold_is_validated(self):
        with self.assertRaisesRegex(ValueError, "greater than 0"):
            match_detections([], [], iou_threshold=1.1)


class CheckpointResolutionTests(unittest.TestCase):
    def test_local_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            checkpoint.write_bytes(b"weights")

            result = resolve_diagnostic_checkpoint(str(checkpoint), directory)

            self.assertEqual(result, checkpoint.resolve())

    def test_wandb_checkpoint_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact_dir = Path(directory) / "artifact"
            artifact_dir.mkdir()
            checkpoint = artifact_dir / "best.pt"
            checkpoint.write_bytes(b"weights")
            wandb = MagicMock()
            wandb.Api.return_value.artifact.return_value.download.return_value = str(artifact_dir)

            with patch.dict("sys.modules", {"wandb": wandb}):
                result = resolve_diagnostic_checkpoint(
                    "entity/project/run_abc_checkpoint:latest", directory
                )

            self.assertEqual(result, checkpoint.resolve())
            wandb.Api.return_value.artifact.assert_called_once_with(
                "entity/project/run_abc_checkpoint:latest", type="checkpoint"
            )


class DiagnosticReportTests(unittest.TestCase):
    def test_pipeline_exports_all_error_causes_and_standard_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "images" / "val").mkdir(parents=True)
            (root / "labels" / "val").mkdir(parents=True)
            Image.new("RGB", (100, 100), "white").save(root / "images" / "val" / "all.png")
            (root / "labels" / "val" / "all.txt").write_text("".join(
                f"0 {(x+5)/100} 0.05 0.1 0.1\n" for x in range(0, 100, 20)))
            (root / "data.yaml").write_text(f"path: {root.as_posix()}\nval: images/val\nnames: [sign, other, absent]\n")
            (root / "split.json").write_text('{"splits": {"val": [1]}}')
            (root / "best.pt").write_bytes(b"mock")
            predictions = [{"class_id": cls, "box": (x, 0, x+10, 10), "confidence": 0.8}
                           for cls, x in ((0, 0), (1, 20), (0, 44), (1, 64), (0, 0), (1, 150))]
            cfg = SimpleNamespace(
                diagnostic=SimpleNamespace(checkpoint=str(root / "best.pt"), conf=0.25, match_iou=0.5,
                                           batch_size=1, amp=False, tile=False, device="cpu"),
                data=SimpleNamespace(root="unused", prepared_dir=str(root), val_fraction=0.2),
                model=SimpleNamespace(imgsz=640), output_dir=str(root / "outputs"), seed=42)
            model = MagicMock()
            model.predict.return_value = iter([object()])
            module = ModuleType("ultralytics")
            module.YOLO = MagicMock(return_value=model)
            with patch("src.diagnostics.prepare", return_value=root / "data.yaml"), patch.dict("sys.modules", {"ultralytics": module}), patch("src.diagnostics._read_predictions", return_value=predictions):
                output = run_diagnostics(cfg)
            with (output / "class_error_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                summary = list(csv.DictReader(stream))
            self.assertEqual(summary[0]["precision"], "0.3333")
            self.assertEqual((summary[0]["recall_50"], summary[0]["recall_75"]), ("0.2", "0.2"))
            self.assertEqual((summary[0]["miss_rate"], summary[0]["wrong_class_rate"],
                              summary[0]["localization_error_rate"]), ("0.2", "0.2", "0.4"))
            self.assertEqual(sum(float(summary[0][key]) for key in (
                "recall_50", "miss_rate", "wrong_class_rate", "localization_error_rate")), 1)
            self.assertEqual(summary[1]["precision"], "0.0")
            self.assertEqual(summary[2]["recall_50"], "")
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["totals"]["false_positives"], 5)
            self.assertEqual(report["totals"]["false_negatives"], 4)
            self.assertEqual(report["totals"]["error_events"], 6)
            self.assertTrue((output / "images" / "all.jpg").is_file())
            with (output / "class_confusions.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(next(csv.DictReader(stream))["count"], "2")

            # Fixed recalls must remain independent of the configured diagnostic IoU.
            # Duplicate predictions cannot claim the same GT twice.
            cfg.diagnostic.match_iou = 0.9
            predictions[0]["box"] = predictions[4]["box"] = (0, 0, 5, 10)
            predictions[2]["box"] = (40, 0, 47.5, 10)
            model.predict.return_value = iter([object()])
            with patch("src.diagnostics.prepare", return_value=root / "data.yaml"), patch.dict(
                "sys.modules", {"ultralytics": module}
            ), patch("src.diagnostics._read_predictions", return_value=predictions):
                output = run_diagnostics(cfg)
            with (output / "class_error_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                sign = next(csv.DictReader(stream))
            self.assertEqual(sign["precision"], "0.0")
            self.assertEqual((sign["recall_50"], sign["recall_75"]), ("0.4", "0.2"))

    def test_mocked_prediction_writes_overlay_csv_and_report(self):
        class TensorLike:
            def __init__(self, value):
                self.value = value

            def cpu(self):
                return self

            def tolist(self):
                return self.value

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = root / "prepared"
            image_dir = prepared / "images" / "val"
            label_dir = prepared / "labels" / "val"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            Image.new("RGB", (100, 100), "white").save(image_dir / "sample.png")
            (label_dir / "sample.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            data_yaml = prepared / "data.yaml"
            data_yaml.write_text(
                f"path: {prepared.as_posix()}\nval: images/val\nnames: [sign]\n",
                encoding="utf-8",
            )
            (prepared / "split.json").write_text(json.dumps({
                "preparation": {"csv_sha256": "abc", "seed": 42},
                "splits": {"val": [1]},
            }), encoding="utf-8")
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(b"weights")

            boxes = SimpleNamespace(
                xyxy=TensorLike([[25, 25, 75, 75], [0, 0, 10, 10]]),
                cls=TensorLike([0, 1]),
                conf=TensorLike([0.9, 0.7]),
            )
            model = MagicMock()
            model.predict.return_value = iter([
                SimpleNamespace(boxes=boxes, orig_shape=(100, 100))
            ])
            ultralytics = ModuleType("ultralytics")
            ultralytics.YOLO = MagicMock(return_value=model)
            cfg = SimpleNamespace(
                diagnostic=SimpleNamespace(
                    checkpoint=str(checkpoint), conf=0.25, match_iou=0.5,
                    batch_size=4, amp=True, tile=640, device="0"
                ),
                data=SimpleNamespace(root="unused", prepared_dir=str(prepared), val_fraction=0.2),
                model=SimpleNamespace(imgsz=640),
                output_dir=str(root / "outputs"),
                seed=42,
            )

            with patch("src.diagnostics.prepare", return_value=data_yaml), patch.dict(
                "sys.modules", {"ultralytics": ultralytics}
            ):
                output = run_diagnostics(cfg)

            self.assertTrue((output / "images" / "sample.jpg").is_file())
            with (output / "image_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                summary = next(csv.DictReader(stream))
            self.assertEqual(summary["true_positives"], "1")
            self.assertEqual(summary["false_positives"], "1")
            with (output / "errors.csv").open(encoding="utf-8-sig", newline="") as stream:
                errors = list(csv.DictReader(stream))
            self.assertEqual([row["error_type"] for row in errors], ["false_positive"])
            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["totals"]["images"], 1)
            self.assertEqual(report["totals"]["false_positives"], 1)
            self.assertTrue(report["half_precision"])
            self.assertEqual(report["tile"], 640)
            model.predict.assert_called_once()
            self.assertEqual(model.predict.call_args.kwargs["batch"], 4)
            self.assertTrue(model.predict.call_args.kwargs["half"])
            self.assertEqual(model.predict.call_args.kwargs["tile"], 640)


if __name__ == "__main__":
    unittest.main()
