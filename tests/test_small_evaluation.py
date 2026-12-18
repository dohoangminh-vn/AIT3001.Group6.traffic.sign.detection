import ast
import copy
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.parse import unquote

# Load compiled plotting/COCO dependencies before mocking sys.modules in stage tests.
import matplotlib.pyplot
from pycocotools.cocoeval import COCOeval
from PIL import Image, ImageDraw

from src.analysis import read_json, write_json
from src.reporting import export_reports
from src.small_evaluation import (
    ERROR_TYPES, _validate, run_small_evaluation, sample_manifest,
    select_error_examples, small_error_events,
)
from src.small_object_metrics import _run_coco_area_eval, log_small_object_metrics
from test_analysis import config, source_fixture


def detections():
    gt = [{"class_id": 0, "box": [x, 30, x+10, 40]} for x in (20, 60, 100, 140, 180)]
    gt.append({"class_id": 1, "box": [240, 100, 280, 140]})
    pred = [{"class_id": cls, "box": [x, 30, x+10, 40], "confidence": conf}
            for cls, x, conf in ((0, 20, .9), (1, 60, .8), (0, 104, .8), (1, 144, .8),
                                 (0, 20, .7), (0, 210, .8), (0, 180, .1))]
    pred += [{"class_id": 1, "box": [240, 100, 280, 140], "confidence": .9},
             {"class_id": 1, "box": [240, 100, 280, 140], "confidence": .8}]
    return {"image": "1.png", "ground_truths": gt, "predictions": pred}


class SmallErrorTests(unittest.TestCase):
    def test_six_groups_exclude_large_duplicates_and_do_not_reuse_predictions(self):
        record = detections()
        events, contexts = small_error_events([record], {0: "Cấm rẽ", 1: "Nguy hiểm"}, .25, .5, .1, 1024)
        self.assertCountEqual([e["error_type"] for e in events], ERROR_TYPES)
        predictions = [e["prediction_index"] for e in events if e["prediction_index"] is not None]
        self.assertEqual(len(predictions), len(set(predictions)))
        missed = next(e for e in events if e["error_type"] == "false_negative")
        self.assertEqual(missed["gt_index"], 4)
        self.assertEqual(missed["iou"], "")
        duplicate = next(e for e in events if e["error_type"] == "duplicate")
        self.assertEqual(duplicate["matched_prediction_index"], 0)
        matching = contexts["1.png"][1]
        self.assertEqual(matching["true_positives"], 2)  # small + large; low-IoU links add no TP

    def test_confidence_iou_boundaries_and_empty_predictions(self):
        gt = [{"class_id": 0, "box": [0, 0, 10, 10]}]
        record = {"image": "1.png", "ground_truths": gt, "predictions": []}
        events, _ = small_error_events([record], {0: "sign"}, .25, .5, .1, 1024)
        self.assertEqual(events[0]["error_type"], "false_negative")
        for width, expected in ((5, None), (1, "localization"), (.99, "false_negative")):
            record["predictions"] = [{"class_id": 0, "box": [0, 0, width, 10], "confidence": .25}]
            events, _ = small_error_events([record], {0: "sign"}, .25, .5, .1, 1024)
            kinds = [e["error_type"] for e in events]
            self.assertEqual(expected in kinds if expected else not kinds, True)
        record["predictions"][0]["confidence"] = .249
        self.assertEqual(small_error_events([record], {0: "sign"}, .25, .5, .1, 1024)[0][0]["error_type"], "false_negative")

    def test_example_limit_is_per_error_with_distinct_images_and_seed(self):
        events = [{"image": f"{i}.png", "error_type": kind} for kind in ERROR_TYPES for i in range(8) for _ in range(2)]
        selected = select_error_examples(events, 3, 42)
        self.assertEqual(selected, select_error_examples(events, 3, 42))
        for kind in ERROR_TYPES:
            self.assertEqual(len({e["image"] for e in selected if e["error_type"] == kind}), 3)
        self.assertEqual(select_error_examples(events, 0, 42), [])


class SmallEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.expected = source_fixture(self.root)
        self.expected["splits"]["val"] = list(range(1, 7))
        write_json(self.root / "split.json", self.expected)
        self.cfg = config()
        self.cfg.analysis.run_dir = str(self.root)
        self.cfg.data.prepared_dir = str(self.root)
        self.cfg.evaluation.device = "cpu"
        self.cfg.tracking.mode = "disabled"
        self.names = {0: "Cấm rẽ", 1: "Nguy hiểm"}
        self.records = [detections()]
        for i, (w, h) in enumerate(((8, 8), (8, 16), (16, 16), (16, 32), (8, 8)), 2):
            self.records.append({"image": f"{i}.png", "ground_truths": [{"class_id": i % 2, "box": [30, 30, 30+w, 30+h]}],
                                 "predictions": [{"class_id": i % 2, "box": [30, 30, 30+w, 30+h], "confidence": .9}]})
        self.dataset = {"info": {}, "images": [], "annotations": [], "categories": [{"id": i, "name": name} for i, name in self.names.items()]}
        for i, record in enumerate(self.records, 1):
            path = self.root / record["image"]
            im = Image.new("RGB", (320, 240), "#e8edf4")
            draw = ImageDraw.Draw(im)
            for gt in record["ground_truths"]:
                draw.rectangle(gt["box"], fill="white", outline="red", width=2)
            im.save(path)
            record["image_path"] = str(path)
            self.dataset["images"].append({"id": i, "file_name": record["image"], "width": 320, "height": 240})
            for gt in record["ground_truths"]:
                x1, y1, x2, y2 = gt["box"]
                self.dataset["annotations"].append({"id": len(self.dataset["annotations"])+1, "image_id": i,
                    "category_id": gt["class_id"], "bbox": [x1, y1, x2-x1, y2-y1], "area": (x2-x1)*(y2-y1), "iscrowd": 0})

    def run_stage(self, cfg=None, records=None):
        cfg = cfg or self.cfg
        wandb, model = MagicMock(), MagicMock()
        with patch("src.small_evaluation.resolve_analysis", return_value=(cfg, self.root, self.root / "best.pt", self.expected)), \
             patch("src.small_evaluation.prepare_analysis", return_value=self.root / "data.yaml"), \
             patch("src.small_evaluation._load_validation_ground_truth", return_value=(self.dataset, {})), \
             patch("src.small_evaluation.collect_predictions", return_value=(copy.deepcopy(records or self.records), self.names)) as collect, \
             patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=MagicMock(return_value=model), settings=MagicMock()),
                                       "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)), "wandb": wandb}):
            output = run_small_evaluation(cfg)
        return output, collect, wandb

    def test_real_coco_metrics_area_boundaries_empty_support_and_zero_predictions(self):
        rows = log_small_object_metrics(self.dataset, [], self.root / "empty.csv", None, [64, 128, 256, 512, 1024])
        self.assertEqual([r["gt_bbox_count"] for r in rows], [0, 7, 8, 9, 10])
        self.assertIsNone(rows[0]["ap50"])
        self.assertTrue(all(r["ap50"] == 0 for r in rows[1:]))
        perfect = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": .99} for a in self.dataset["annotations"]]
        ap50, ap95 = _run_coco_area_eval(self.dataset, perfect, 1024)
        self.assertAlmostEqual(ap50, 1)
        self.assertAlmostEqual(ap95, 1)

    def test_fixed_selection_is_gt_only_reusable_and_rejects_changed_context_or_image(self):
        identity = {"split": "val", "gt": "hash"}
        manifest = sample_manifest(self.records, self.names, [128, 256, 512, 1024], 6, 42, identity)
        changed = copy.deepcopy(self.records)
        for record in changed:
            record["predictions"] = []
        self.assertEqual(manifest, sample_manifest(changed, self.names, [128, 256, 512, 1024], 6, 42, identity))
        self.assertEqual(manifest, sample_manifest(changed, self.names, [128, 256, 512, 1024], 2, 17, identity, manifest))
        with self.assertRaisesRegex(ValueError, "different split"):
            sample_manifest(changed, self.names, [128, 256, 512, 1024], 6, 42, {"split": "test"}, manifest)
        image = self.root / manifest["samples"][0]["image"]
        Image.new("RGB", (320, 240), "black").save(image)
        with self.assertRaisesRegex(ValueError, "image changed"):
            sample_manifest(changed, self.names, [128, 256, 512, 1024], 6, 42, identity, manifest)

    def test_stage_uses_shared_settings_writes_galleries_and_export_has_offline_links(self):
        self.cfg.evaluation.conf = .85
        self.cfg.evaluation.imgsz = 960
        output, collect, wandb = self.run_stage()
        self.assertEqual(collect.call_args.args[3], .001)
        self.assertEqual(collect.call_args.args[5], self.cfg.evaluation)
        summary = read_json(output / "metrics.json")
        self.assertEqual(summary["imgsz"], 960)
        self.assertEqual(summary["confidence"], .85)
        self.assertEqual(summary["ground_truth_source"], "artifact")
        self.assertEqual(summary["evaluation_annotation_preparation"], self.expected["preparation"])
        self.assertEqual(summary["annotation_preparation"], summary["evaluation_annotation_preparation"])
        self.assertEqual(summary["sample_count"], 6)
        self.assertEqual(summary["coco_max_detections"], 100)
        self.assertAlmostEqual(summary["recall_small"], .6)
        self.assertEqual(len(list((output / "samples").glob("*.png"))), 6)
        self.assertTrue((output / "errors.csv").is_file())
        logged = wandb.init.return_value.__enter__.return_value.log.call_args.args[0]
        self.assertIn("small_evaluation/val/baseline/area_lt_1024/mAP50", logged)
        for target in re.findall(r'(?:src|href)="([^"]+)"', (output / "index.html").read_text(encoding="utf-8")):
            self.assertTrue((output / unquote(target)).is_file(), target)
        archive = export_reports(self.root, self.root / "exports")
        with zipfile.ZipFile(archive) as bundle:
            self.assertTrue(any(name.endswith("sample_manifest.json") for name in bundle.namelist()))
            self.assertTrue(any("/samples/" in name for name in bundle.namelist()))
            self.assertIn("Small traffic signs", bundle.read("source-run/index.html").decode())

    def test_compare_to_reuses_samples_and_annotates_different_inference_geometry(self):
        baseline, _, _ = self.run_stage()
        self.cfg.small_evaluation.compare_to = str(baseline)
        self.cfg.evaluation.imgsz = 960
        improved, _, _ = self.run_stage()
        self.assertEqual(read_json(baseline / "sample_manifest.json"), read_json(improved / "sample_manifest.json"))
        self.assertEqual(len(list((improved / "comparisons").glob("*.png"))), 6)
        with Image.open(baseline / "samples/01.png") as first, Image.open(improved / "comparisons/01.png") as pair:
            self.assertGreaterEqual(pair.width, first.width*2)
        self.cfg.small_evaluation.sample_manifest = str(baseline / "sample_manifest.json")
        manifest = read_json(baseline / "sample_manifest.json")
        manifest["samples"].reverse()
        write_json(self.root / "other_samples.json", manifest)
        self.cfg.small_evaluation.sample_manifest = str(self.root / "other_samples.json")
        with self.assertRaisesRegex(ValueError, "same samples"):
            self.run_stage()

    def test_no_small_gt_still_writes_na_report_and_empty_galleries(self):
        for record in self.records:
            for gt in record["ground_truths"]:
                gt["box"] = [0, 0, 32, 32]  # exactly cutoff: excluded
            record["predictions"] = []
        for a in self.dataset["annotations"]:
            a.update(bbox=[0, 0, 32, 32], area=1024)
        output, _, _ = self.run_stage()
        summary = read_json(output / "metrics.json")
        for field in ("map50_small", "map50_95_small", "recall_small"):
            self.assertIsNone(summary[field])
        self.assertEqual(summary["sample_count"], 0)
        self.assertIn("N/A", (output / "index.html").read_text(encoding="utf-8"))

    def test_validation_and_new_session_notebook_cell(self):
        self.assertNotIn("split", self.cfg.small_evaluation)
        self.assertEqual(_validate(self.cfg), [128, 256, 512, 1024])
        self.cfg.small_evaluation.area_cutoffs_px2 = [128, 128, 1024]
        with self.assertRaises(ValueError):
            _validate(self.cfg)
        notebook = json.loads(Path("notebooks/kaggle_pipeline.ipynb").read_text(encoding="utf-8"))
        cells = [''.join(c.get("source", [])) for c in notebook["cells"]]
        heading = next(i for i, s in enumerate(cells) if "Optional: evaluate a W&B artifact in a new Kaggle session" in s)
        self.assertIn("evaluate.py", cells[heading+1])
        cell = cells[heading+2]
        self.assertIn("small_evaluate.py", cell)
        self.assertIn("*EVALUATION_ARGS", cells[heading+1])
        self.assertNotIn("EVALUATION_ARGS", cell)
        ast.parse(cell)
        calls = []
        namespace = {"OUTPUT_ROOT": self.root, "REPO_DIR": Path.cwd(), "EVAL_SPLIT": "val", "DATA_ROOT": self.root,
                     "DATA_SPLIT_ARGS": [], "TRACKING_MODE": "disabled",
                     "sys": SimpleNamespace(executable="python"), "json": json}

        def fake_command(arguments, stage):
            calls.append((arguments, stage))
            write_json(namespace["RUN_DIR"] / "small_evaluate_run_manifest.json",
                       {"stages": {"small_evaluation/val/baseline": {"path": "attempt"}}})

        namespace["run_command"] = fake_command
        exec(compile(cell, "<small-evaluate-cell>", "exec"), namespace)
        self.assertEqual(calls[0][1], "small-evaluate-existing")
        self.assertIn("evaluation.device=[0,1]", calls[0][0])
        self.assertIn("evaluation.split=val", calls[0][0])
        self.assertIn("evaluation.inference.score_threshold=0.001", calls[0][0])
        self.assertIn("small_evaluation.ground_truth=clean", calls[0][0])
        self.assertIn("data.same_class_merge_iou=0.5", calls[0][0])
        self.assertIn(f"data.annotation_corrections={Path.cwd() / 'annotation_patches/cross_class_v1/decisions.csv'}", calls[0][0])
        self.assertIn(f"data.split_manifest={Path.cwd() / 'splits/train_val_test_v1.json'}", calls[0][0])
        self.assertEqual(sum(arg.startswith("data.split_manifest=") for arg in calls[0][0]), 1)
        self.assertIn(f"data.prepared_dir={self.root.parent / 'prepared_small_evaluation'}", calls[0][0])
        self.assertIn(f"analysis.checkpoint={namespace['ARTIFACT_URI']}", calls[0][0])
        self.assertEqual(namespace["RUN_DIR"], self.root / namespace["RUN_NAME"])


if __name__ == "__main__":
    unittest.main()
