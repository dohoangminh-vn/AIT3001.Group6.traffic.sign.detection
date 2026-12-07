import copy
import csv
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import yaml
from omegaconf import OmegaConf
from PIL import Image

from split_validation import create_split, main
from review_annotations import export_review
from src.analysis import (analysis_stage, prepare_analysis, read_json, write_json,
                          _copy_split_context, _merge_source_config, resolve_analysis)
from src.data import prepare, read_annotations, _reuse_split
from src.diagnostics import _load_dataset
from src.evaluation import collect_predictions, collect_predictions_multi_gpu, run_evaluation
from src.reporting import _evaluation_pairs, export_reports
from src.small_object_metrics import _load_validation_ground_truth
from test_analysis import config


class ThreeWaySplitTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.root = self.folder / "raw"
        images = self.root / "traffic_train" / "images"
        images.mkdir(parents=True)
        source = images.parent / "annotation.csv"
        fields = ["image_id", "street_id", "category_id", "box_id", "file_name",
                  "width", "height", "bbox", "supercategory"]
        rows = []
        for i in range(1, 29):
            Image.new("RGB", (16, 16)).save(images / f"{i}.png")
            category = (i - 1) % 7 + 1
            rows.append(dict(image_id=i, street_id=(i - 1) // 2, category_id=category,
                             box_id=i, file_name=f"{i}.png", width=16, height=16,
                             bbox="[1, 1, 4, 4]", supercategory=f"class{category}"))
        rows.append({**rows[14], "box_id": 100, "category_id": 2, "supercategory": "class2"})
        with source.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)
        self.parent = {"preparation": {"csv_sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
                       "splits": {"train": list(range(1, 15)), "val": list(range(15, 29))}}
        self.parent_path = self.folder / "parent.json"
        write_json(self.parent_path, self.parent)
        self.split = create_split(self.root, self.parent_path)
        self.split_path = self.folder / "three_way.json"
        write_json(self.split_path, self.split)

    def cfg(self):
        cfg = config()
        cfg.data.root = str(self.root)
        cfg.data.prepared_dir = str(self.folder / "prepared")
        cfg.data.split_manifest = str(self.split_path)
        cfg.analysis.run_dir = str(self.folder / "run")
        Path(cfg.analysis.run_dir).mkdir(exist_ok=True)
        write_json(Path(cfg.analysis.run_dir) / "run_manifest.json", {
            "run_name": "model", "run_id": "abc", "project": "p", "entity": "e",
            "checkpoint_sha256": "weights", "artifact_uri": None, "stages": {},
        })
        cfg.evaluation.device = "cpu"
        cfg.tracking.mode = "offline"
        return cfg

    def test_reproducible_preserved_train_and_no_street_leakage(self):
        self.assertEqual(create_split(self.root, self.parent_path), self.split)
        splits = self.split["splits"]
        self.assertEqual(splits["train"], self.parent["splits"]["train"])
        self.assertEqual(set(splits["val"]) | set(splits["test"]), set(self.parent["splits"]["val"]))
        self.assertFalse(set(splits["val"]) & set(splits["test"]))
        streets = self.split["street_ids"]
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertFalse(set(streets[a]) & set(streets[b]))
        self.assertNotIn(str(self.root), json.dumps(self.split))

    def test_invalid_partitions_and_insufficient_streets_are_rejected(self):
        images, _ = read_annotations(self.root)
        for kind in ("duplicate", "missing", "overlap", "empty", "street"):
            broken = copy.deepcopy(self.split)
            if kind == "duplicate":
                broken["splits"]["test"].append(broken["splits"]["test"][0])
            elif kind == "missing":
                broken["splits"]["test"].pop()
            elif kind == "overlap":
                broken["splits"]["test"].append(broken["splits"]["val"][0])
            elif kind == "empty":
                broken["splits"]["test"] = []
            else:
                broken["splits"]["test"].append(broken["splits"]["val"].pop())
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                _reuse_split(images, broken, self.parent["preparation"]["csv_sha256"])
        parent = copy.deepcopy(self.parent)
        parent["splits"] = {"train": list(range(1, 27)), "val": [27, 28]}
        write_json(self.parent_path, parent)
        with self.assertRaisesRegex(ValueError, "two streets"):
            create_split(self.root, self.parent_path)
        with patch("sys.argv", ["split_validation.py", "--data-root", str(self.root),
                                "--source-split", str(self.parent_path), "--output", str(self.split_path)]):
            with self.assertRaises(FileExistsError):
                main()

    def test_preparation_and_ground_truth_use_selected_split(self):
        output = self.folder / "prepared"
        data_yaml = prepare(self.root, output, split_manifest=self.split_path)
        self.assertIn("test", yaml.safe_load(data_yaml.read_text()))
        for subset in ("val", "test"):
            paths, labels, _ = _load_dataset(data_yaml, split=subset)
            dataset, _ = _load_validation_ground_truth(self.root, output, subset=subset)
            expected = set(self.split["splits"][subset])
            self.assertEqual({int(p.stem) for p in paths}, expected)
            self.assertEqual({r["id"] for r in dataset["images"]}, expected)
            self.assertEqual(labels, (output / "labels" / subset).resolve())
            self.assertTrue((output / f"{subset}.txt").is_file())
        self.assertEqual(prepare(self.root, output, split_manifest=self.split_path), data_yaml)

    def test_corrections_survive_subdivision_and_remain_immutable(self):
        base = self.folder / "base"
        prepare(self.root, base, split_manifest=self.parent_path, same_class_merge_iou=0.5)
        patch_dir = self.folder / "patch"
        export_review(self.root, base, patch_dir, self.folder / "review")
        decisions = patch_dir / "decisions.csv"
        with decisions.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        for row in rows:
            row["action"] = "keep"
        with decisions.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)
        before = {p.name: p.read_bytes() for p in patch_dir.iterdir()}
        old, new = self.folder / "old", self.folder / "new"
        prepare(self.root, old, annotation_corrections=decisions, same_class_merge_iou=0.5)
        prepare(self.root, new, annotation_corrections=decisions, same_class_merge_iou=0.5,
                split_manifest=self.split_path)
        self.assertEqual((old / "effective_annotations.csv").read_bytes(),
                         (new / "effective_annotations.csv").read_bytes())
        self.assertEqual(before, {p.name: p.read_bytes() for p in patch_dir.iterdir()})
        wrong = copy.deepcopy(self.split)
        wrong["splits"]["train"], wrong["splits"]["val"] = wrong["splits"]["val"], wrong["splits"]["train"]
        with self.assertRaisesRegex(ValueError, "split differs"):
            prepare(self.root, self.folder / "wrong", split_manifest=wrong,
                    annotation_corrections=decisions, same_class_merge_iou=0.5)

    def test_analysis_allows_new_holdout_but_rejects_train_or_annotation_changes(self):
        cfg = self.cfg()
        source = Path(cfg.analysis.run_dir) / "split"
        source.mkdir()
        write_json(source / "split.json", self.parent)
        with analysis_stage(Path(cfg.analysis.run_dir), "evaluation", cfg) as attempt:
            prepare_analysis(cfg, self.parent)
        self.assertEqual(read_json(source / "split.json"), self.parent)
        self.assertEqual(read_json(attempt / "split" / "split.json")["splits"], self.split["splits"])
        wrong = copy.deepcopy(self.parent)
        wrong["splits"]["train"], wrong["splits"]["val"] = wrong["splits"]["val"], wrong["splits"]["train"]
        with self.assertRaisesRegex(ValueError, "training split differs"):
            prepare_analysis(cfg, wrong)
        wrong = copy.deepcopy(self.parent)
        wrong["preparation"]["effective_csv_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "cleaning policy"):
            prepare_analysis(cfg, wrong)
        merged = _merge_source_config(cfg, config())
        self.assertEqual(merged.data.split_manifest, str(self.split_path))

    def test_end_to_end_eval_selects_subset_and_keeps_distinct_results(self):
        cfg = self.cfg()
        root = Path(cfg.analysis.run_dir)
        native = SimpleNamespace(box=SimpleNamespace(ap_class_index=[], ap50=[], ap=[], map50=0.8, map=0.5),
                                 curves=[], curves_results=[])
        model = MagicMock()
        model.val.return_value = native
        model.predict.side_effect = lambda **kw: iter(SimpleNamespace(orig_shape=(16, 16)) for _ in kw["source"])
        ultralytics = SimpleNamespace(YOLO=MagicMock(return_value=model), settings=MagicMock())
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with patch("src.evaluation.resolve_analysis", return_value=(cfg, root, root / "best.pt", self.parent)), \
             patch.dict("sys.modules", {"ultralytics": ultralytics, "torch": torch, "wandb": MagicMock()}), \
             patch("src.evaluation_common._read_predictions", return_value=[]), \
             patch("src.evaluation.evaluate_coco_predictions", return_value=(0.8, 0.5)), \
             patch("src.small_object_metrics._run_coco_area_eval", return_value=(0.8, 0.5)):
            outputs = []
            for subset in ("val", "test"):
                cfg.evaluation.split = subset
                outputs.append(run_evaluation(cfg))
                summary = read_json(outputs[-1] / "metrics.json")
                self.assertEqual(model.val.call_args.kwargs["split"], subset)
                self.assertEqual({int(Path(p).stem) for p in model.predict.call_args.kwargs["source"]},
                                 set(self.split["splits"][subset]))
                self.assertEqual(summary["evaluation_images"], len(self.split["splits"][subset]))
                self.assertEqual(summary["evaluation_split"], subset)
                self.assertTrue(summary["previously_used_for_model_selection"])
                self.assertTrue(summary["train_membership_verified"])
        self.assertNotEqual(outputs[0], outputs[1])
        stages = read_json(root / "run_manifest.json")["stages"]
        self.assertEqual(stages["evaluation/val/baseline"]["status"], "complete")
        self.assertEqual(stages["evaluation/test/baseline"]["status"], "complete")
        archive = export_reports(root, self.folder / "exports")
        with zipfile.ZipFile(archive) as bundle:
            html = bundle.read("model/index.html").decode()
            self.assertIn("Evaluation split: test", html)
            self.assertIn("not an independent test", html)
            self.assertTrue(any("/test/baseline/" in name and name.endswith("test.txt") for name in bundle.namelist()))

    def test_wandb_context_restores_source_split_or_accepts_explicit_partition(self):
        cfg = self.cfg()
        artifact_root = self.folder / "artifact"
        original = self.folder / "original_prepared"
        prepare(self.root, original, split_manifest=self.parent_path)
        _copy_split_context(original, artifact_root / "split")
        (artifact_root / "best.pt").write_bytes(b"weights")
        write_json(artifact_root / "run_manifest.json", {"run_name": "model", "run_id": "abc"})
        saved = config()
        saved.data.split_manifest = "/gone/training-machine/split.json"
        OmegaConf.save(saved, artifact_root / "resolved_config.yaml", resolve=True)
        cfg.analysis.checkpoint = "wandb://e/p/run_abc_model:v1"
        artifact = SimpleNamespace(entity="e", project="p", name="run_abc_model:v1",
                                   download=MagicMock(return_value=str(artifact_root)))
        wandb = MagicMock()
        wandb.Api.return_value.artifact.return_value = artifact
        for use_override in (True, False):
            cfg.data.split_manifest = str(self.split_path) if use_override else None
            cfg.data.prepared_dir = str(self.folder / f"resolved_{use_override}")
            with patch.dict("sys.modules", {"wandb": wandb}):
                resolved, _, _, expected = resolve_analysis(cfg)
            data_yaml = prepare_analysis(resolved, expected)
            actual = read_json(data_yaml.parent / "split.json")["splits"]
            self.assertEqual(actual, self.split["splits"] if use_override else self.parent["splits"])
            self.assertEqual(read_json(Path(cfg.analysis.run_dir) / "split" / "split.json")["splits"],
                             self.parent["splits"])

    def test_missing_artifact_context_is_explicitly_unverified(self):
        cfg = self.cfg()
        artifact_root = self.folder / "weights_only"
        artifact_root.mkdir()
        (artifact_root / "best.pt").write_bytes(b"weights")
        cfg.analysis.checkpoint = "wandb://e/p/run_abc_model:v1"
        artifact = SimpleNamespace(entity="e", project="p", name="run_abc_model:v1",
                                   download=MagicMock(return_value=str(artifact_root)))
        wandb = MagicMock()
        wandb.Api.return_value.artifact.return_value = artifact
        with patch.dict("sys.modules", {"wandb": wandb}), self.assertWarnsRegex(RuntimeWarning, "cannot be verified"):
            resolved, root, _, expected = resolve_analysis(cfg)
        self.assertIsNone(expected)
        prepare_analysis(resolved, expected)
        self.assertFalse(read_json(root / "evaluate_run_manifest.json")["train_membership_verified"])

    def test_tuning_predictions_still_use_val_when_eval_selects_test(self):
        cfg = self.cfg()
        cfg.evaluation.split = "test"
        cfg.tuning.device = "cpu"
        data_yaml = prepare(self.root, cfg.data.prepared_dir, split_manifest=self.split_path)
        model = MagicMock()
        model.predict.side_effect = lambda **kw: iter(SimpleNamespace(orig_shape=(16, 16)) for _ in kw["source"])
        with patch("src.evaluation_common._read_predictions", return_value=[]):
            records, _ = collect_predictions(model, data_yaml, cfg, 0.001, 0.75, cfg.tuning)
        self.assertEqual({int(Path(row["image"]).stem) for row in records}, set(self.split["splits"]["val"]))

    def test_missing_test_and_invalid_eval_selection_fail_explicitly(self):
        cfg = self.cfg()
        cfg.data.split_manifest = str(self.parent_path)
        root = Path(cfg.analysis.run_dir)
        cfg.evaluation.split = "test"
        with patch("src.evaluation.resolve_analysis", return_value=(cfg, root, root / "best.pt", self.parent)):
            with self.assertRaisesRegex(ValueError, "no requested evaluation split"):
                run_evaluation(cfg)
        cfg.evaluation.split = "train"
        with self.assertRaisesRegex(ValueError, "val or test"):
            with analysis_stage(root, "evaluation", cfg):
                pass

    def test_multi_gpu_shards_only_selected_test_images(self):
        cfg = self.cfg()
        cfg.evaluation.split = "test"
        cfg.evaluation.device = [0, 1]
        data_yaml = prepare(self.root, cfg.data.prepared_dir, split_manifest=self.split_path)
        context = MagicMock()
        shards = []
        def process(**kwargs):
            args = kwargs["args"]
            paths, output = args[1], args[2]
            shards.extend(paths)
            def start():
                write_json(output, [{"image": p, "predictions": []} for p in paths])
            return SimpleNamespace(start=start, join=lambda: None, exitcode=0)
        context.Process.side_effect = process
        with patch("src.evaluation_common.multiprocessing.get_context", return_value=context):
            records, _ = collect_predictions_multi_gpu("best.pt", data_yaml, cfg, 0.001, 0.75, cfg.evaluation)
        self.assertEqual({int(Path(p).stem) for p in shards}, set(self.split["splits"]["test"]))
        self.assertEqual(len(shards), len(set(shards)))
        self.assertEqual(len(records), len(shards))

    def test_report_does_not_compare_different_memberships(self):
        root = self.folder / "report"
        stages = {}
        for variant, identity in (("baseline", "a"), ("tuned", "b")):
            directory = root / "evaluation" / "test" / variant
            write_json(directory / "metrics.json", {"evaluation_split": "test", "evaluation_split_sha256": identity})
            stages[f"evaluation/test/{variant}"] = {"status": "complete", "path": str(directory.relative_to(root))}
        self.assertEqual(list(_evaluation_pairs(root, {"stages": stages})), [])


if __name__ == "__main__":
    unittest.main()
