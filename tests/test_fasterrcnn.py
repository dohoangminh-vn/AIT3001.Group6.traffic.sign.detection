import csv
import ast
import json
import pickle
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from src.analysis import read_json, resolve_analysis, write_json
from src.diagnostics import _read_predictions
from src.fasterrcnn import _build_model, _make_train_transforms, train
from src.inference import FasterRCNNPredictor
from src.evaluation_common import save_coco_metrics
from test_analysis import config, source_fixture
from test_reporting import report_fixture


class FasterRCNNTests(unittest.TestCase):
    def test_hsv_matches_pinned_yolo_and_preserves_geometry_and_labels(self):
        import cv2
        from ultralytics.data.augment import RandomHSV
        settings = OmegaConf.load("configs/model/fasterrcnn.yaml").augmentation
        rgb = np.random.default_rng(17).integers(0, 256, (40, 80, 3), dtype=np.uint8)
        sample = {"image": rgb, "bboxes": [[10, 10, 30, 20]], "class_labels": [7]}
        plain = _make_train_transforms(settings, False, 640)(**sample)
        np.random.seed(41)
        expected = RandomHSV(.015, .2, .4)({"img": cv2.cvtColor(plain["image"], cv2.COLOR_RGB2BGR)})["img"]
        np.random.seed(41)
        transform = _make_train_transforms(settings, True, 640)
        actual = transform(**sample)
        np.testing.assert_array_equal(actual["image"], cv2.cvtColor(expected, cv2.COLOR_BGR2RGB))
        np.testing.assert_allclose(actual["bboxes"], plain["bboxes"])
        self.assertEqual(actual["class_labels"], plain["class_labels"])
        np.testing.assert_array_equal(_make_train_transforms(settings, False, 640)(**sample)["image"], plain["image"])
        pickle.loads(pickle.dumps(transform))  # DataLoader spawn workers.

    def test_model_reconstruction_never_downloads_pretrained_weights(self):
        model = SimpleNamespace(roi_heads=SimpleNamespace(
            box_predictor=SimpleNamespace(cls_score=SimpleNamespace(in_features=16))))
        with patch("torchvision.models.detection.fasterrcnn_resnet50_fpn_v2", return_value=model) as build:
            result = _build_model(weights_name=None)
        self.assertIsNone(build.call_args.kwargs["weights"])
        self.assertIsNone(build.call_args.kwargs["weights_backbone"])
        self.assertEqual(result.roi_heads.box_predictor.cls_score.out_features, 8)
        self.assertEqual(build.call_args.kwargs["min_size"], 640)
        self.assertEqual(build.call_args.kwargs["max_size"], 640)

    def test_predictor_restores_boxes_classes_empty_results_and_runtime_settings(self):
        class Detector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transform = SimpleNamespace()
                self.roi_heads = SimpleNamespace()

            def forward(self, images):
                self.shapes = [tuple(image.shape) for image in images]
                return [{"boxes": torch.tensor([[20., 200., 60., 240.], [0., 0., 1., 1.], [0., 0., 2., 2.]]),
                         "labels": torch.tensor([7, 0, 8]), "scores": torch.tensor([.9, .9, .9])},
                        {"boxes": torch.empty((0, 4)), "labels": torch.empty(0, dtype=torch.int64),
                         "scores": torch.empty(0)}]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = [root / "wide.png", root / "tall.png"]
            for path, size in zip(paths, [(320, 160), (160, 320)]):
                Image.new("RGB", size, "red").save(path)
            checkpoint = root / "best.pt"
            torch.save({"model": {}, "names": [f"sign{i}" for i in range(7)]}, checkpoint)
            model = Detector()
            with patch("src.fasterrcnn._build_model", return_value=model) as build:
                predictor = FasterRCNNPredictor(checkpoint)
            self.assertIsNone(build.call_args.kwargs["weights_name"])
            results = list(predictor.predict(paths, batch=2, device="cpu", half=True, conf=.25, iou=.6, max_det=12))
            rows = _read_predictions(results[0])
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["class_id"], 6)
            np.testing.assert_allclose(rows[0]["box"], [10, 20, 30, 40])
            self.assertEqual(_read_predictions(results[1]), [])
            self.assertEqual(model.shapes, [(3, 640, 640)] * 2)
            self.assertEqual(model.roi_heads.score_thresh, .25)
            self.assertEqual(model.roi_heads.nms_thresh, .6)
            self.assertEqual(model.roi_heads.detections_per_img, 12)
            results[0].save(filename=str(root / "overlay.jpg"))
            self.assertTrue((root / "overlay.jpg").is_file())
            with self.assertRaisesRegex(ValueError, "positive"):
                list(predictor.predict(paths, device="cpu", tile=-1))

    def test_build_model_applies_custom_anchor_sizes_and_predictor_restores_them(self):
        model = SimpleNamespace(
            rpn=SimpleNamespace(anchor_generator=None),
            roi_heads=SimpleNamespace(box_predictor=SimpleNamespace(cls_score=SimpleNamespace(in_features=16))),
            load_state_dict=lambda state: None,
            eval=lambda: None,
        )
        with patch("torchvision.models.detection.fasterrcnn_resnet50_fpn_v2", return_value=model):
            result = _build_model(weights_name=None, anchor_sizes=[16, 32, 64, 128, 256])
        self.assertEqual(result.rpn.anchor_generator.sizes, ((16,), (32,), (64,), (128,), (256,)))
        with tempfile.TemporaryDirectory() as temporary:
            ckpt = Path(temporary) / "best.pt"
            torch.save({"model": {}, "names": ["s"] * 7, "anchor_sizes": [16, 32, 64, 128, 256]}, ckpt)
            with patch("src.fasterrcnn._build_model", return_value=model) as build:
                FasterRCNNPredictor(ckpt)
            self.assertEqual(build.call_args.kwargs["anchor_sizes"], [16, 32, 64, 128, 256])

    def test_tiling_helpers_and_tiled_predictor(self):
        from src.tiling import compute_tile_windows, crop_tile_boxes, crop_tile_image, merge_tile_predictions

        windows = compute_tile_windows(1622, 626, tile_size=640, overlap=0.2)
        self.assertEqual(windows, [(0, 0, 640, 626), (512, 0, 1152, 626), (982, 0, 1622, 626)])
        crop = crop_tile_image(np.zeros((626, 1622, 3), dtype=np.uint8), windows[0], tile_size=640)
        self.assertEqual(crop.shape, (640, 640, 3))
        kept_boxes, kept_labels = crop_tile_boxes([[520, 50, 560, 90], [635, 50, 660, 90]], [1, 2], windows[0], min_visibility=0.5)
        self.assertEqual(kept_boxes, [[520.0, 50.0, 560.0, 90.0]])
        self.assertEqual(kept_labels, [1])

        class TiledDetector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transform = SimpleNamespace()
                self.roi_heads = SimpleNamespace()
                self.calls = 0

            def forward(self, images):
                self.calls += len(images)
                return [{"boxes": torch.tensor([[520., 50., 560., 90.]]),
                         "scores": torch.tensor([0.9 if idx == 0 else 0.7]),
                         "labels": torch.tensor([2])} for idx, _ in enumerate(images)]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            img_path = root / "wide.png"
            Image.new("RGB", (1622, 626), "white").save(img_path)
            ckpt = root / "best.pt"
            torch.save({"model": {}, "names": [f"s{i}" for i in range(7)]}, ckpt)
            detector = TiledDetector()
            with patch("src.fasterrcnn._build_model", return_value=detector):
                predictor = FasterRCNNPredictor(ckpt)
            results = list(predictor.predict([img_path], device="cpu", batch=2, conf=0.25, iou=0.5, tile=640))
            self.assertEqual(detector.calls, 3)
            preds = _read_predictions(results[0])
            self.assertEqual(len(preds), 3)  # Three distinct mapped tiles at x0=0, 512, 982

        boxes, scores, labels = merge_tile_predictions(
            [{"boxes": torch.tensor([[520., 50., 560., 90.]]), "scores": torch.tensor([0.9]), "labels": torch.tensor([2])},
             {"boxes": torch.tensor([[8., 50., 48., 90.]]), "scores": torch.tensor([0.7]), "labels": torch.tensor([2])}],
            [(0, 0, 640, 626), (512, 0, 1152, 626)], 1622, 626, nms_iou=0.5, score_threshold=0.001, max_detections=300,
        )
        self.assertEqual(boxes.shape, (1, 4))
        self.assertAlmostEqual(float(scores[0]), 0.9, places=5)

    def test_coco_report_ap_curves_empty_predictions_and_absent_class(self):
        dataset = {"images": [{"id": 1, "width": 100, "height": 100}],
                   "categories": [{"id": 0, "name": "sign"}],
                   "annotations": [{"id": 1, "image_id": 1, "category_id": 0,
                                    "bbox": [10, 10, 10, 10], "area": 100, "iscrowd": 0}]}
        perfect = [{"image_id": 1, "category_id": 0, "bbox": [10, 10, 10, 10], "score": .9}]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertAlmostEqual(save_coco_metrics(dataset, perfect, {0: "sign", 1: "absent"}, root)[1], 1)
            with (root / "class_ap.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[1]["ap50"], "")
            self.assertIn("COCO PR IoU=0.50", (root / "native_curves.csv").read_text(encoding="utf-8-sig"))
            self.assertEqual(save_coco_metrics(dataset, [], {0: "sign"}, root), (0., 0.))

    def test_artifact_restores_fasterrcnn_without_overwriting_stage_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, output = Path(temporary) / "source", Path(temporary) / "output"
            source_fixture(source)
            saved = OmegaConf.load(source / "resolved_config.yaml")
            saved.model = OmegaConf.load("configs/model/fasterrcnn.yaml")
            OmegaConf.save(saved, source / "resolved_config.yaml", resolve=True)
            manifest = read_json(source / "run_manifest.json")
            manifest["backend"] = "fasterrcnn"
            (source / "run_manifest.json").write_text(json.dumps(manifest))
            cfg = config()
            cfg.analysis.run_dir = str(output)
            cfg.analysis.checkpoint = "wandb://team/project/run_abc_model:v1"
            cfg.analysis.cache_dir = str(Path(temporary) / "cache")
            cfg.evaluation.imgsz = 640
            cfg.evaluation.inference.nms_iou = .6
            artifact = SimpleNamespace(entity="team", project="project", name="run_abc_model:v1",
                                       download=MagicMock(return_value=str(source)))
            wandb = MagicMock()
            wandb.Api.return_value.artifact.return_value = artifact
            with patch.dict("sys.modules", {"wandb": wandb}):
                restored, _, _, expected = resolve_analysis(cfg)
            self.assertEqual(restored.model.backend, "fasterrcnn")
            self.assertEqual(restored.evaluation.inference.nms_iou, .6)
            self.assertEqual(restored.evaluation.imgsz, 640)
            self.assertEqual(expected["splits"]["val"], [1, 2])

    def test_training_writes_portable_artifact_history_and_independent_stages(self):
        class TinyDetector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.parameter = torch.nn.Parameter(torch.tensor(1.))

            def forward(self, images, targets=None):
                if self.training:
                    return {"loss": self.parameter.square()}
                return [{"boxes": torch.empty((0, 4)), "scores": torch.empty(0),
                         "labels": torch.empty(0, dtype=torch.int64)} for image in images]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = root / "raw" / "traffic_train" / "images"
            images.mkdir(parents=True)
            columns = ["image_id", "street_id", "category_id", "box_id", "file_name", "width", "height", "bbox", "supercategory"]
            with (images.parent / "annotation.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, columns)
                writer.writeheader()
                for i in range(1, 8):
                    Image.new("RGB", (100, 50)).save(images / f"{i}.png")
                    writer.writerow(dict(image_id=i, street_id=i, category_id=i, box_id=i, file_name=f"{i}.png",
                                         width=100, height=50, bbox="[10, 20, 20, 10]", supercategory=f"class{i}"))
            cfg = config()
            cfg.model = OmegaConf.load("configs/model/fasterrcnn.yaml")
            cfg.data.root, cfg.data.prepared_dir = str(root / "raw"), str(root / "prepared")
            cfg.data.image_size = 64
            cfg.output_dir = str(root / "runs")
            cfg.augmentation.enabled = False
            cfg.model.device, cfg.model.workers, cfg.model.epochs, cfg.model.fraction = "cpu", 0, 2, .02
            cfg.model.scheduler.warmup_epochs, cfg.model.scheduler.cosine_epochs = 1, 1
            cfg.tracking.checkpoint_every = 1
            cfg.training_validation.nms_iou = .6
            wandb = MagicMock()
            run = wandb.init.return_value.__enter__.return_value
            run.id, run.name, run.entity, run.project, run.url = "abc", "training", "team", "project", "https://wandb.ai/run"
            run.log_artifact.return_value.name = "run_abc_model:v0"
            with patch("src.fasterrcnn._build_model", return_value=TinyDetector()) as build, \
                 patch.dict("sys.modules", {"wandb": wandb}):
                train(cfg)
            self.assertEqual(build.call_args.args[2]["nms_iou"], .6)
            directory = next((root / "runs").iterdir())
            manifest = read_json(directory / "run_manifest.json")
            self.assertEqual(manifest["backend"], "fasterrcnn")
            self.assertEqual(manifest["artifact_uri"], "wandb://team/project/run_abc_model:v0")
            self.assertEqual(manifest["stages"], {"training": {"status": "complete"}})
            self.assertTrue((directory / "split" / "split.json").is_file())
            self.assertFalse((directory / "small_object_metrics.csv").exists())
            self.assertEqual(len((directory / "results.csv").read_text().splitlines()), 3)
            best = torch.load(directory / "weights" / "best.pt", weights_only=True)
            self.assertEqual(len(best["names"]), 7)
            self.assertEqual(wandb.Artifact.call_args.args, ("run_abc_model",))

    def test_tiled_training_with_grad_accum_and_anchors_saves_checkpoint_metadata(self):
        class TinyTiledDetector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.parameter = torch.nn.Parameter(torch.tensor(1.))

            def forward(self, images, targets=None):
                if self.training:
                    return {"loss": self.parameter.square()}
                return [{"boxes": torch.empty((0, 4)), "scores": torch.empty(0),
                         "labels": torch.empty(0, dtype=torch.int64)} for _ in images]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = root / "raw" / "traffic_train" / "images"
            images.mkdir(parents=True)
            columns = ["image_id", "street_id", "category_id", "box_id", "file_name", "width", "height", "bbox", "supercategory"]
            with (images.parent / "annotation.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, columns)
                writer.writeheader()
                for i in range(1, 8):
                    Image.new("RGB", (80, 40)).save(images / f"{i}.png")
                    writer.writerow(dict(image_id=i, street_id=i, category_id=i, box_id=i, file_name=f"{i}.png",
                                         width=80, height=40, bbox="[10, 10, 20, 10]", supercategory=f"class{i}"))
            cfg = config()
            cfg.model = OmegaConf.load("configs/model/fasterrcnn.yaml")
            cfg.data.root, cfg.data.prepared_dir = str(root / "raw"), str(root / "prepared")
            cfg.output_dir = str(root / "runs")
            cfg.augmentation.enabled = True
            cfg.model.device, cfg.model.workers, cfg.model.epochs, cfg.model.fraction = "cpu", 0, 2, 1.0
            cfg.model.batch_size, cfg.model.grad_accum_steps = 1, 2
            cfg.model.anchor_sizes = [16, 32, 64, 128, 256]
            cfg.model.tiling.enabled = True
            cfg.model.tiling.tile_size = 64
            cfg.model.tiling.overlap = 0.2
            cfg.model.scheduler.warmup_epochs, cfg.model.scheduler.cosine_epochs = 1, 1
            cfg.tracking.checkpoint_every = 1
            wandb = MagicMock()
            run = wandb.init.return_value.__enter__.return_value
            run.id, run.name, run.entity, run.project, run.url = "t1", "tiled-run", "team", "project", "https://wandb.ai/run"
            run.log_artifact.return_value.name = "run_t1_model:v0"
            with patch("src.fasterrcnn._build_model", return_value=TinyTiledDetector()) as build, \
                 patch.dict("sys.modules", {"wandb": wandb}):
                train(cfg)
            self.assertEqual(build.call_args.kwargs["anchor_sizes"], [16, 32, 64, 128, 256])
            directory = next((root / "runs").iterdir())
            best = torch.load(directory / "weights" / "best.pt", weights_only=True)
            self.assertEqual(best["anchor_sizes"], [16, 32, 64, 128, 256])
            self.assertTrue(best["tiling"]["enabled"])
            self.assertEqual(best["tiling"]["tile_size"], 64)

    def test_export_accepts_backend_neutral_metrics_and_legacy_yolo(self):
        from src.reporting import export_reports
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "run"
            report_fixture(root)
            metrics = root / "evaluation" / "baseline" / "attempt" / "metrics.json"
            value = read_json(metrics)
            value["ap"] = value.pop("ultralytics")
            value["ap_source"] = "coco"
            metrics.write_text(json.dumps(value))
            archive = export_reports(root, Path(temporary) / "exports")
            with zipfile.ZipFile(archive) as bundle:
                self.assertIn("mAP50", bundle.read("source-run/index.html").decode())

    def test_fasterrcnn_evaluate_and_small_eval_share_original_area_and_samples(self):
        from src.evaluation import run_evaluation
        from src.small_evaluation import run_small_evaluation
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = source_fixture(root)
            expected["splits"]["val"] = list(range(1, 7))
            write_json(root / "split.json", expected)
            cfg = config()
            cfg.model = OmegaConf.load("configs/model/fasterrcnn.yaml")
            cfg.analysis.run_dir, cfg.data.prepared_dir = str(root), str(root)
            cfg.evaluation.device, cfg.tracking.mode = "cpu", "disabled"
            cfg.evaluation.conf = .75
            names = {0: "sign"}
            dataset = {"images": [], "categories": [{"id": 0, "name": "sign"}], "annotations": []}
            records = []
            for i in range(1, 7):
                path = root / f"{i}.png"
                Image.new("RGB", (320, 160), "white").save(path)
                dataset["images"].append({"id": i, "file_name": path.name, "width": 320, "height": 160})
                dataset["annotations"].append({"id": i, "image_id": i, "category_id": 0,
                                                "bbox": [10, 20, 10, 10], "area": 100, "iscrowd": 0})
                records.append({"image": path.name, "image_path": str(path),
                                "ground_truths": [{"class_id": 0, "box": [10, 20, 20, 30]}],
                                "predictions": [{"class_id": 0, "box": [10, 20, 20, 30], "confidence": .5}]})
            wandb = MagicMock()
            with patch.dict("sys.modules", {"wandb": wandb}), \
                 patch("src.inference.load_model") as load:
                for module, run in [("src.evaluation", run_evaluation), ("src.small_evaluation", run_small_evaluation)]:
                    with patch(f"{module}.resolve_analysis", return_value=(cfg, root, root / "best.pt", expected)), \
                         patch(f"{module}.prepare_analysis", return_value=root / "data.yaml"), \
                         patch(f"{module}._load_validation_ground_truth", return_value=(dataset, {})), \
                         patch(f"{module}.collect_predictions", return_value=(records, names)) as collect:
                        if module == "src.evaluation":
                            evaluated = run(cfg)
                        else:
                            small = run(cfg)
                            cfg.small_evaluation.sample_manifest = str(small / "sample_manifest.json")
                            repeated = run(cfg)
                    self.assertEqual(collect.call_args.args[3], .001)
                self.assertTrue(all(call.args[1] == "fasterrcnn" for call in load.call_args_list))
            metrics = read_json(evaluated / "metrics.json")
            self.assertEqual(metrics["ap_source"], "coco")
            self.assertNotIn("ultralytics", metrics)
            self.assertAlmostEqual(metrics["ap"]["map50"], 1.)
            self.assertEqual(metrics["operating"]["fn"], 6)
            self.assertEqual(read_json(small / "sample_manifest.json"), read_json(repeated / "sample_manifest.json"))
            self.assertEqual(len(read_json(small / "sample_manifest.json")["samples"]), 6)
            with (small / "small_object_metrics.csv").open(encoding="utf-8-sig") as stream:
                first = next(csv.DictReader(stream))
            self.assertEqual(first["gt_bbox_count"], "6")  # 100px² before resize, 400px² after resize.

    def test_diagnostics_and_public_predictions_use_fasterrcnn(self):
        from src.diagnostics import run_diagnostics
        from src.evaluation import run_predictions
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = source_fixture(root)
            write_json(root / "split.json", expected)
            image = root / "1.png"
            Image.new("RGB", (100, 50), "white").save(image)
            labels = root / "labels"
            labels.mkdir()
            (labels / "1.txt").write_text("0 0.2 0.5 0.2 0.2\n")
            cfg = config()
            cfg.model = OmegaConf.load("configs/model/fasterrcnn.yaml")
            cfg.analysis.run_dir, cfg.data.prepared_dir, cfg.data.root = str(root), str(root), str(root)
            cfg.diagnostic.device = "cpu"
            cfg.analysis.checkpoint = "wandb://team/project/run_abc_model:v0"
            with patch("src.analysis.resolve_analysis", return_value=(cfg, root, root / "best.pt", expected)), \
                 patch("src.analysis.prepare_analysis", return_value=root / "data.yaml"), \
                 patch("src.diagnostics._load_dataset", return_value=([image], labels, {0: "sign"})), \
                 patch("src.diagnostics._read_predictions", return_value=[{"class_id": 0, "box": [10, 20, 30, 30], "confidence": .9}]), \
                 patch("src.inference.load_model") as load:
                load.return_value.predict.return_value = iter([object()])
                diagnosed = run_diagnostics(cfg)
                load.assert_called_once_with(root / "best.pt", "fasterrcnn")
            self.assertTrue((diagnosed / "images" / "1.jpg").is_file())
            public = root / "traffic_public_test" / "images"
            public.mkdir(parents=True)
            Image.new("RGB", (100, 50), "white").save(public / "public.png")
            result = MagicMock()
            result.save.side_effect = lambda filename: Image.new("RGB", (100, 50)).save(filename)
            with patch("src.evaluation.resolve_analysis", return_value=(cfg, root, root / "best.pt", expected)), \
                 patch("src.evaluation.prepare_analysis", return_value=root / "data.yaml"), \
                 patch("src.inference.load_model") as load:
                load.return_value.predict.return_value = iter([result])
                predicted = run_predictions(cfg)
                load.assert_called_once_with(root / "best.pt", "fasterrcnn")
            self.assertTrue((predicted / "public.jpg").is_file())

    def test_multi_gpu_workers_receive_backend_and_merge_cpu_predictions(self):
        from src.evaluation_common import collect_predictions_multi_gpu
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images, labels = [], root / "labels"
            labels.mkdir()
            for i in range(3):
                image = root / f"{i}.png"
                Image.new("RGB", (100, 50)).save(image)
                (labels / f"{i}.txt").write_text("")
                images.append(image)
            cfg = config()
            cfg.model = OmegaConf.load("configs/model/fasterrcnn.yaml")
            cfg.evaluation.device = [0, 1]
            context, shards = MagicMock(), []
            def process(**kwargs):
                args = kwargs["args"]
                self.assertEqual(args[-1], "fasterrcnn")
                shards.extend(args[1])
                return SimpleNamespace(start=lambda: write_json(args[2], [{"image": path, "predictions": []} for path in args[1]]),
                                       join=lambda: None, exitcode=0)
            context.Process.side_effect = process
            with patch("src.evaluation_common._load_dataset", return_value=(images, labels, {0: "sign"})), \
                 patch("src.evaluation_common.multiprocessing.get_context", return_value=context):
                records, _ = collect_predictions_multi_gpu("best.pt", "data.yaml", cfg, .001, .75, cfg.evaluation)
            self.assertEqual(len(shards), len(set(shards)))
            self.assertEqual(len(records), 3)

    def test_tuning_reruns_nms_and_reuses_confidence_predictions(self):
        from src.tuning import run_tuning
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = source_fixture(root)
            cfg = config()
            cfg.model = OmegaConf.load("configs/model/fasterrcnn.yaml")
            cfg.tuning.device = "cpu"
            cfg.tuning.nms_iou["values"] = [.5, .75]
            cfg.tuning.conf["values"] = [.1, .5]
            records = [{"image": "1.png", "ground_truths": [{"class_id": 0, "box": [0, 0, 8, 8]}],
                        "predictions": [{"class_id": 0, "box": [0, 0, 8, 8], "confidence": .8}]}]
            with patch("src.tuning.resolve_analysis", return_value=(cfg, root, root / "best.pt", expected)), \
                 patch("src.tuning.prepare_analysis", return_value="data.yaml"), \
                 patch("src.inference.load_model") as load, \
                 patch("src.tuning.collect_predictions", return_value=(records, {0: "sign"})) as collect, \
                 patch("src.evaluation_common._load_validation_ground_truth", return_value=({}, {})), \
                 patch("src.evaluation_common.evaluate_coco_predictions", side_effect=[(.8, .6), (.9, .7)]), \
                 patch("src.evaluation_common.coco_predictions_from_records", return_value=[]):
                load.return_value.model.end2end = False
                output = run_tuning(cfg)
            load.assert_called_once_with(root / "best.pt", "fasterrcnn")
            self.assertEqual(collect.call_count, 3)  # Two NMS passes + one cached confidence pass.
            result = read_json(output / "best_thresholds.json")
            self.assertEqual(result["selected_thresholds"], {"conf": .5, "nms_iou": .75})

    def test_notebook_cells_and_optional_commands_compile_and_use_fasterrcnn(self):
        notebooks = [
            "notebooks/kaggle_fasterrcnn_pipeline.ipynb",
            "notebooks/kaggle_fasterrcnn_01_eval_baseline.ipynb",
            "notebooks/kaggle_fasterrcnn_02_anchor16_640.ipynb",
            "notebooks/kaggle_fasterrcnn_03_1280_hsv.ipynb",
            "notebooks/kaggle_fasterrcnn_04_tiling640.ipynb",
            "notebooks/kaggle_fasterrcnn_05_baseline_clean_640.ipynb",
            "notebooks/kaggle_fasterrcnn_06_anchor8_640.ipynb",
            "notebooks/kaggle_fasterrcnn_07_960_hsv.ipynb",
            "notebooks/kaggle_fasterrcnn_08_1280_anchor32.ipynb",
            "notebooks/kaggle_fasterrcnn_09_tiling480.ipynb",
        ]
        for path in notebooks:
            with self.subTest(notebook=path):
                notebook = read_json(path)
                for item in notebook["cells"]:
                    if item["cell_type"] != "code":
                        continue
                    source = "".join(item["source"])
                    compile(source, f"<{path}>", "exec")
                    optional = "\n".join(line[2:] for line in source.splitlines() if line.startswith("# "))
                    if optional.lstrip().startswith("run_command(["):
                        compile(optional, f"<optional {path}>", "exec")
                    self.assertEqual(item["outputs"], [])
        pipeline_source = "\n".join("".join(item["source"]) for item in read_json(notebooks[0])["cells"])
        self.assertIn("'model.epochs=20'", pipeline_source)
        self.assertIn("'data.image_size=640'", pipeline_source)
        self.assertIn("annotation_patches/cross_class_v1/decisions.csv", pipeline_source)
        self.assertNotIn("'model.train_args", pipeline_source)
        self.assertNotIn("run_8o1lxum2", pipeline_source)

    def test_notebook_hydra_overrides_compose_for_every_command(self):
        from hydra import compose, initialize_config_dir
        notebook_paths = [
            ("notebooks/kaggle_fasterrcnn_pipeline.ipynb", 8),
            ("notebooks/kaggle_fasterrcnn_01_eval_baseline.ipynb", 1),
            ("notebooks/kaggle_fasterrcnn_02_anchor16_640.ipynb", 6),
            ("notebooks/kaggle_fasterrcnn_03_1280_hsv.ipynb", 6),
            ("notebooks/kaggle_fasterrcnn_04_tiling640.ipynb", 6),
            ("notebooks/kaggle_fasterrcnn_05_baseline_clean_640.ipynb", 6),
            ("notebooks/kaggle_fasterrcnn_06_anchor8_640.ipynb", 6),
            ("notebooks/kaggle_fasterrcnn_07_960_hsv.ipynb", 6),
            ("notebooks/kaggle_fasterrcnn_08_1280_anchor32.ipynb", 6),
            ("notebooks/kaggle_fasterrcnn_09_tiling480.ipynb", 6),
        ]
        for path, min_commands in notebook_paths:
            with self.subTest(notebook=path):
                notebook = read_json(path)
                namespace = {key: Path("/kaggle/working") for key in ["DATA_ROOT", "PREPARED_DIR", "OUTPUT_ROOT", "RUN_DIR", "EXPORT_DIR"]}
                namespace.update(
                    MODEL_RECIPE="fasterrcnn", RUN_LABEL="test", TRAIN_BATCH=2,
                    GRAD_ACCUM_STEPS=1, ANCHOR_SIZES=None, AUGMENTATION_ENABLED=True,
                    TILING_ENABLED=False, TILE_SIZE=640,
                    IMAGE_SIZE=640, EPOCHS=20, WARMUP_EPOCHS=3, COSINE_EPOCHS=17, PATIENCE=10,
                    TRACKING_MODE="online", EVAL_SPLIT="val", EVALUATION_GROUND_TRUTH="clean",
                    ENTITY_ARG="tracking.entity=null",
                    EVALUATION_DATA_ARGS=["data.same_class_merge_iou=0.5"],
                    ARTIFACT_URI="wandb://team/project/run_abc_model:v0",
                    TUNED_CONF=.25, TUNED_MATCH_IOU=.5, TUNED_NMS_IOU=.75,
                    DATA_CLEANING_ARGS=["data.same_class_merge_iou=0.5"], DATA_SPLIT_ARGS=[],
                    analysis_prepared_dir=lambda uri: Path("/kaggle/working/analysis"),
                    sys=SimpleNamespace(executable="python"),
                )
                setup = ast.parse("".join(notebook["cells"][1]["source"]))
                literal_keys = {
                    "MODEL_RECIPE", "RUN_LABEL", "IMAGE_SIZE", "ANCHOR_SIZES",
                    "AUGMENTATION_ENABLED", "TILING_ENABLED", "TILE_SIZE",
                    "TRAIN_BATCH", "GRAD_ACCUM_STEPS", "EPOCHS",
                    "WARMUP_EPOCHS", "COSINE_EPOCHS", "PATIENCE",
                }
                for node in setup.body:
                    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                        name = node.targets[0].id
                        if name in literal_keys:
                            namespace[name] = eval(compile(ast.Expression(node.value), "<literal>", "eval"), namespace)
                evaluation_args = next(node.value for node in setup.body if isinstance(node, ast.Assign)
                                       and any(isinstance(target, ast.Name) and target.id == "EVALUATION_ARGS"
                                               for target in node.targets))
                namespace["EVALUATION_ARGS"] = eval(compile(ast.Expression(evaluation_args), "<evaluation args>", "eval"), namespace)
                count = 0
                with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base="1.3"):
                    for item in notebook["cells"]:
                        if item["cell_type"] != "code":
                            continue
                        source = "".join(item["source"])
                        if source.startswith("# run_command(["):
                            source = "\n".join(line[2:] if line.startswith("# ") else line for line in source.splitlines())
                        tree = ast.parse(source)
                        for node in ast.walk(tree):
                            arguments = None
                            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"run_command", "train_run"}:
                                if node.args and isinstance(node.args[0], ast.List):
                                    arguments = node.args[0]
                            if isinstance(node, ast.Assign) and isinstance(node.value, ast.List) and any(
                                    isinstance(target, ast.Name) and target.id == "small_args" for target in node.targets):
                                arguments = node.value
                            if arguments is not None:
                                command = eval(compile(ast.Expression(arguments), "<command>", "eval"), namespace)
                                compose(config_name="config", overrides=command[2:])
                                count += 1
                self.assertGreaterEqual(count, min_commands)

    def test_notebook_passes_selected_review_to_overall_and_small_evaluation(self):
        import contextlib
        import io
        notebook = read_json("notebooks/kaggle_fasterrcnn_pipeline.ipynb")
        cells = {item["id"]: "".join(item["source"]) for item in notebook["cells"]}
        setup = cells["c2c6edcb"]
        data_setup = setup[setup.index("PREPARED_TAG ="):setup.index("OUTPUT_ROOT =")]
        args_node = next(node for node in ast.parse(setup).body if isinstance(node, ast.Assign)
                         and any(isinstance(target, ast.Name) and target.id == "EVALUATION_ARGS"
                                 for target in node.targets))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for stage, filename in [("evaluation", "evaluate_run_manifest.json"),
                                    ("small_evaluation", "small_evaluate_run_manifest.json")]:
                write_json(root / filename, {"stages": {f"{stage}/val/baseline": {
                    "status": "complete", "path": stage}}})
            write_json(root / "evaluation/metrics.json", {"ground_truth_source": "clean"})
            for mode in ("clean", "artifact"):
                with self.subTest(mode=mode):
                    calls = []
                    namespace = dict(Path=Path, json=json, REPO_DIR=root, SAME_CLASS_MERGE_IOU=.5,
                                     ANNOTATION_CORRECTIONS="review/decisions.csv",
                                     SPLIT_MANIFEST="fixed.json", EVALUATION_GROUND_TRUTH=mode,
                                     EVAL_SPLIT="val", ARTIFACT_URI="wandb://team/project/run_abc_model:v0",
                                     RUN_DIR=root, DATA_ROOT=root, TRACKING_MODE="offline",
                                     sys=SimpleNamespace(executable="python"))
                    exec(data_setup, namespace)
                    namespace["analysis_prepared_dir"] = lambda uri: root / "cache"
                    namespace["run_command"] = lambda args, stage: calls.append(args)
                    exec(compile(ast.Module(body=[args_node], type_ignores=[]), "<settings>", "exec"), namespace)
                    with contextlib.redirect_stdout(io.StringIO()):
                        exec(cells["741a6b17"], namespace)
                        exec(cells["5d9e3706"], namespace)
                    self.assertIn(f"evaluation.ground_truth={mode}", calls[0])
                    self.assertIn(f"small_evaluation.ground_truth={mode}", calls[1])
                    for command in calls:
                        self.assertIn(f"data.split_manifest={(root / 'fixed.json').as_posix()}", command)
                        correction = f"data.annotation_corrections={(root / 'review/decisions.csv').as_posix()}"
                        if mode == "clean":
                            self.assertIn(correction, command)
                        else:
                            self.assertNotIn(correction, command)


if __name__ == "__main__":
    unittest.main()
