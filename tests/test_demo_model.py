import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.demo_model import (calibration_selection, file_sha256, find_int8_bundle, inspect_int8_bundle,
                            load_demo_model, prepare_openvino, require_openvino)


class DemoModelTests(unittest.TestCase):
    def fixture(self, directory):
        checkpoint = Path(directory) / "best.pt"
        checkpoint.write_bytes(b"original-weights")
        loader = MagicMock()
        loader.loaded_models = []

        def load(path, **kwargs):
            model = MagicMock()
            model.overrides = {}

            def export(**options):
                exported = Path(path).parent / "best_openvino_model"
                exported.mkdir()
                for filename in ("best.xml", "best.bin", "metadata.yaml"):
                    (exported / filename).write_bytes(b"exported")
                return str(exported)

            model.export.side_effect = export
            loader.loaded_models.append(model)
            return model

        loader.side_effect = load
        modules = {"ultralytics": SimpleNamespace(YOLO=loader, __version__="test-ultralytics")}
        return checkpoint, loader, modules

    def test_missing_openvino_has_actionable_error(self):
        with patch("src.demo_model.importlib.import_module", side_effect=ImportError("missing")), \
             self.assertRaisesRegex(RuntimeError, "requirements-demo.txt"):
            require_openvino()

    def test_export_preserves_checkpoint_and_reuses_valid_fp32_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, loader, modules = self.fixture(directory)
            cache = Path(directory) / "cache"
            with patch.dict(sys.modules, modules), \
                 patch("src.demo_model.require_openvino", return_value=SimpleNamespace(__version__="test-ov")):
                output = prepare_openvino(checkpoint, 640, cache)
                self.assertEqual(prepare_openvino(checkpoint, 640, cache), output)
            loader.assert_called_once()
            loader.loaded_models[0].export.assert_called_once_with(
                format="openvino", quantize=32, imgsz=640, batch=1,
                dynamic=True, device="cpu", nms=False)
            manifest = json.loads((output / "export.json").read_text())
            self.assertEqual((manifest["precision"], manifest["dynamic"], manifest["imgsz"]), ("FP32", True, 640))
            self.assertEqual(checkpoint.read_bytes(), b"original-weights")
            self.assertTrue(output.name.endswith("_openvino_model"))
            self.assertEqual([path.resolve() for path in cache.iterdir()], [output])

    def test_publication_copies_files_outside_private_temp_before_rename(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, loader, modules = self.fixture(directory)
            cache = Path(directory) / "cache"
            replace = Path.replace
            sources = []

            def publish(source, destination):
                sources.append(source)
                self.assertEqual(source.parent, cache.resolve())
                self.assertTrue(source.name.startswith(".publish-"))
                self.assertEqual((source / "best.bin").read_bytes(), b"exported")
                return replace(source, destination)

            with patch.dict(sys.modules, modules), \
                 patch("src.demo_model.require_openvino", return_value=SimpleNamespace(__version__="test-ov")), \
                 patch.object(Path, "replace", publish):
                output = prepare_openvino(checkpoint, 640, cache)
            self.assertEqual(len(sources), 1)
            self.assertEqual([path.resolve() for path in cache.iterdir()], [output])

    def test_publication_copy_failure_leaves_no_partial_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, _, modules = self.fixture(directory)
            cache = Path(directory) / "cache"
            copy = shutil.copyfile

            def copy_file(source, destination):
                if Path(destination).parent.name.startswith(".publish-") and Path(source).name == "metadata.yaml":
                    raise OSError("copy failed")
                return copy(source, destination)

            with patch.dict(sys.modules, modules), \
                 patch("src.demo_model.require_openvino", return_value=SimpleNamespace(__version__="test-ov")), \
                 patch("src.demo_model.shutil.copyfile", side_effect=copy_file), \
                 self.assertRaisesRegex(OSError, "copy failed"):
                prepare_openvino(checkpoint, 640, cache)
            self.assertEqual(list(cache.iterdir()), [])

    def test_cache_changes_with_weights_size_and_runtime_version(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, loader, modules = self.fixture(directory)
            cache = Path(directory) / "cache"
            ov = SimpleNamespace(__version__="one")
            with patch.dict(sys.modules, modules), patch("src.demo_model.require_openvino", return_value=ov):
                first = prepare_openvino(checkpoint, 640, cache)
                size = prepare_openvino(checkpoint, 960, cache)
                checkpoint.write_bytes(b"changed-weights")
                weights = prepare_openvino(checkpoint, 640, cache)
                ov.__version__ = "two"
                version = prepare_openvino(checkpoint, 640, cache)
            self.assertEqual(len({first, size, weights, version}), 4)
            self.assertEqual(loader.call_count, 4)

    def test_incomplete_cache_is_rebuilt_preserved_and_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, loader, modules = self.fixture(directory)
            with patch.dict(sys.modules, modules), \
                 patch("src.demo_model.require_openvino", return_value=SimpleNamespace(__version__="test-ov")):
                output = prepare_openvino(checkpoint, 640, Path(directory) / "cache")
                (output / "best.bin").unlink()
                repaired = prepare_openvino(checkpoint, 640, Path(directory) / "cache")
                self.assertNotEqual(repaired, output)
                self.assertTrue(output.is_dir())
                self.assertFalse((output / "best.bin").exists())
                self.assertGreater((repaired / "best.bin").stat().st_size, 0)
                self.assertEqual(prepare_openvino(checkpoint, 640, Path(directory) / "cache"), repaired)
            self.assertEqual(loader.call_count, 2)

    def test_invalid_json_empty_files_and_identity_mismatch_are_rebuilt(self):
        for scenario in ("json", "empty_bin", "missing_xml", "empty_metadata", "identity"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                checkpoint, loader, modules = self.fixture(directory)
                cache = Path(directory) / "cache"
                with patch.dict(sys.modules, modules), \
                     patch("src.demo_model.require_openvino", return_value=SimpleNamespace(__version__="test-ov")):
                    original = prepare_openvino(checkpoint, 640, cache)
                    if scenario == "json":
                        (original / "export.json").write_text("{broken", encoding="utf-8")
                    elif scenario == "identity":
                        manifest = json.loads((original / "export.json").read_text())
                        manifest["precision"] = "FP16"
                        (original / "export.json").write_text(json.dumps(manifest), encoding="utf-8")
                    elif scenario == "missing_xml":
                        (original / "best.xml").unlink()
                    else:
                        filename = "best.bin" if scenario == "empty_bin" else "metadata.yaml"
                        (original / filename).write_bytes(b"")
                    repaired = prepare_openvino(checkpoint, 640, cache)
                    self.assertNotEqual(repaired, original)
                    self.assertEqual(json.loads((repaired / "export.json").read_text())["precision"], "FP32")
                    self.assertEqual(prepare_openvino(checkpoint, 640, cache), repaired)
                self.assertEqual(loader.call_count, 2)

    def test_bom_manifest_is_reused_without_exporting(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, loader, modules = self.fixture(directory)
            cache = Path(directory) / "cache"
            with patch.dict(sys.modules, modules), \
                 patch("src.demo_model.require_openvino", return_value=SimpleNamespace(__version__="test-ov")):
                original = prepare_openvino(checkpoint, 640, cache)
                manifest = original / "export.json"
                text = manifest.read_text(encoding="utf-8")
                manifest.write_text(text, encoding="utf-8-sig")
                self.assertEqual(prepare_openvino(checkpoint, 640, cache), original)
            loader.assert_called_once()

    def test_rebuild_failure_keeps_previous_cache_and_source(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, loader, modules = self.fixture(directory)
            cache = Path(directory) / "cache"
            with patch.dict(sys.modules, modules), \
                 patch("src.demo_model.require_openvino", return_value=SimpleNamespace(__version__="test-ov")):
                original = prepare_openvino(checkpoint, 640, cache)
                (original / "best.bin").unlink()
                manifest = (original / "export.json").read_bytes()
                loader.side_effect = RuntimeError("export failed")
                with self.assertRaisesRegex(RuntimeError, "export failed"):
                    prepare_openvino(checkpoint, 640, cache)
                self.assertEqual((original / "export.json").read_bytes(), manifest)
                self.assertEqual(checkpoint.read_bytes(), b"original-weights")
                self.assertEqual([path.resolve() for path in cache.iterdir()], [original])

    def test_concurrent_export_reuses_complete_winner(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, loader, modules = self.fixture(directory)
            cache = Path(directory) / "cache"

            def competing_publish(exported, destination):
                shutil.copytree(exported, destination)
                raise FileExistsError("another process published first")

            with patch.dict(sys.modules, modules), \
                 patch("src.demo_model.require_openvino", return_value=SimpleNamespace(__version__="test-ov")), \
                 patch.object(Path, "replace", competing_publish):
                result = prepare_openvino(checkpoint, 640, cache)
            self.assertTrue((result / "best.bin").is_file())
            self.assertEqual([path.resolve() for path in cache.iterdir()], [result])

    def test_export_failure_does_not_publish_partial_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, loader, modules = self.fixture(directory)
            cache = Path(directory) / "cache"
            loader.side_effect = RuntimeError("export failed")
            with patch.dict(sys.modules, modules), \
                 patch("src.demo_model.require_openvino", return_value=SimpleNamespace(__version__="test-ov")), \
                 self.assertRaisesRegex(RuntimeError, "export failed"):
                prepare_openvino(checkpoint, 640, cache)
            self.assertEqual(list(cache.iterdir()), [])
            self.assertEqual(checkpoint.read_bytes(), b"original-weights")

    def test_loader_prepares_and_warms_explicit_cpu_fp32_predictor_once(self):
        model = MagicMock()
        model.overrides = {}
        loader = MagicMock(return_value=model)
        modules = {"ultralytics": SimpleNamespace(YOLO=loader)}
        with patch.dict(sys.modules, modules), patch("src.demo_model.prepare_openvino", return_value=Path("cached_openvino_model")):
            self.assertIs(load_demo_model("best.pt", "openvino", 640), model)
        self.assertEqual(model.overrides, dict(device="intel:cpu", imgsz=640, quantize=32))
        kwargs = model.predict.call_args.kwargs
        self.assertEqual((kwargs["device"], kwargs["quantize"], kwargs["imgsz"]), ("intel:cpu", 32, 640))
        self.assertEqual(kwargs["source"].shape, (640, 640, 3))
        self.assertFalse(kwargs["save"])
        model.predict.assert_called_once()

    def calibration_fixture(self, directory):
        import yaml
        from PIL import Image

        root = Path(directory) / "data"
        for part in ("images/train", "images/val", "labels/train"):
            (root / part).mkdir(parents=True)
        for index in range(4):
            Image.new("RGB", (32, 32), (index * 20, 0, 0)).save(root / "images/train" / f"{index}.png")
            (root / "labels/train" / f"{index}.txt").write_text(f"{index % 2} 0.5 0.5 0.2 0.2\n")
        data = root / "data.yaml"
        data.write_text(yaml.safe_dump(dict(path=str(root), train="images/train", val="images/val",
                                            names=["stop", "yield"])))
        return data

    def test_int8_cache_is_separate_and_tracks_calibration_content(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, loader, modules = self.fixture(directory)
            data = self.calibration_fixture(directory)
            cache = Path(directory) / "cache"
            ov = SimpleNamespace(__version__="test-ov")
            nncf = SimpleNamespace(__version__="test-nncf")
            def dependency(name):
                return nncf if name == "nncf" else ov
            with patch.dict(sys.modules, modules), patch("src.demo_model.importlib.import_module", side_effect=dependency):
                fp32 = prepare_openvino(checkpoint, 640, cache)
                int8 = prepare_openvino(checkpoint, 640, cache, precision="int8", data=data, calibration_count=3)
                self.assertNotEqual(fp32, int8)
                self.assertEqual(prepare_openvino(checkpoint, 640, cache, precision="int8", data=data,
                                                  calibration_count=3), int8)
                manifest = inspect_int8_bundle(int8, checkpoint)
                self.assertEqual(manifest["calibration"]["count"], 3)
                self.assertEqual(manifest["calibration"]["split"], "train")
                source = data.parent / "images/train" / manifest["calibration"]["images"][0]["image"]
                source.write_bytes(b"changed-image")
                changed = prepare_openvino(checkpoint, 640, cache, precision="int8", data=data, calibration_count=3)
                self.assertNotEqual(changed, int8)
                self.assertEqual(checkpoint.read_bytes(), b"original-weights")
                self.assertEqual(loader.loaded_models[1].export.call_args.kwargs["quantize"], 8)
                self.assertEqual(loader.loaded_models[1].export.call_args.kwargs["split"], "train")
                self.assertFalse(any(data.parent.glob("labels/*.cache")))

    def test_calibration_reproducible_and_rejects_missing_or_insufficient_data(self):
        with tempfile.TemporaryDirectory() as directory:
            data = self.calibration_fixture(directory)
            self.assertEqual(calibration_selection(data, 3, 42)[3], calibration_selection(data, 3, 42)[3])
            with self.assertRaisesRegex(ValueError, "found 4"):
                calibration_selection(data, 5)
            with self.assertRaisesRegex(ValueError, "positive"):
                calibration_selection(data, 0)
            with self.assertRaisesRegex(ValueError, "requires --data"):
                with patch("src.demo_model.require_openvino"):
                    prepare_openvino(data, precision="int8")

    def test_int8_loader_supports_dynamic_sizes_checks_checkpoint_and_never_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, loader, modules = self.fixture(directory)
            bundle = Path(directory) / "int8_openvino_model"
            bundle.mkdir()
            for filename in ("best.xml", "best.bin", "metadata.yaml"):
                (bundle / filename).write_bytes(b"bundle")
            manifest = dict(precision="INT8", imgsz=640, dynamic=True, checkpoint_sha256=file_sha256(checkpoint))
            (bundle / "export.json").write_text(json.dumps(manifest))
            with patch.dict(sys.modules, modules), patch("src.demo_model.require_openvino"), \
                 patch("src.demo_model.prepare_openvino") as prepare:
                model = load_demo_model(checkpoint, "openvino_int8", int8_model=bundle)
                self.assertEqual(model.predict.call_args.kwargs["quantize"], 32)  # artifact controls INT8
                prepare.assert_not_called()
                for size in (320, 640, 960, 1280):
                    model = load_demo_model(checkpoint, "openvino_int8", size, int8_model=bundle)
                    self.assertEqual(model.predict.call_args.kwargs["imgsz"], size)
                prepare.assert_not_called()
                checkpoint.write_bytes(b"other-checkpoint")
                with self.assertRaisesRegex(ValueError, "checkpoint"):
                    load_demo_model(checkpoint, "openvino_int8", int8_model=bundle)
                (bundle / "best.bin").write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "không hợp lệ"):
                    inspect_int8_bundle(bundle)

    def test_int8_failed_export_preserves_fp32_and_source(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, loader, modules = self.fixture(directory)
            data = self.calibration_fixture(directory)
            cache = Path(directory) / "cache"
            with patch.dict(sys.modules, modules), \
                 patch("src.demo_model.importlib.import_module", return_value=SimpleNamespace(__version__="test")):
                fp32 = prepare_openvino(checkpoint, cache_root=cache)
                loader.side_effect = RuntimeError("INT8 export failed")
                with self.assertRaisesRegex(RuntimeError, "INT8 export failed"):
                    prepare_openvino(checkpoint, cache_root=cache, precision="int8", data=data, calibration_count=3)
            self.assertEqual([path.resolve() for path in cache.iterdir()], [fp32])
            self.assertEqual(checkpoint.read_bytes(), b"original-weights")

    def test_missing_nncf_and_malformed_bundle_have_actionable_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, _, _ = self.fixture(directory)
            with patch("src.demo_model.require_openvino"), \
                 patch("src.demo_model.importlib.import_module", side_effect=ImportError("missing nncf")), \
                 self.assertRaisesRegex(RuntimeError, "requirements-demo.txt"):
                prepare_openvino(checkpoint, precision="int8", data="data.yaml")
            bundle = Path(directory) / "int8_openvino_model"
            bundle.mkdir()
            (bundle / "export.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "export_demo_openvino.py"):
                inspect_int8_bundle(bundle)

    def test_permission_error_is_reported_as_access_problem(self):
        with patch.object(Path, "read_text", side_effect=PermissionError("denied")), \
             self.assertRaisesRegex(ValueError, "quyền đọc"):
            inspect_int8_bundle("int8_openvino_model")

    def test_auto_discovery_skips_wrong_checkpoint_and_incomplete_bundles(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, _, _ = self.fixture(directory)
            cache = Path(directory) / "cache"
            for name in ("matching", "wrong", "incomplete"):
                bundle = cache / f"{name}_openvino_model"
                bundle.mkdir(parents=True)
                for filename in ("best.xml", "best.bin", "metadata.yaml"):
                    (bundle / filename).write_bytes(b"model")
                (bundle / "export.json").write_text(json.dumps(dict(
                    precision="INT8", imgsz=640,
                    checkpoint_sha256=file_sha256(checkpoint) if name == "matching" else "wrong")))
            (cache / "incomplete_openvino_model/best.bin").unlink()
            self.assertEqual(find_int8_bundle(checkpoint, cache), (cache / "matching_openvino_model").resolve())
            checkpoint.write_bytes(b"different-weights")
            self.assertIsNone(find_int8_bundle(checkpoint, cache))


if __name__ == "__main__":
    unittest.main()
