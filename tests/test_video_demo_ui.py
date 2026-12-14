"""Optional UI checks; install requirements-demo.txt to run these tests."""

import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from contextlib import chdir, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.video_demo import idle_preview
from src.demo_model import file_sha256


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit is optional")
class VideoDemoUITests(unittest.TestCase):
    @contextmanager
    def app(self, cuda=False):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "best.pt"
            checkpoint.write_bytes(b"test")
            model = SimpleNamespace(names={0: "stop", 1: "yield"}, overrides={}, predict=MagicMock())
            loader = MagicMock(return_value=model)
            modules = {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda)),
                       "ultralytics": SimpleNamespace(YOLO=loader)}
            with patch.object(sys, "argv", ["demo.py", "--backend", "pytorch", "--checkpoint", str(checkpoint)]), \
                 patch.dict(sys.modules, modules), chdir(temporary):
                app = AppTest.from_file(str(ROOT / "demo.py"), default_timeout=15)
                yield app, loader

    def job(self, status="running"):
        cancel = threading.Event()
        state = dict(status=status, preview=idle_preview(), preview_seq=4,
                     read_frames=10, total_frames=30, processed_frames=4, fps=6.0,
                     source_fps=30, dropped_frames=0, skipped_detections=6, displayed_frames=10, inference_ms=120.0,
                     duration=1.0, position=0.3, elapsed=0.5, error=None)
        return SimpleNamespace(thread=SimpleNamespace(is_alive=MagicMock(return_value=status == "running")),
                               cancel=cancel, stop=cancel.set, start=MagicMock(),
                               snapshot=lambda: state, state=state)

    @staticmethod
    def button(app, label):
        return next(item for item in app.button if item.label == label)

    def assert_clean(self, app):
        self.assertEqual([item.message for item in app.exception], [])

    def test_missing_checkpoint_is_actionable(self):
        from streamlit.testing.v1 import AppTest
        with patch.object(sys, "argv", ["demo.py", "--checkpoint", "missing-demo-checkpoint.pt"]):
            app = AppTest.from_file(str(ROOT / "demo.py")).run()
        self.assert_clean(app)
        self.assertIn("download_demo_model.py", app.error[0].value)

    def test_cpu_controls_model_cache_and_single_stage(self):
        with self.app() as (app, loader):
            app.run()
            self.assert_clean(app)
            self.assertEqual(app.selectbox(key="inference_device").options, ["Auto", "CPU"])
            self.assertTrue(self.button(app, "Chạy lại từ đầu").disabled)
            self.assertEqual(app.multiselect[0].value, [0, 1])
            self.assertEqual(app.slider(key="skip_block_frames").value, 3)
            self.assertEqual(app.slider(key="detect_block_frames").value, 3)
            self.assertFalse(app.checkbox(key="skip_detection_enabled").value)
            self.assertTrue(app.slider(key="skip_block_frames").disabled)
            self.assertEqual(app.selectbox(key="inference_size").value, 1280)
            self.assertEqual(len(app.get("component_instance")), 1)
            self.assertEqual(len(app.get("video")), 0)
            self.assertEqual(len(app.metric), 4)
            app.slider[0].set_value(0.5).run()
            self.assert_clean(app)
            loader.assert_called_once()

    def test_cuda_is_available_only_when_supported(self):
        with self.app(cuda=True) as (app, _):
            app.run()
            self.assert_clean(app)
            self.assertEqual(app.selectbox(key="inference_device").options, ["Auto", "CPU", "CUDA"])

    def test_openvino_backend_is_cpu_only_and_model_is_cached(self):
        job = self.job()
        with self.app(cuda=True) as (app, loader), \
             patch("src.demo_model.prepare_openvino", return_value=Path("cached_openvino_model")) as prepare, \
             patch("src.video_demo.VideoJob", return_value=job) as factory:
            app.run()
            app.selectbox(key="inference_backend").set_value("openvino").run()
            self.assert_clean(app)
            self.assertEqual(app.selectbox(key="inference_device").options, ["CPU"])
            prepare.assert_called_once()
            app.slider[0].set_value(0.4).run()
            prepare.assert_called_once()
            app.file_uploader[0].set_value(("clip.mp4", b"fake-video", "video/mp4")).run()
            self.assert_clean(app)
            self.assertTrue(app.selectbox(key="inference_backend").disabled)
            self.assertEqual(factory.call_args.args[3].backend, "openvino")
            self.assertEqual(factory.call_args.args[3].device, "cpu")

    def test_missing_openvino_can_switch_back_to_pytorch(self):
        with self.app() as (app, _), \
             patch("src.demo_model.prepare_openvino", side_effect=RuntimeError("Install requirements-demo.txt")):
            app.run()
            app.selectbox(key="inference_backend").set_value("openvino").run()
            self.assert_clean(app)
            self.assertIn("requirements-demo.txt", app.error[0].value)
            app.selectbox(key="inference_backend").set_value("pytorch").run()
            self.assert_clean(app)
            self.assertEqual(len(app.error), 0)

    def int8_bundle(self):
        checkpoint = Path(sys.argv[-1])
        bundle = checkpoint.parent / "test_int8_openvino_model"
        bundle.mkdir()
        for name in ("best.xml", "best.bin", "metadata.yaml"):
            (bundle / name).write_bytes(b"model")
        manifest = dict(precision="INT8", imgsz=960, checkpoint_sha256=file_sha256(checkpoint))
        (bundle / "export.json").write_text(json.dumps(manifest))
        sys.argv.extend(["--int8-model", str(bundle)])
        return bundle

    def test_int8_size_is_adjustable_caches_model_and_disables_running_controls(self):
        with self.app(cuda=True) as (app, loader), \
             patch("src.demo_model.require_openvino"), patch("src.demo_model.prepare_openvino") as prepare, \
             patch("src.video_demo.VideoJob", return_value=self.job()) as factory:
            self.int8_bundle()
            app.run()
            app.selectbox(key="inference_backend").set_value("openvino_int8").run()
            self.assert_clean(app)
            self.assertEqual(len(app.error), 0)
            self.assertEqual(app.selectbox(key="inference_device").options, ["CPU"])
            self.assertEqual(app.selectbox(key="inference_size").value, 1280)
            self.assertFalse(app.selectbox(key="inference_size").disabled)
            self.assertEqual(loader.call_count, 2)
            app.selectbox(key="inference_size").set_value(640).run()
            self.assert_clean(app)
            self.assertEqual(loader.call_count, 3)
            self.assertEqual(loader.return_value.predict.call_args.kwargs["imgsz"], 640)
            prepare.assert_not_called()
            app.slider[0].set_value(0.4).run()
            self.assertEqual(loader.call_count, 3)
            app.file_uploader[0].set_value(("clip.mp4", b"video", "video/mp4")).run()
            self.assertEqual(factory.call_args.args[3].backend, "openvino_int8")
            self.assertEqual(factory.call_args.args[3].imgsz, 640)
            self.assertTrue(app.selectbox(key="inference_backend").disabled)
            self.assertTrue(app.selectbox(key="inference_size").disabled)

    def test_missing_or_wrong_int8_bundle_can_switch_back(self):
        for wrong_checkpoint in (False, True):
            with self.subTest(wrong_checkpoint=wrong_checkpoint), self.app() as (app, _):
                if wrong_checkpoint:
                    bundle = self.int8_bundle()
                    manifest = json.loads((bundle / "export.json").read_text())
                    manifest["checkpoint_sha256"] = "wrong"
                    (bundle / "export.json").write_text(json.dumps(manifest))
                app.run()
                app.selectbox(key="inference_backend").set_value("openvino_int8").run()
                self.assert_clean(app)
                self.assertIn("export_demo_openvino.py", app.error[0].value)
                app.selectbox(key="inference_backend").set_value("pytorch").run()
                self.assert_clean(app)
                self.assertEqual(len(app.error), 0)

    def test_int8_can_be_selected_without_a_command_line_bundle_path(self):
        with self.app() as (app, _), patch("src.demo_model.require_openvino"):
            bundle = self.int8_bundle()
            del sys.argv[-2:]
            cache = Path("outputs/demo/model/openvino_int8")
            cache.mkdir(parents=True)
            bundle.rename(cache / bundle.name)
            app.run()
            app.selectbox(key="inference_backend").set_value("openvino_int8").run()
            self.assert_clean(app)
            self.assertEqual(len(app.error), 0)
            self.assertEqual(app.selectbox(key="inference_size").value, 1280)

    def test_upload_autostarts_once_and_running_job_can_be_stopped(self):
        job = self.job()
        with self.app() as (app, _), patch("src.video_demo.VideoJob", return_value=job) as factory:
            app.run()
            app.file_uploader[0].set_value(("clip.mp4", b"fake-video", "video/mp4")).run()
            self.assert_clean(app)
            factory.assert_called_once()
            job.start.assert_called_once()
            self.assertEqual(factory.call_args.args[3].classes, (0, 1))
            self.assertEqual(factory.call_args.args[3].skip_frames, 0)
            self.assertEqual(factory.call_args.args[3].detect_frames, 1)
            self.assertEqual(factory.call_args.args[1].read_bytes(), b"fake-video")
            self.assertTrue(app.file_uploader[0].disabled)
            self.assertTrue(all(widget.disabled for widget in app.slider))
            self.assertTrue(app.slider(key="skip_block_frames").disabled)
            self.assertTrue(app.multiselect[0].disabled)
            self.assertTrue(self.button(app, "Chạy lại từ đầu").disabled)
            self.assertFalse(self.button(app, "Dừng").disabled)
            self.assertEqual([metric.value for metric in app.metric], ["6.0", "30.0", "120 ms", "6"])
            app.run()
            factory.assert_called_once()
            self.button(app, "Dừng").click().run()
            self.assert_clean(app)
            self.assertTrue(job.cancel.is_set())
            self.assertTrue(self.button(app, "Dừng").disabled)

    def test_completed_upload_does_not_restart_on_settings_change_and_can_replay(self):
        job = self.job(status="complete")
        with self.app() as (app, _), patch("src.video_demo.VideoJob", return_value=job) as factory:
            app.run()
            app.file_uploader[0].set_value(("clip.mp4", b"fake-video", "video/mp4")).run()
            self.assert_clean(app)
            self.assertEqual(len(app.success), 1)
            self.assertFalse(self.button(app, "Chạy lại từ đầu").disabled)
            app.slider[0].set_value(0.5).run()
            app.checkbox(key="skip_detection_enabled").check().run()
            app.slider(key="skip_block_frames").set_value(4).run()
            factory.assert_called_once()
            self.button(app, "Chạy lại từ đầu").click().run()
            self.assert_clean(app)
            self.assertEqual(factory.call_count, 2)
            self.assertEqual(factory.call_args.args[3].confidence, 0.5)
            self.assertEqual(factory.call_args.args[3].skip_frames, 4)
            self.assertEqual(len(app.get("video")), 0)
            self.assertEqual(len(app.get("component_instance")), 1)

    def test_skip_selection_is_applied_to_first_upload(self):
        with self.app() as (app, _), patch("src.video_demo.VideoJob", return_value=self.job()) as factory:
            app.run()
            app.checkbox(key="skip_detection_enabled").check().run()
            app.slider(key="detect_block_frames").set_value(2).run()
            app.slider(key="skip_block_frames").set_value(2).run()
            app.file_uploader[0].set_value(("clip.mp4", b"fake-video", "video/mp4")).run()
            self.assert_clean(app)
            factory.assert_called_once()
            self.assertEqual(factory.call_args.args[3].skip_frames, 2)
            self.assertEqual(factory.call_args.args[3].detect_frames, 2)

    def test_skip_enabled_uses_three_detect_three_skip_preset(self):
        with self.app() as (app, _), patch("src.video_demo.VideoJob", return_value=self.job()) as factory:
            app.run()
            app.checkbox(key="skip_detection_enabled").check().run()
            app.file_uploader[0].set_value(("clip.mp4", b"video", "video/mp4")).run()
            self.assert_clean(app)
            self.assertEqual(factory.call_args.args[3].detect_frames, 3)
            self.assertEqual(factory.call_args.args[3].skip_frames, 3)
            self.assertTrue(app.slider(key="detect_block_frames").disabled)
            self.assertTrue(app.slider(key="skip_block_frames").disabled)

    def test_turning_skip_off_ignores_the_previously_selected_interval(self):
        with self.app() as (app, _), patch("src.video_demo.VideoJob", return_value=self.job()) as factory:
            app.run()
            app.checkbox(key="skip_detection_enabled").check().run()
            app.slider(key="skip_block_frames").set_value(4).run()
            app.checkbox(key="skip_detection_enabled").uncheck().run()
            self.assertTrue(app.slider(key="skip_block_frames").disabled)
            app.file_uploader[0].set_value(("clip.mp4", b"video", "video/mp4")).run()
            self.assert_clean(app)
            self.assertEqual(factory.call_args.args[3].skip_frames, 0)

    def test_new_upload_starts_new_job_and_clearing_upload_resets_stage(self):
        with self.app() as (app, _), patch("src.video_demo.VideoJob", return_value=self.job("complete")) as factory:
            app.run()
            app.file_uploader[0].set_value(("one.mp4", b"one", "video/mp4")).run()
            app.file_uploader[0].set_value(("two.mp4", b"two", "video/mp4")).run()
            self.assert_clean(app)
            self.assertEqual(factory.call_count, 2)
            app.file_uploader[0].set_value(None).run()
            self.assert_clean(app)
            self.assertEqual(app.metric[0].value, "—")
            self.assertTrue(self.button(app, "Chạy lại từ đầu").disabled)

    def test_error_and_cancelled_jobs_are_actionable(self):
        for status in ("error", "cancelled"):
            job = self.job(status)
            job.state["error"] = "Cannot open video"
            with self.subTest(status=status), self.app() as (app, _):
                app.session_state["video_job"] = job
                app.run()
                self.assert_clean(app)
                if status == "error":
                    self.assertEqual(app.error[0].value, "Cannot open video")
                else:
                    self.assertEqual(len(app.warning), 1)
                self.assertFalse(app.slider[0].disabled)

    def test_start_failure_is_not_retried_on_every_rerun(self):
        with self.app() as (app, _), patch("src.video_demo.VideoJob", side_effect=RuntimeError("start failed")) as factory:
            app.run()
            app.file_uploader[0].set_value(("clip.mp4", b"fake-video", "video/mp4")).run()
            self.assert_clean(app)
            self.assertIn("start failed", app.error[0].value)
            app.run()
            factory.assert_called_once()
            self.assertIn("start failed", app.error[0].value)
            self.assertFalse(self.button(app, "Chạy lại từ đầu").disabled)

    def test_finished_worker_triggers_full_refresh_and_unlocks_settings(self):
        job = self.job("complete")
        states = iter([True, False])
        job.thread.is_alive.side_effect = lambda: next(states, False)
        with self.app() as (app, loader):
            app.session_state["video_job"] = job
            checkpoint = Path(sys.argv[-1]).resolve()
            app.session_state["demo_model"] = loader.return_value
            app.session_state["model_key"] = (str(checkpoint), checkpoint.stat().st_mtime_ns, "cpu", "pytorch", None)
            app.run()
            self.assert_clean(app)
            self.assertFalse(app.slider[0].disabled)
            self.assertFalse(app.file_uploader[0].disabled)
            self.assertEqual(len(app.success), 1)

    def test_oversized_upload_is_rejected_before_copy_or_worker_start(self):
        from demo import start_job

        upload = SimpleNamespace(size=200 * 1024 * 1024 + 1, getbuffer=MagicMock())
        with patch("demo.VideoJob") as factory, self.assertRaisesRegex(ValueError, "200 MB"):
            start_job(MagicMock(), upload, MagicMock())
        factory.assert_not_called()
        upload.getbuffer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
