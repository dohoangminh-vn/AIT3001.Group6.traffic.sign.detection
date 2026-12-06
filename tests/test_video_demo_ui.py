"""Optional UI checks; install requirements-demo.txt to run these tests."""

import importlib.util
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit is optional")
class VideoDemoUITests(unittest.TestCase):
    def app(self, checkpoint):
        from streamlit.testing.v1 import AppTest

        return AppTest.from_file(str(Path(__file__).resolve().parents[1] / "demo.py"),
                                 default_timeout=15)

    def test_missing_checkpoint_is_actionable(self):
        with patch.object(sys, "argv", ["demo.py", "--checkpoint", "missing-demo-checkpoint.pt"]):
            app = self.app(None).run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("download_demo_model.py", app.error[0].value)

    def test_cpu_controls_and_session_model_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "best.pt"
            checkpoint.write_bytes(b"test")
            loader = MagicMock(return_value=SimpleNamespace(names={0: "stop", 1: "yield"}))
            modules = {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
                       "ultralytics": SimpleNamespace(YOLO=loader)}
            with patch.object(sys, "argv", ["demo.py", "--checkpoint", str(checkpoint)]), \
                 patch.dict(sys.modules, modules), \
                 patch("src.video_demo.require_ffmpeg", return_value="ffmpeg"):
                app = self.app(checkpoint).run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(app.selectbox[0].options, ["Auto", "CPU"])
                self.assertTrue(app.button[0].disabled)
                self.assertEqual(app.multiselect[0].value, [0, 1])
                app.slider[0].set_value(0.5).run()
                self.assertEqual(len(app.exception), 0)
                loader.assert_called_once()

    def test_missing_ffmpeg_shows_error_without_loading_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "best.pt"
            checkpoint.write_bytes(b"test")
            with patch.object(sys, "argv", ["demo.py", "--checkpoint", str(checkpoint)]), \
                 patch("src.video_demo.require_ffmpeg", side_effect=RuntimeError("FFmpeg missing")):
                app = self.app(checkpoint).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.error[0].value, "FFmpeg missing")

    def test_running_job_locks_controls_and_can_be_stopped(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "best.pt"
            source = Path(temporary) / "input.mp4"
            checkpoint.write_bytes(b"test")
            source.write_bytes(b"test-video")
            cancel = threading.Event()
            job = SimpleNamespace(
                source=source, thread=SimpleNamespace(is_alive=lambda: True),
                cancel=cancel, stop=cancel.set,
                snapshot=lambda: dict(status="running", preview=None, read_frames=1,
                                      total_frames=10, processed_frames=1, fps=2.0,
                                      elapsed=0.5, error=None, output=None))
            model = SimpleNamespace(names={0: "stop"})
            modules = {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
                       "ultralytics": SimpleNamespace(YOLO=MagicMock(return_value=model))}
            with patch.object(sys, "argv", ["demo.py", "--checkpoint", str(checkpoint)]), \
                 patch.dict(sys.modules, modules), \
                 patch("src.video_demo.require_ffmpeg", return_value="ffmpeg"):
                app = self.app(checkpoint)
                app.session_state["video_job"] = job
                app.session_state["demo_model"] = model
                app.session_state["model_key"] = (str(checkpoint.resolve()), checkpoint.stat().st_mtime_ns, "cpu")
                app.run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual([item.value for item in app.error], [])
                self.assertTrue(all(widget.disabled for widget in app.slider))
                self.assertTrue(app.multiselect[0].disabled)
                self.assertTrue(app.button[0].disabled)
                self.assertFalse(app.button[1].disabled)
                app.button[1].click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertTrue(cancel.is_set())

    def test_completed_job_plays_inline_without_download_button(self):
        import streamlit as st

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "best.pt"
            source = Path(temporary) / "input.mp4"
            output = Path(temporary) / "result.mp4"
            checkpoint.write_bytes(b"test")
            source.write_bytes(b"source-video")
            output.write_bytes(b"annotated-video")
            job = SimpleNamespace(
                source=source, thread=SimpleNamespace(is_alive=lambda: False),
                cancel=threading.Event(),
                snapshot=lambda: dict(status="complete", preview=None, read_frames=10,
                                      total_frames=10, processed_frames=10, fps=2.0,
                                      elapsed=5.0, error=None, output=str(output)))
            modules = {"torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
                       "ultralytics": SimpleNamespace(YOLO=MagicMock(
                           return_value=SimpleNamespace(names={0: "stop"})))}
            with patch.object(sys, "argv", ["demo.py", "--checkpoint", str(checkpoint)]), \
                 patch.dict(sys.modules, modules), \
                 patch("src.video_demo.require_ffmpeg", return_value="ffmpeg"), \
                 patch("streamlit.video", wraps=st.video) as video, \
                 patch("streamlit.download_button") as download:
                app = self.app(checkpoint)
                app.session_state["video_job"] = job
                app.run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(video.call_count, 2)
                self.assertEqual(video.call_args.args, (str(output),))
                self.assertEqual(video.call_args.kwargs, dict(autoplay=True, muted=True))
                download.assert_not_called()
                self.assertEqual(len(app.success), 1)


if __name__ == "__main__":
    unittest.main()
