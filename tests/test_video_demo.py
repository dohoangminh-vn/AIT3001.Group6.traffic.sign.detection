import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.video_demo import (
    Cancelled, VideoJob, VideoOptions, download_model, encode_video,
    require_ffmpeg, resolve_device,
)


class VideoDemoTests(unittest.TestCase):
    def test_device_selection_and_missing_ffmpeg(self):
        self.assertEqual(resolve_device("Auto", False), "cpu")
        self.assertEqual(resolve_device("Auto", True), "0")
        self.assertEqual(resolve_device("CPU", True), "cpu")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            resolve_device("CUDA", False)
        with patch("src.video_demo.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "FFmpeg"):
                require_ffmpeg()

    def test_options_validation(self):
        for options in ({"stride": 0}, {"imgsz": 100}, {"confidence": 1.1},
                        {"device": "cuda:9"}, {"line_width": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                VideoOptions(**options)

    def test_download_records_immutable_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "best.pt"
            checkpoint.write_bytes(b"weights")
            artifact = MagicMock()
            artifact.get_entry.return_value.download.return_value = str(checkpoint)
            artifact.qualified_name = "entity/project/run_abc_model:v2"
            artifact.version = "v2"
            artifact.digest = "digest"
            wandb = MagicMock()
            wandb.Api.return_value.artifact.return_value = artifact
            with patch.dict("sys.modules", {"wandb": wandb}):
                self.assertEqual(download_model("wandb://entity/project/run_abc_model:best", temporary), checkpoint)
            wandb.Api.return_value.artifact.assert_called_once_with(
                "entity/project/run_abc_model:best", type="model")
            artifact.get_entry.assert_called_once_with("best.pt")
            identity = json.loads((Path(temporary) / "artifact.json").read_text())
            self.assertEqual(identity["version"], "v2")
            checkpoint.unlink()
            with patch.dict("sys.modules", {"wandb": wandb}), self.assertRaises(FileNotFoundError):
                download_model("entity/project/run_abc_model:best", temporary)

    def fixture(self, directory, count=5, options=None):
        cv2 = MagicMock()
        cv2.CAP_PROP_FPS = 1
        cv2.CAP_PROP_FRAME_COUNT = 2
        capture = cv2.VideoCapture.return_value
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: 30 if prop == 1 else count
        frame = MagicMock()
        frame.shape = (24, 32, 3)
        frame.copy.return_value = frame
        cv2.cvtColor.return_value = frame
        capture.read.side_effect = [(True, frame)] * count + [(False, None)]
        cv2.VideoWriter.return_value.isOpened.return_value = True
        model = MagicMock()
        model.predict.return_value = [SimpleNamespace(plot=MagicMock(return_value=frame))]
        job = VideoJob(model, Path(directory) / "input.mp4", directory,
                       options or VideoOptions(classes=(0,)), "ffmpeg")
        return job, cv2, model

    @staticmethod
    def fake_encode(source, destination, ffmpeg, cancel):
        destination.write_bytes(b"encoded")

    def test_stride_prediction_render_and_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            options = VideoOptions(stride=2, imgsz=960, confidence=0.4,
                                   classes=(1, 2), labels=False, line_width=4)
            job, cv2, model = self.fixture(temporary, options=options)
            with patch.dict("sys.modules", {"cv2": cv2}), \
                 patch("src.video_demo.encode_video", side_effect=self.fake_encode):
                job.start()
                job.thread.join(timeout=5)
            self.assertFalse(job.thread.is_alive())
            state = job.snapshot()
            self.assertEqual(state["status"], "complete", state["error"])
            self.assertEqual(state["processed_frames"], 3)
            self.assertEqual(state["read_frames"], 5)
            self.assertIsNotNone(state["preview"])
            self.assertEqual(cv2.VideoWriter.call_args.args[2], 15)
            self.assertEqual(model.predict.call_args.kwargs["classes"], [1, 2])
            self.assertEqual(model.predict.call_args.kwargs["imgsz"], 960)
            self.assertEqual(model.predict.call_args.kwargs["conf"], 0.4)
            self.assertEqual(model.predict.call_args.kwargs["iou"], 0.75)
            self.assertEqual(model.predict.return_value[0].plot.call_args.kwargs,
                             dict(labels=False, conf=True, line_width=4))
            self.assertTrue(Path(state["output"]).is_file())
            self.assertFalse((Path(temporary) / "result.partial.mp4").exists())
            cv2.VideoCapture.return_value.release.assert_called_once()
            cv2.VideoWriter.return_value.release.assert_called_once()

    def test_empty_class_selection_does_not_run_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            job, cv2, model = self.fixture(temporary, options=VideoOptions(classes=()))
            with patch.dict("sys.modules", {"cv2": cv2}), \
                 patch("src.video_demo.encode_video", side_effect=self.fake_encode):
                job.run()
            self.assertEqual(job.snapshot()["status"], "complete")
            model.predict.assert_not_called()

    def test_worker_errors_and_cancellation_release_resources(self):
        for scenario in ("decode", "empty", "inference", "writer", "encoding", "cancel", "cancel_encoding"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temporary:
                job, cv2, model = self.fixture(temporary, count=0 if scenario == "empty" else 5)
                encoder = self.fake_encode
                if scenario == "decode":
                    cv2.VideoCapture.return_value.isOpened.return_value = False
                elif scenario == "inference":
                    model.predict.side_effect = RuntimeError("inference failed")
                elif scenario == "writer":
                    cv2.VideoWriter.return_value.isOpened.return_value = False
                elif scenario == "encoding":
                    encoder = MagicMock(side_effect=RuntimeError("encode failed"))
                elif scenario == "cancel":
                    def predict(**kwargs):
                        job.stop()
                        return [SimpleNamespace(plot=lambda **kw: MagicMock())]
                    model.predict.side_effect = predict
                elif scenario == "cancel_encoding":
                    def encoder(source, destination, ffmpeg, cancel):
                        destination.write_bytes(b"partial")
                        cancel.set()
                        raise Cancelled()
                with patch.dict("sys.modules", {"cv2": cv2}), \
                     patch("src.video_demo.encode_video", side_effect=encoder):
                    job.run()
                expected = "cancelled" if scenario.startswith("cancel") else "error"
                self.assertEqual(job.snapshot()["status"], expected)
                self.assertIsNone(job.snapshot()["output"])
                self.assertFalse((Path(temporary) / "result.mp4").exists())
                self.assertFalse((Path(temporary) / "result.partial.mp4").exists())
                cv2.VideoCapture.return_value.release.assert_called_once()

    def test_encoder_cancellation_terminates_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            cancel = threading.Event()
            cancel.set()
            process = MagicMock()
            process.poll.return_value = None
            with patch("src.video_demo.subprocess.Popen", return_value=process) as popen:
                with self.assertRaises(Cancelled):
                    encode_video(directory / "input.avi", directory / "out.mp4", "ffmpeg", cancel)
            process.terminate.assert_called_once()
            process.wait.assert_called_once_with(timeout=5)
            self.assertIn("libx264", popen.call_args.args[0])

    def test_encoder_nonzero_exit_reports_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            process = MagicMock(returncode=1)
            process.poll.return_value = 1
            with patch("src.video_demo.subprocess.Popen", return_value=process):
                with self.assertRaisesRegex(RuntimeError, "ffmpeg.log"):
                    encode_video(directory / "input.avi", directory / "out.mp4", "ffmpeg", threading.Event())


if __name__ == "__main__":
    unittest.main()
