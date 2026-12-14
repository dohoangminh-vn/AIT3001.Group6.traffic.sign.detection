import json
import io
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src.video_demo import (VideoJob, VideoOptions, download_model,
                            encode_preview, idle_preview, make_preview, resolve_device)


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeCapture:
    def __init__(self, count, fps=30, readable=None):
        self.count, self.fps = count, fps
        self.readable = count if readable is None else readable
        self.index = 0
        self.released = False
        self.opened = True

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return self.fps if prop == cv2.CAP_PROP_FPS else self.count

    def read(self):
        if self.index >= self.readable:
            return False, None
        frame = np.full((24, 32, 3), self.index % 256, dtype=np.uint8)
        self.index += 1
        return True, frame

    def grab(self):
        if self.index >= self.readable:
            return False
        self.index += 1
        return True

    def release(self):
        self.released = True


class VideoDemoTests(unittest.TestCase):
    def test_device_selection_and_options(self):
        self.assertEqual(resolve_device("Auto", False), "cpu")
        self.assertEqual(resolve_device("Auto", True), "0")
        self.assertEqual(resolve_device("CPU", True), "cpu")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            resolve_device("CUDA", False)
        for options in ({"imgsz": 100}, {"confidence": 1.1}, {"device": "cuda:9"}, {"line_width": 0},
                        {"skip_frames": -1}, {"skip_frames": 30}, {"skip_frames": 1.5},
                        {"skip_frames": True}, {"backend": "invalid"},
                        {"detect_frames": 0}, {"detect_frames": 31},
                        {"detect_frames": True}, {"detect_frames": 1.5},
                        {"backend": "openvino", "device": "0"}):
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
            wandb.Api.return_value.artifact.assert_called_once_with("entity/project/run_abc_model:best", type="model")
            artifact.get_entry.assert_called_once_with("best.pt")
            self.assertEqual(json.loads((Path(temporary) / "artifact.json").read_text())["version"], "v2")
            checkpoint.unlink()
            with patch.dict("sys.modules", {"wandb": wandb}), self.assertRaises(FileNotFoundError):
                download_model("entity/project/run_abc_model:best", temporary)

    def run_job(self, directory, *, count=60, fps=30, inference=0.005, options=None,
                configure=None, cancel_on_wait=False):
        clock = FakeClock()
        capture = FakeCapture(count, fps)
        model = MagicMock()
        job = VideoJob(model, Path(directory) / "input.mp4", directory,
                       options or VideoOptions(classes=(0,)))
        indices, snapshots = [], []
        job.published_indices = []

        def predict(**kwargs):
            indices.append(int(kwargs["source"][0, 0, 0]))
            snapshots.append(job.snapshot())
            clock.advance(inference)
            return [SimpleNamespace(plot=lambda **kw: kw["img"].copy())]

        def preview(frame, fps):
            job.published_indices.append(int(frame[0, 0, 0]))
            return make_preview(frame, fps)

        def wait(delay):
            if cancel_on_wait:
                job.stop()
            clock.advance(delay)
            return job.cancel.is_set()

        model.predict.side_effect = predict
        if configure:
            configure(job, capture, model, clock)
        with patch("cv2.VideoCapture", return_value=capture), \
             patch("src.video_demo.make_preview", side_effect=preview), \
             patch("src.video_demo.time.monotonic", side_effect=clock.monotonic), \
             patch.object(job.cancel, "wait", side_effect=wait):
            job.run()
        return job, capture, model, indices, snapshots

    def test_fast_inference_is_paced_and_preview_arrives_before_eof(self):
        with tempfile.TemporaryDirectory() as temporary:
            job, capture, model, indices, snapshots = self.run_job(temporary)
            state = job.snapshot()
            self.assertEqual(state["status"], "complete", state["error"])
            self.assertEqual(indices, list(range(60)))
            self.assertIsNotNone(snapshots[1]["preview"])
            self.assertLess(snapshots[1]["read_frames"], 60)
            self.assertEqual(snapshots[1]["status"], "running")
            self.assertAlmostEqual(state["elapsed"], 2.0, places=2)
            self.assertAlmostEqual(state["fps"], 30, delta=1)
            self.assertAlmostEqual(state["inference_ms"], 5, places=2)
            self.assertEqual(state["dropped_frames"], 0)
            self.assertTrue(capture.released)
            self.assertEqual(sorted(p.name for p in Path(temporary).iterdir()), ["settings.json"])
            self.assertFalse(model.predict.call_args.kwargs["save"])

    def test_no_skip_detects_every_frame_even_when_model_is_slow(self):
        with tempfile.TemporaryDirectory() as temporary:
            job, _, _, indices, _ = self.run_job(temporary, inference=0.12)
            state = job.snapshot()
            self.assertEqual(state["status"], "complete", state["error"])
            self.assertEqual(state["dropped_frames"], 0)
            self.assertEqual(state["processed_frames"], 60)
            self.assertEqual(indices, list(range(60)))
            self.assertEqual(state["displayed_frames"], 60)
            self.assertEqual(job.published_indices, list(range(60)))
            self.assertGreater(state["elapsed"], 7)
            self.assertAlmostEqual(state["fps"], 1 / 0.12, delta=1)
            self.assertEqual(state["read_frames"], 60)
            self.assertEqual(state["position"], 2.0)

    def test_high_source_fps_slows_playback_without_dropping_selected_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            job, _, _, indices, _ = self.run_job(temporary, count=120, fps=120)
            state = job.snapshot()
            self.assertEqual(state["status"], "complete")
            self.assertEqual(state["displayed_frames"], 120)
            self.assertEqual(state["dropped_frames"], 0)
            self.assertEqual(indices, list(range(120)))
            self.assertAlmostEqual(state["elapsed"], 4.0, delta=0.08)

    def test_skip_only_samples_detection_and_always_displays_every_frame(self):
        for skip in (0, 1, 2, 4, 9, 29):
            for inference in (0.005, 0.4):
                with self.subTest(skip=skip, inference=inference), tempfile.TemporaryDirectory() as temporary:
                    options = VideoOptions(classes=(0,), skip_frames=skip)
                    job, capture, _, indices, _ = self.run_job(
                        temporary, count=11, inference=inference, options=options)
                    state = job.snapshot()
                    self.assertEqual(state["status"], "complete", state["error"])
                    self.assertEqual(indices, list(range(0, 11, skip + 1)))
                    self.assertTrue(all(index % (skip + 1) == 0 for index in indices))
                    self.assertEqual(job.published_indices, list(range(11)))
                    self.assertEqual(state["displayed_frames"], 11)
                    self.assertEqual(state["preview_seq"], 11)
                    self.assertEqual(state["read_frames"], 11)
                    self.assertEqual(state["dropped_frames"], 0)
                    self.assertEqual(state["skipped_detections"], 11 - state["processed_frames"])
                    self.assertAlmostEqual(state["position"], 11 / 30)
                    self.assertTrue(capture.released)
                    settings = json.loads((Path(temporary) / "settings.json").read_text())
                    self.assertEqual(settings["skip_frames"], skip)

    def test_detect_and_skip_blocks_preserve_matching_frames_and_partial_cycles(self):
        for detect, skip, count in ((3, 3, 14), (2, 4, 11), (1, 3, 10), (3, 0, 8)):
            for inference in (0.005, 0.12):
                drawn = []
                def configure(job, capture, model, clock):
                    original = model.predict.side_effect
                    def predict(**kwargs):
                        index = int(kwargs["source"][0, 0, 0])
                        result = original(**kwargs)
                        def plot(img, **settings):
                            self.assertEqual(int(img[0, 0, 0]), index)
                            drawn.append(index)
                            return img.copy()
                        result[0].plot = plot
                        return result
                    model.predict.side_effect = predict
                with self.subTest(detect=detect, skip=skip, inference=inference), tempfile.TemporaryDirectory() as directory:
                    job, _, _, indices, _ = self.run_job(directory, count=count, inference=inference,
                        configure=configure, options=VideoOptions(classes=(0,), detect_frames=detect, skip_frames=skip))
                    expected = [i for i in range(count) if i % (detect + skip) < detect]
                    self.assertEqual(indices, expected)
                    self.assertEqual(drawn, expected)
                    self.assertEqual(job.published_indices, list(range(count)))
                    self.assertEqual(job.snapshot()["processed_frames"], len(expected))
                    self.assertEqual(job.snapshot()["skipped_detections"], count - len(expected))
                    self.assertEqual(job.snapshot()["status"], "complete")
                    settings = json.loads((Path(directory) / "settings.json").read_text())
                    self.assertEqual(settings["detect_frames"], detect)
                    self.assertEqual(settings["skip_frames"], skip)

    def test_startup_latency_does_not_skip_start_of_video(self):
        def configure(job, capture, model, clock):
            original = model.predict.side_effect
            def predict(**kwargs):
                if model.predict.call_count == 1:
                    clock.advance(10)
                return original(**kwargs)
            model.predict.side_effect = predict
        with tempfile.TemporaryDirectory() as temporary:
            job, _, _, indices, _ = self.run_job(temporary, configure=configure)
            self.assertEqual(indices[:3], [0, 1, 2])
            self.assertAlmostEqual(job.snapshot()["elapsed"], 2, places=2)

    def test_render_options_and_empty_classes(self):
        with tempfile.TemporaryDirectory() as temporary:
            options = VideoOptions(imgsz=960, confidence=0.4, classes=(1, 2), labels=False, line_width=4)
            job, _, model, _, _ = self.run_job(temporary, count=3, options=options)
            self.assertEqual(job.snapshot()["status"], "complete")
            kwargs = model.predict.call_args.kwargs
            self.assertEqual((kwargs["classes"], kwargs["imgsz"], kwargs["conf"]), ([1, 2], 960, 0.4))
            self.assertEqual((kwargs["iou"], kwargs["max_det"]), (0.75, 300))
        with tempfile.TemporaryDirectory() as temporary:
            job, _, model, _, _ = self.run_job(temporary, count=3, options=VideoOptions(classes=()))
            self.assertEqual(job.snapshot()["status"], "complete")
            self.assertAlmostEqual(job.snapshot()["fps"], 30, delta=1)
            self.assertEqual(job.snapshot()["inference_ms"], 0)
            model.predict.assert_not_called()

    def test_video_fps_counts_skipped_frames_and_increases_with_skip(self):
        measured = []
        for skip in (0, 4):
            with tempfile.TemporaryDirectory() as temporary:
                job, _, model, _, _ = self.run_job(temporary, count=60, inference=0.12,
                    options=VideoOptions(classes=(0,), skip_frames=skip))
                state = job.snapshot()
                self.assertEqual(state["displayed_frames"], 60)
                self.assertEqual(state["status"], "complete")
                measured.append(state["fps"])
                self.assertEqual(model.predict.call_count, len(range(0, 60, skip + 1)))
        self.assertGreater(measured[1], measured[0] * 1.5)

    def test_video_fps_includes_jpeg_encoding_time(self):
        with tempfile.TemporaryDirectory() as temporary:
            # Emulate slow preview encoding without spending real wall time.
            clocks = []
            def remember(job, capture, model, clock):
                clocks.append(clock)
            def encode(preview):
                clocks[0].advance(0.1)
                return b"jpeg"
            with patch("src.video_demo.encode_preview", side_effect=encode):
                job, _, _, _, _ = self.run_job(temporary, count=30, configure=remember,
                                              options=VideoOptions(classes=()))
            self.assertAlmostEqual(job.snapshot()["fps"], 10, delta=1)

    def test_openvino_worker_uses_explicit_fp32_cpu_and_keeps_manual_skip(self):
        torch = SimpleNamespace(get_num_threads=lambda: 8, set_num_threads=MagicMock())
        with tempfile.TemporaryDirectory() as temporary, patch.dict("sys.modules", {"torch": torch}):
            job, _, model, indices, _ = self.run_job(
                temporary, count=11, options=VideoOptions(classes=(0,), backend="openvino", skip_frames=2))
            self.assertEqual(job.snapshot()["status"], "complete")
            self.assertEqual(indices, [0, 3, 6, 9])
            self.assertEqual(model.predict.call_args.kwargs["device"], "intel:cpu")
            self.assertEqual(model.predict.call_args.kwargs["quantize"], 32)
            torch.set_num_threads.assert_called_once_with(2)

    def test_int8_worker_uses_artifact_precision_and_can_cancel(self):
        torch = SimpleNamespace(get_num_threads=lambda: 8, set_num_threads=MagicMock())
        with tempfile.TemporaryDirectory() as temporary, patch.dict("sys.modules", {"torch": torch}):
            options = VideoOptions(classes=(0,), backend="openvino_int8", skip_frames=4)
            job, _, model, indices, _ = self.run_job(temporary, count=11, options=options)
            self.assertEqual(job.snapshot()["status"], "complete")
            self.assertEqual(indices, [0, 5, 10])
            self.assertEqual(model.predict.call_args.kwargs["device"], "intel:cpu")
            self.assertEqual(model.predict.call_args.kwargs["quantize"], 32)
            job, capture, model, _, _ = self.run_job(temporary, count=11, options=options, cancel_on_wait=True)
            self.assertEqual(job.snapshot()["status"], "cancelled")
            self.assertEqual(model.predict.call_count, 1)
            self.assertTrue(capture.released)
        with self.assertRaises(ValueError):
            VideoOptions(backend="openvino_int8", device="0")

    def test_errors_and_cancellation_release_capture(self):
        for scenario in ("open", "empty", "metadata", "truncated", "inference", "cancel_predict", "cancel_wait"):
            def configure(job, capture, model, clock):
                if scenario == "open":
                    capture.opened = False
                elif scenario == "empty":
                    capture.readable = 0
                elif scenario == "metadata":
                    capture.fps = float("nan")
                elif scenario == "truncated":
                    capture.readable = 3
                elif scenario == "inference":
                    model.predict.side_effect = RuntimeError("inference failed")
                elif scenario == "cancel_predict":
                    original = model.predict.side_effect
                    def predict(**kwargs):
                        job.stop()
                        return original(**kwargs)
                    model.predict.side_effect = predict
                elif scenario == "cancel_wait":
                    original = job.update
                    def update(**kwargs):
                        original(**kwargs)
                        if "preview" in kwargs:
                            job.stop()
                    job.update = update
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temporary:
                job, capture, _, _, _ = self.run_job(temporary, configure=configure)
                self.assertEqual(job.snapshot()["status"], "cancelled" if scenario.startswith("cancel") else "error")
                self.assertTrue(capture.released)

    def test_unknown_frame_count_can_play_to_eof(self):
        def configure(job, capture, model, clock):
            capture.count = 0
        for skip in (0, 2, 29):
            with self.subTest(skip=skip), tempfile.TemporaryDirectory() as temporary:
                job, _, _, indices, _ = self.run_job(
                    temporary, count=10, configure=configure,
                    options=VideoOptions(classes=(0,), skip_frames=skip))
                self.assertEqual(job.snapshot()["status"], "complete")
                self.assertEqual(job.snapshot()["read_frames"], 10)
                self.assertEqual(indices, list(range(0, 10, skip + 1)))

    def test_stop_interrupts_pacing_without_another_prediction(self):
        with tempfile.TemporaryDirectory() as temporary:
            job, capture, model, _, _ = self.run_job(temporary, cancel_on_wait=True)
            self.assertEqual(job.snapshot()["status"], "cancelled")
            self.assertEqual(model.predict.call_count, 1)
            self.assertTrue(capture.released)

    def test_preview_preserves_aspect_ratio_centering_and_box_coordinates(self):
        for height, width in ((720, 1280), (1280, 720), (600, 600)):
            with self.subTest(shape=(height, width)):
                frame = np.full((height, width, 3), (20, 70, 140), dtype=np.uint8)
                cv2.rectangle(frame, (width // 4, height // 4), (width * 3 // 4, height * 3 // 4),
                              (0, 255, 0), max(4, width // 100))
                preview = make_preview(frame)
                self.assertEqual(preview.shape, (540, 960, 3))
                scale = min(960 / width, 540 / height)
                w, h = round(width * scale), round(height * scale)
                x, y = (960 - w) // 2, (540 - h) // 2
                np.testing.assert_array_equal(preview[y + h // 2, x + w // 2], [140, 70, 20])
                edge = preview[y + round(height / 4 * scale), x + w // 2]
                self.assertGreater(edge[1], 200)
                if x:
                    np.testing.assert_array_equal(preview[270, x - 1], [16, 20, 23])
                if y:
                    np.testing.assert_array_equal(preview[y - 1, 480], [16, 20, 23])

    def test_jpeg_preview_preserves_geometry_colors_and_boxes(self):
        from PIL import Image

        for height, width in ((720, 1280), (1280, 720), (600, 600)):
            with self.subTest(shape=(height, width)):
                frame = np.full((height, width, 3), (20, 70, 140), dtype=np.uint8)
                cv2.rectangle(frame, (width // 4, height // 4), (width * 3 // 4, height * 3 // 4),
                              (0, 255, 0), max(4, width // 100))
                rgb = make_preview(frame)
                encoded = encode_preview(rgb)
                self.assertIsInstance(encoded, bytes)
                image = Image.open(io.BytesIO(encoded))
                self.assertEqual((image.format, image.mode, image.size), ("JPEG", "RGB", (960, 540)))
                decoded = np.array(image)
                np.testing.assert_allclose(decoded[270, 480], [140, 70, 20], atol=2)
                scale = min(960 / width, 540 / height)
                y = (540 - round(height * scale)) // 2
                edge = decoded[y + round(height / 4 * scale), 480]
                self.assertGreater(edge[1], 180)

    def test_worker_encodes_once_per_published_frame_and_snapshots_share_bytes(self):
        with tempfile.TemporaryDirectory() as temporary, \
             patch("src.video_demo.encode_preview", wraps=encode_preview) as encode:
            job, _, _, _, snapshots = self.run_job(
                temporary, count=11, options=VideoOptions(classes=(0,), skip_frames=2))
            state = job.snapshot()
            self.assertEqual(state["status"], "complete", state["error"])
            self.assertEqual(encode.call_count, 11)
            self.assertEqual(state["preview_seq"], state["displayed_frames"])
            self.assertIsInstance(state["preview"], bytes)
            self.assertIs(job.snapshot()["preview"], state["preview"])
            for snapshot in snapshots:
                self.assertEqual(snapshot["preview_seq"], snapshot["displayed_frames"])
                if snapshot["preview_seq"]:
                    self.assertIsInstance(snapshot["preview"], bytes)

    def test_idle_preview_bytes_are_cached(self):
        self.assertIs(idle_preview(), idle_preview())

    def test_skipped_frames_never_draw_cached_boxes(self):
        drawn = []

        def configure(job, capture, model, clock):
            original = model.predict.side_effect
            def predict(**kwargs):
                output = original(**kwargs)
                has_boxes = int(kwargs["source"][0, 0, 0]) == 0
                def plot(img, **settings):
                    drawn.append((int(img[0, 0, 0]), has_boxes))
                    return img.copy()
                output[0].plot = plot
                return output
            model.predict.side_effect = predict

        with tempfile.TemporaryDirectory() as temporary:
            job, _, _, _, _ = self.run_job(temporary, count=6, configure=configure,
                                          options=VideoOptions(classes=(0,), skip_frames=2))
            self.assertEqual(job.snapshot()["status"], "complete")
            self.assertEqual(drawn, [(0, True), (3, False)])

    def test_boxes_wait_for_the_matching_frame_and_never_leak_to_skipped_frames(self):
        entered, release = threading.Event(), threading.Event()
        capture = FakeCapture(10, fps=20)
        drawn = []
        model = MagicMock()
        def predict(**kwargs):
            index = int(kwargs["source"][0, 0, 0])
            if index == 3:
                entered.set()
                if not release.wait(4):
                    raise RuntimeError("Detection was not released")
            def plot(img, **settings):
                self.assertEqual(int(img[0, 0, 0]), index)
                drawn.append(index)
                return img.copy()
            return [SimpleNamespace(plot=plot)]
        model.predict.side_effect = predict
        with tempfile.TemporaryDirectory() as temporary, patch("cv2.VideoCapture", return_value=capture):
            job = VideoJob(model, "clip.mp4", temporary, VideoOptions(classes=(0,), skip_frames=2))
            try:
                job.start()
                self.assertTrue(entered.wait(2))
                self.assertEqual(job.snapshot()["displayed_frames"], 3)
                self.assertEqual(drawn, [0])
            finally:
                release.set()
                job.thread.join(3)
            self.assertFalse(job.thread.is_alive())
            self.assertEqual(job.snapshot()["status"], "complete", job.snapshot()["error"])
            self.assertEqual(drawn, [0, 3, 6, 9])
            self.assertEqual(job.snapshot()["displayed_frames"], 10)
            self.assertEqual(job.snapshot()["skipped_detections"], 6)
            self.assertEqual(job.snapshot()["dropped_frames"], 0)
            self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
