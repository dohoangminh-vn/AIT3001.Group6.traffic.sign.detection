"""Local video inference, independent of Streamlit and training datasets."""

import io
import json
import math
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path


def download_model(reference, destination):
    """Download the exact model version and record its identity beside best.pt."""
    import wandb

    reference = reference.removeprefix("wandb://")
    if reference.count("/") != 2 or ":" not in reference.rsplit("/", 1)[-1]:
        raise ValueError("Use entity/project/artifact:alias_or_version")
    artifact = wandb.Api().artifact(reference, type="model")
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    # Download only weights; inference does not need training data or split context.
    downloaded = Path(artifact.get_entry("best.pt").download(root=str(destination)))
    if not downloaded.is_file() or downloaded.stat().st_size == 0:
        raise FileNotFoundError("Artifact did not provide a nonempty best.pt")
    (destination / "artifact.json").write_text(json.dumps({
        "requested": reference, "resolved": artifact.qualified_name,
        "version": artifact.version, "digest": artifact.digest,
    }, indent=2), encoding="utf-8")
    return downloaded


def resolve_device(requested, cuda_available):
    if requested == "Auto":
        return "0" if cuda_available else "cpu"
    if requested == "CPU":
        return "cpu"
    if requested == "CUDA" and cuda_available:
        return "0"
    raise ValueError("CUDA is unavailable; select Auto or CPU")


@dataclass(frozen=True)
class VideoOptions:
    confidence: float = 0.25
    imgsz: int = 1280
    device: str = "cpu"
    classes: tuple = ()  # Empty means no selected classes, not all classes.
    labels: bool = True
    show_confidence: bool = True
    line_width: int = 2
    skip_frames: int = 0
    backend: str = "pytorch"

    def __post_init__(self):
        if not 0.01 <= self.confidence <= 0.99:
            raise ValueError("Confidence must be between 0.01 and 0.99")
        if self.imgsz not in (320, 640, 960, 1280):
            raise ValueError("Unsupported image size")
        if self.device not in ("cpu", "0") or not 1 <= self.line_width <= 5:
            raise ValueError("Invalid device or line width")
        if type(self.skip_frames) is not int or not 0 <= self.skip_frames <= 29:
            raise ValueError("Skip frames must be an integer between 0 and 29")
        if self.backend not in ("pytorch", "openvino", "openvino_int8"):
            raise ValueError("Unsupported inference backend")
        if self.backend.startswith("openvino") and self.device != "cpu":
            raise ValueError("OpenVINO demo runs on CPU")


class Cancelled(Exception):
    """Cooperative cancellation between inference calls or while pacing playback."""


def make_preview(frame, fps=None):
    """Fit the complete annotated BGR image into a centered 960x540 RGB stage."""
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    scale = min(960 / width, 540 / height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.full((540, 960, 3), (23, 20, 16), dtype=np.uint8)
    x, y = (960 - size[0]) // 2, (540 - size[1]) // 2
    canvas[y:y + size[1], x:x + size[0]] = resized
    if fps is not None:
        cv2.rectangle(canvas, (16, 16), (234, 55), (23, 20, 16), -1)
        cv2.putText(canvas, f"DETECTION  {fps:4.1f} FPS", (28, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 245, 110), 1, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def encode_preview(preview):
    """Encode an RGB preview once, matching Streamlit's JPEG quality of 100."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(preview).save(buffer, format="JPEG", quality=100)
    return buffer.getvalue()


@lru_cache(maxsize=1)
def idle_preview():
    """Share immutable placeholder bytes across sessions and full app reruns."""
    import numpy as np

    return encode_preview(np.full((540, 960, 3), (16, 20, 23), dtype=np.uint8))


@dataclass
class PreviewRefresh:
    """Per-app-render bookkeeping; no image work when a timer sees an old frame."""

    preview_seq: int = 0
    last_stats_at: float = -math.inf
    last_status: tuple | None = None

    def changes(self, state, *, alive, cancelling, now):
        image_changed = (state is not None and state["preview"] is not None
                         and state["preview_seq"] != self.preview_seq)
        if image_changed:
            self.preview_seq = state["preview_seq"]
        status = ((state["status"], alive, cancelling, state["preview"] is not None, state["error"])
                  if state else ("idle",))
        stats_changed = status != self.last_status or now - self.last_stats_at >= 0.25
        if stats_changed:
            self.last_stats_at = now
            self.last_status = status
        return image_changed, stats_changed


class DetectionWorker:
    """One inference in flight and one replaceable pending frame; playback never waits."""

    def __init__(self, predict, options, result, inference_ms):
        self.predict = predict
        self.options = options
        self.condition = threading.Condition()
        self.pending = None
        self.stopping = False
        self.result = result
        self.inference_ms = inference_ms
        self.processed = 1  # The initial prediction completed before playback.
        self.completions = deque()
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self.thread.start()

    def submit(self, frame):
        with self.condition:
            if not self.stopping:
                self.pending = frame.copy()
                self.condition.notify()

    def snapshot(self, now):
        with self.condition:
            if self.error is not None:
                raise RuntimeError(str(self.error)) from self.error
            while self.completions and self.completions[0] <= now - 1.0:
                self.completions.popleft()
            return self.result, self.processed, self.inference_ms, len(self.completions)

    def close(self):
        with self.condition:
            self.stopping = True
            self.pending = None
            self.condition.notify_all()
        self.thread.join()

    def run(self):
        try:
            if self.options.backend.startswith("openvino"):
                import torch
                torch.set_num_threads(min(2, torch.get_num_threads()))
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopping or self.pending is not None)
                    if self.stopping:
                        return
                    frame, self.pending = self.pending, None
                result, inference_ms = self.predict(frame)
                with self.condition:
                    if self.stopping:
                        return
                    self.result = result
                    self.inference_ms = inference_ms
                    self.processed += 1
                    self.completions.append(time.monotonic())
                    self.condition.notify_all()
        except Exception as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()


class VideoJob:
    """Independent playback and detection, with a single replaceable preview."""

    def __init__(self, model, source, directory, options):
        self.model = model
        self.source = Path(source)
        self.directory = Path(directory)
        self.options = options
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.state = dict(status="pending", read_frames=0, processed_frames=0,
                          displayed_frames=0, skipped_detections=0,
                          total_frames=0, elapsed=0.0, fps=0.0, preview=None, preview_seq=0,
                          source_fps=0.0, position=0.0, duration=0.0,
                          dropped_frames=0, inference_ms=0.0, error=None)
        self.thread = threading.Thread(target=self.run, daemon=True)

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def snapshot(self):
        with self.lock:
            return self.state.copy()

    def start(self):
        self.thread.start()

    def stop(self):
        self.cancel.set()

    def predict_frame(self, frame):
        options = self.options
        started = time.monotonic()
        result = self.model.predict(
            source=frame, conf=options.confidence, imgsz=options.imgsz,
            device="intel:cpu" if options.backend.startswith("openvino") else options.device,
            classes=list(options.classes), quantize=32,
            iou=0.75, max_det=300, verbose=False, save=False,
        )[0]
        return result, (time.monotonic() - started) * 1000

    def run(self):
        capture = None
        detector = None
        started = None
        read = displayed = processed = 0
        try:
            import cv2

            if self.options.backend.startswith("openvino"):
                import torch

                # Match Ultralytics' OpenVINO setup on this worker thread too:
                # PyTorch only handles pre/postprocessing; idle OpenMP threads
                # must not compete with OpenVINO's inference threads.
                torch.set_num_threads(min(2, torch.get_num_threads()))
            self.update(status="running")
            self.directory.mkdir(parents=True, exist_ok=True)
            (self.directory / "settings.json").write_text(
                json.dumps(asdict(self.options), indent=2), encoding="utf-8")
            capture = cv2.VideoCapture(str(self.source))
            if not capture.isOpened():
                raise ValueError("Cannot open video. Upload a readable MP4 file.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("Video has invalid FPS metadata; re-encode it before uploading.")
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            total = max(0, int(count)) if math.isfinite(count) else 0
            self.update(total_frames=total, source_fps=fps, duration=total / fps)
            last_frame_started = None
            options = self.options
            stride = options.skip_frames + 1
            result = None
            inference_ms = 0.0
            while True:
                if self.cancel.is_set():
                    raise Cancelled()
                if started is not None:
                    # Every source frame is decoded and published. Detection runs
                    # independently; only decode/render cost can slow playback.
                    deadline = last_frame_started + max(1 / fps, 1 / 30)
                    if self.cancel.wait(max(0.0, deadline - time.monotonic())):
                        raise Cancelled()
                if self.cancel.is_set():
                    raise Cancelled()
                ok, frame = capture.read()
                if not ok:
                    break
                if self.cancel.is_set():
                    raise Cancelled()
                index = read
                read += 1
                frame_started = time.monotonic()
                if options.classes:
                    if detector is None:
                        result, inference_ms = self.predict_frame(frame)
                        if self.cancel.is_set():
                            raise Cancelled()
                        detector = DetectionWorker(self.predict_frame, options, result, inference_ms)
                        detector.start()
                    elif index % stride == 0:
                        detector.submit(frame)
                    result, processed, inference_ms, completions = detector.snapshot(time.monotonic())
                    # Draw cached boxes on the CURRENT frame, never the detector's
                    # older orig_img. A fresh empty result also clears old boxes.
                    annotated = result.plot(img=frame.copy(), labels=options.labels,
                                            conf=options.show_confidence,
                                            line_width=options.line_width)
                else:
                    annotated = frame.copy()
                if self.cancel.is_set():
                    raise Cancelled()
                displayed += 1
                now = time.monotonic()
                # First inference also warms up the model. Anchor playback afterwards
                # so startup latency does not skip the beginning of a short clip.
                if started is None:
                    started = now
                elapsed = now - started
                detection_fps = completions / max(0.001, min(elapsed, 1.0)) if options.classes else 0.0
                preview = encode_preview(make_preview(annotated, detection_fps))
                self.update(read_frames=read, processed_frames=processed,
                            displayed_frames=displayed, skipped_detections=displayed - processed,
                            dropped_frames=0, position=index / fps,
                            elapsed=elapsed, fps=detection_fps, inference_ms=inference_ms,
                            preview=preview, preview_seq=displayed)
                last_frame_started = now if displayed == 1 else frame_started
            if displayed == 0:
                raise ValueError("Video contains no readable frames.")
            if total and read < total - 1:
                raise ValueError("Video decoding stopped before the expected end; re-encode the input.")
            if self.cancel.is_set():
                raise Cancelled()
            if detector is not None:
                detector.close()
                # Surface background failures that arrived while the final frame rendered.
                detector.snapshot(time.monotonic())
                detector = None
            if self.cancel.is_set():
                raise Cancelled()
            self.update(status="complete", read_frames=read, dropped_frames=0,
                        position=read / fps,
                        elapsed=time.monotonic() - started)
        except Cancelled:
            self.update(status="cancelled")
        except Exception as error:
            self.update(status="error", error=str(error))
        finally:
            if detector is not None:
                detector.close()
            if capture is not None:
                capture.release()
