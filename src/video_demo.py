"""Local video inference, independent of Streamlit and training datasets."""

import json
import math
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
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


def require_ffmpeg():
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("FFmpeg was not found on PATH. Install FFmpeg and restart the app.")
    return executable


@dataclass(frozen=True)
class VideoOptions:
    confidence: float = 0.25
    imgsz: int = 640
    device: str = "cpu"
    stride: int = 1
    classes: tuple = ()  # Empty means no selected classes, not all classes.
    labels: bool = True
    show_confidence: bool = True
    line_width: int = 2

    def __post_init__(self):
        if not 0.01 <= self.confidence <= 0.99:
            raise ValueError("Confidence must be between 0.01 and 0.99")
        if self.imgsz not in (320, 640, 960, 1280) or self.stride not in (1, 2, 3, 5):
            raise ValueError("Unsupported image size or frame stride")
        if self.device not in ("cpu", "0") or not 1 <= self.line_width <= 5:
            raise ValueError("Invalid device or line width")


class Cancelled(Exception):
    """Cooperative cancellation between inference calls or during encoding."""


def encode_video(source, destination, ffmpeg, cancel):
    """Encode browser-compatible H.264; drain logs to disk, never a blocking pipe."""
    log = destination.parent / "ffmpeg.log"
    with log.open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen([
            ffmpeg, "-y", "-nostdin", "-i", str(source), "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "23", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination),
        ], stdout=subprocess.DEVNULL, stderr=stderr,
            creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0)
        try:
            while process.poll() is None:
                if cancel.wait(0.1):
                    raise Cancelled()
            if cancel.is_set():
                raise Cancelled()
            if process.returncode != 0:
                raise RuntimeError(f"FFmpeg encoding failed. See {log}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


class VideoJob:
    """One worker and one replaceable preview; no Streamlit calls on the worker."""

    def __init__(self, model, source, directory, options, ffmpeg):
        self.model = model
        self.source = Path(source)
        self.directory = Path(directory)
        self.options = options
        self.ffmpeg = ffmpeg
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.state = dict(status="pending", read_frames=0, processed_frames=0,
                          total_frames=0, elapsed=0.0, fps=0.0, preview=None,
                          output=None, error=None)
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

    def run(self):
        capture = writer = None
        raw = self.directory / "annotated.avi"
        partial = self.directory / "result.partial.mp4"
        output = self.directory / "result.mp4"
        started = time.monotonic()
        read = processed = 0
        try:
            import cv2

            self.update(status="running")
            self.directory.mkdir(parents=True, exist_ok=True)
            capture = cv2.VideoCapture(str(self.source))
            if not capture.isOpened():
                raise ValueError("Cannot open video. Upload a readable MP4 file.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("Video has invalid FPS metadata; re-encode it before uploading.")
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            total = max(0, int(count)) if math.isfinite(count) else 0
            self.update(total_frames=total)
            last_preview = -math.inf
            options = self.options
            while True:
                if self.cancel.is_set():
                    raise Cancelled()
                ok, frame = capture.read()
                if not ok:
                    break
                index = read
                read += 1
                if index % options.stride:
                    self.update(read_frames=read)
                    continue
                if options.classes:
                    result = self.model.predict(
                        source=frame, conf=options.confidence, imgsz=options.imgsz,
                        device=options.device, classes=list(options.classes),
                        iou=0.75, max_det=300, verbose=False, save=False,
                    )[0]
                    annotated = result.plot(labels=options.labels,
                                            conf=options.show_confidence,
                                            line_width=options.line_width)
                else:
                    annotated = frame.copy()
                if self.cancel.is_set():
                    raise Cancelled()
                if writer is None:
                    height, width = annotated.shape[:2]
                    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"),
                                             fps / options.stride, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError("Cannot create intermediate video (MJPG encoder unavailable).")
                writer.write(annotated)
                processed += 1
                elapsed = time.monotonic() - started
                values = dict(read_frames=read, processed_frames=processed,
                              elapsed=elapsed, fps=processed / max(elapsed, 0.001))
                if time.monotonic() - last_preview >= 0.1:
                    preview = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    # Bound preview bandwidth independently of saved video resolution.
                    if preview.shape[1] > 960:
                        preview = cv2.resize(preview, (960, max(1, round(preview.shape[0] * 960 / preview.shape[1]))))
                    values["preview"] = preview
                    last_preview = time.monotonic()
                self.update(**values)
            if processed == 0:
                raise ValueError("Video contains no readable frames.")
            if total and read < total - 1:
                raise ValueError("Video decoding stopped before the expected end; re-encode the input.")
            capture.release()
            capture = None
            writer.release()
            writer = None
            self.update(status="encoding")
            encode_video(raw, partial, self.ffmpeg, self.cancel)
            if self.cancel.is_set():
                raise Cancelled()
            if not partial.is_file() or partial.stat().st_size == 0:
                raise RuntimeError("FFmpeg produced no output video.")
            partial.replace(output)
            (self.directory / "settings.json").write_text(
                json.dumps(asdict(options), indent=2), encoding="utf-8")
            self.update(status="complete", output=str(output), elapsed=time.monotonic() - started)
        except Cancelled:
            self.update(status="cancelled")
        except Exception as error:
            self.update(status="error", error=str(error))
        finally:
            if capture is not None:
                capture.release()
            if writer is not None:
                writer.release()
            raw.unlink(missing_ok=True)
            partial.unlink(missing_ok=True)
            if self.snapshot()["status"] != "complete":
                output.unlink(missing_ok=True)
