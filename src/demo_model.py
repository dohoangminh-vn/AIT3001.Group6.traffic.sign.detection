"""Local demo model loading and reusable OpenVINO FP32 exports."""

import hashlib
import importlib
import json
import logging
import os
import shutil
import tempfile
import threading
from pathlib import Path
from uuid import uuid4


_export_lock = threading.Lock()


def _valid_export(directory, identity):
    """Treat missing, empty or unreadable cache files as a cache miss."""
    try:
        return (json.loads((directory / "export.json").read_text(encoding="utf-8-sig")) == identity
                and all((directory / name).is_file() and (directory / name).stat().st_size > 0
                        for name in ("best.xml", "best.bin", "metadata.yaml")))
    except (OSError, ValueError):
        return False


def require_openvino():
    # Keep this local, offline demo from attempting user-profile telemetry writes.
    os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
    try:
        return importlib.import_module("openvino")
    except ImportError as error:
        raise RuntimeError(
            "OpenVINO chưa được cài. Chạy python -m pip install -r requirements-demo.txt "
            "rồi khởi động lại app, hoặc chọn backend PyTorch."
        ) from error


def prepare_openvino(checkpoint, imgsz=640, cache_root="outputs/demo/model/openvino_fp32"):
    """Export once per checkpoint/version/size; publish only a complete bundle."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if imgsz not in (320, 640, 960, 1280):
        raise ValueError("Unsupported image size")
    ov = require_openvino()
    from ultralytics import YOLO, __version__ as ultralytics_version

    with checkpoint.open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    identity = dict(checkpoint_sha256=digest, imgsz=imgsz, precision="FP32", dynamic=True,
                    batch=1, ultralytics=ultralytics_version, openvino=ov.__version__)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    cache_root = Path(cache_root).resolve()
    destination = cache_root / f"{key}_openvino_model"

    with _export_lock:
        if _valid_export(destination, identity):
            return destination
        # Preserve broken/locked bundles. A new generation avoids Windows file
        # locks from another app session and never deletes or moves user files.
        for candidate in sorted(cache_root.glob(f"{key}-rebuild-*_openvino_model")):
            if _valid_export(candidate, identity):
                return candidate
        if destination.exists():
            logging.getLogger(__name__).warning("Rebuilding invalid OpenVINO cache: %s", destination)
            destination = cache_root / f"{key}-rebuild-{uuid4().hex}_openvino_model"

        cache_root.mkdir(parents=True, exist_ok=True)
        # The exporter derives its output path from best.pt. Stage a local copy so
        # the original checkpoint and neighboring artifacts remain untouched.
        with tempfile.TemporaryDirectory(prefix=".export-", dir=cache_root) as temporary:
            staged_checkpoint = Path(temporary) / "best.pt"
            shutil.copyfile(checkpoint, staged_checkpoint)
            exported = Path(YOLO(str(staged_checkpoint)).export(
                format="openvino", quantize=32, imgsz=imgsz, batch=1,
                dynamic=True, device="cpu", nms=False))
            if not all((exported / name).is_file() and (exported / name).stat().st_size
                       for name in ("best.xml", "best.bin", "metadata.yaml")):
                raise RuntimeError("OpenVINO export did not produce a complete model bundle")
            (exported / "export.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
            try:
                exported.replace(destination)
            except OSError:
                # Another process can finish the same export while we build it.
                # Reuse a complete winner, otherwise publish a unique generation.
                if _valid_export(destination, identity):
                    return destination
                if not destination.exists():
                    raise
                destination = cache_root / f"{key}-rebuild-{uuid4().hex}_openvino_model"
                exported.replace(destination)
    return destination


def load_demo_model(checkpoint, backend="pytorch", imgsz=640):
    from ultralytics import YOLO

    if backend == "pytorch":
        return YOLO(str(checkpoint))
    if backend != "openvino":
        raise ValueError(f"Unknown inference backend: {backend}")
    exported = prepare_openvino(checkpoint, imgsz)
    model = YOLO(str(exported), task="detect")
    # Compile for the explicit CPU before .names can initialize the backend with
    # AUTO (which might otherwise choose an integrated GPU on some machines).
    model.overrides.update(device="intel:cpu", imgsz=imgsz, quantize=32)
    # Initialize the predictor once. Accessing .names on an exported model before
    # predict() otherwise compiles a throwaway backend on every full UI rerun.
    import numpy as np

    model.predict(source=np.zeros((imgsz, imgsz, 3), dtype=np.uint8), imgsz=imgsz,
                  device="intel:cpu", quantize=32, verbose=False, save=False)
    return model
