"""Local demo model loading and reusable OpenVINO FP32/INT8 exports."""

import hashlib
import importlib
import json
import logging
import os
import random
import shutil
import tempfile
import threading
from collections import Counter
from pathlib import Path
from uuid import uuid4


_export_lock = threading.Lock()


def _configure_environment():
    os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".cache/ultralytics").resolve()))


def _valid_export(directory, identity):
    """Treat missing, empty or unreadable cache files as a cache miss."""
    try:
        return (json.loads((directory / "export.json").read_text(encoding="utf-8-sig")) == identity
                and all((directory / name).is_file() and (directory / name).stat().st_size > 0
                        for name in ("best.xml", "best.bin", "metadata.yaml")))
    except (OSError, ValueError):
        return False


def _publish_export(exported, destination, identity):
    """Publish new files with the cache parent's permissions, not temp-directory ACLs."""
    # Python's private TemporaryDirectory ACL on Windows must not escape into
    # the reusable cache. Rename preserves ACLs; copying into a normal sibling
    # first lets both the directory and files inherit the project's access rules.
    publication = destination.parent / f".publish-{uuid4().hex}_openvino_model"
    publication.mkdir()
    try:
        for entry in exported.iterdir():
            if not entry.is_file():
                raise RuntimeError(f"Unexpected subdirectory in OpenVINO bundle: {entry.name}")
            shutil.copyfile(entry, publication / entry.name)
        try:
            publication.replace(destination)
        except OSError:
            # Another process can finish the same export while we build it.
            if _valid_export(destination, identity):
                return destination
            if not destination.exists():
                raise
            destination = destination.parent / f"{destination.name.removesuffix('_openvino_model')}-rebuild-{uuid4().hex}_openvino_model"
            publication.replace(destination)
        return destination
    finally:
        # This is a generated, flat sibling directory; never recurse into paths
        # returned by an exporter or remove an existing published cache entry.
        if publication.exists():
            for entry in publication.iterdir():
                entry.unlink()
            publication.rmdir()


def require_openvino():
    # Keep this local, offline demo from attempting user-profile telemetry writes.
    _configure_environment()
    try:
        return importlib.import_module("openvino")
    except ImportError as error:
        raise RuntimeError(
            "OpenVINO chưa được cài. Chạy python -m pip install -r requirements-demo.txt "
            "rồi khởi động lại app, hoặc chọn backend PyTorch."
        ) from error


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def calibration_selection(data, count=300, seed=42):
    """Freeze a training-only sample without touching the prepared dataset."""
    import yaml

    if type(count) is not int or count < 1:
        raise ValueError("calibration-count must be a positive integer")
    data = Path(data).expanduser().resolve()
    config = yaml.safe_load(data.read_text(encoding="utf-8-sig"))
    root = Path(config.get("path") or data.parent)
    if not root.is_absolute():
        root = (data.parent / root).resolve()
    train = Path(config["train"])
    train = train if train.is_absolute() else root / train
    if not train.is_dir():
        raise ValueError("Calibration expects a prepared training image directory")
    images = sorted((p for p in train.iterdir() if p.is_file() and
                     p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}),
                    key=lambda p: p.name.casefold())
    if len(images) < count:
        raise ValueError(f"Need {count} training calibration images, found {len(images)}")
    chosen = sorted(random.Random(seed).sample(images, count), key=lambda p: p.name.casefold())
    labels = root / "labels" / "train"
    histogram, entries = Counter(), []
    for path in chosen:
        label = labels / f"{path.stem}.txt"
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                histogram[int(line.split()[0])] += 1
        entries.append(dict(image=path.name, image_sha256=file_sha256(path),
                            label_sha256=file_sha256(label)))
    manifest = dict(split="train", count=count, seed=seed, data_sha256=file_sha256(data),
                    images=entries, class_counts={str(k): histogram[k] for k in sorted(histogram)})
    return chosen, labels, config["names"], manifest


def inspect_int8_bundle(directory, checkpoint=None):
    """Validate the offline bundle; no training data or NNCF needed for playback."""
    if not directory:
        raise ValueError("Cần --int8-model <thư mục model>. Chạy export_demo_openvino.py --precision int8 trước.")
    directory = Path(directory).expanduser().resolve()
    try:
        manifest = json.loads((directory / "export.json").read_text(encoding="utf-8-sig"))
        if (not isinstance(manifest, dict) or manifest.get("precision") != "INT8"
                or manifest.get("imgsz") not in (320, 640, 960, 1280)
                or not _valid_export(directory, manifest)):
            raise ValueError("Incomplete INT8 bundle")
        if not directory.name.endswith("_openvino_model"):
            raise ValueError("INT8 directory must end in _openvino_model")
        if checkpoint is not None and manifest["checkpoint_sha256"] != file_sha256(checkpoint):
            raise ValueError("INT8 bundle thuộc checkpoint khác; hãy export lại với --checkpoint đang dùng.")
        return manifest
    except PermissionError as error:
        raise ValueError(f"Không có quyền đọc bundle INT8 tại {directory}. "
                         "Kiểm tra quyền truy cập thư mục model cho tài khoản Windows đang chạy demo.") from error
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"INT8 bundle không hợp lệ: {error}. Chạy export_demo_openvino.py --precision int8.") from error


def find_int8_bundle(checkpoint, cache_root="outputs/demo/model/openvino_int8"):
    """Find a completed local bundle for the current weights, newest first."""
    expected = file_sha256(checkpoint)
    candidates = []
    for candidate in Path(cache_root).glob("*_openvino_model"):
        try:
            candidates.append((candidate.stat().st_mtime_ns, candidate))
        except OSError:
            continue
    for _, candidate in sorted(candidates, reverse=True):
        try:
            if inspect_int8_bundle(candidate)["checkpoint_sha256"] == expected:
                return candidate.resolve()
        except (KeyError, ValueError, OSError):
            continue
    return None


def prepare_openvino(checkpoint, imgsz=640, cache_root=None, *, precision="fp32",
                     data=None, calibration_count=300, seed=42):
    """Export once per checkpoint/version/size; publish only a complete bundle."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if imgsz not in (320, 640, 960, 1280):
        raise ValueError("Unsupported image size")
    if precision not in {"fp32", "int8"}:
        raise ValueError("precision must be fp32 or int8")
    ov = require_openvino()
    selection = None
    if precision == "int8":
        if not data:
            raise ValueError("INT8 requires --data with training calibration images")
        try:
            nncf = importlib.import_module("nncf")
        except ImportError as error:
            raise RuntimeError("NNCF chưa được cài. Chạy python -m pip install -r requirements-demo.txt") from error
        selection = calibration_selection(data, calibration_count, seed)
    from ultralytics import YOLO, __version__ as ultralytics_version

    with checkpoint.open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    identity = dict(checkpoint_sha256=digest, imgsz=imgsz, precision=precision.upper(), dynamic=True,
                    batch=1, ultralytics=ultralytics_version, openvino=ov.__version__)
    if selection:
        identity.update(nncf=nncf.__version__, calibration=selection[3])
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    cache_root = Path(cache_root or f"outputs/demo/model/openvino_{precision}").resolve()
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
            export_options = {}
            if selection:
                import yaml

                images, labels, names, _ = selection
                stage = Path(temporary) / "calibration"
                for part in ("images/train", "labels/train"):
                    (stage / part).mkdir(parents=True)
                for path in images:
                    shutil.copyfile(path, stage / "images/train" / path.name)
                    shutil.copyfile(labels / f"{path.stem}.txt", stage / "labels/train" / f"{path.stem}.txt")
                calibration_yaml = stage / "data.yaml"
                calibration_yaml.write_text(yaml.safe_dump(dict(path=str(stage), train="images/train",
                    val="images/train", names=names), allow_unicode=True), encoding="utf-8")
                export_options.update(data=str(calibration_yaml), split="train", fraction=1.0)
            exported = Path(YOLO(str(staged_checkpoint)).export(
                format="openvino", quantize=8 if selection else 32, imgsz=imgsz, batch=1,
                dynamic=True, device="cpu", nms=False, **export_options))
            if not all((exported / name).is_file() and (exported / name).stat().st_size
                       for name in ("best.xml", "best.bin", "metadata.yaml")):
                raise RuntimeError("OpenVINO export did not produce a complete model bundle")
            (exported / "export.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
            destination = _publish_export(exported, destination, identity)
    return destination


def load_demo_model(checkpoint, backend="pytorch", imgsz=1280, *, int8_model=None):
    _configure_environment()
    from ultralytics import YOLO

    if backend == "pytorch":
        return YOLO(str(checkpoint))
    if backend not in {"openvino", "openvino_int8"}:
        raise ValueError(f"Unknown inference backend: {backend}")
    if backend == "openvino_int8":
        int8_model = int8_model or find_int8_bundle(checkpoint)
        manifest = inspect_int8_bundle(int8_model, checkpoint)
        if manifest.get("dynamic", True) is False and imgsz != manifest["imgsz"]:
            raise ValueError("INT8 bundle has static input size; export a dynamic bundle to change inference size")
        exported = Path(int8_model).expanduser().resolve()
        require_openvino()
    else:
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
