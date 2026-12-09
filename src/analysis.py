"""Run provenance and shared, version-pinned post-training context."""

import csv
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from omegaconf import OmegaConf


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_hash(split, subset="val"):
    return hashlib.sha256(json.dumps(sorted(split["splits"][subset]), separators=(",", ":")).encode()).hexdigest()


def analysis_manifest_path(root, cfg):
    """Return the manifest dedicated to the current post-training stage."""
    name = OmegaConf.select(cfg, "analysis.manifest_name", default="run_manifest.json")
    return Path(root) / str(name)


def task_overrides():
    from hydra.core.hydra_config import HydraConfig
    return list(HydraConfig.get().overrides.task) if HydraConfig.initialized() else []


def _copy_split_context(prepared_dir, destination):
    prepared_dir, destination = Path(prepared_dir), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("split.json", "train.txt", "val.txt"):
        shutil.copyfile(prepared_dir / name, destination / name)
    if (prepared_dir / "test.txt").is_file():
        shutil.copyfile(prepared_dir / "test.txt", destination / "test.txt")
    for name in ("effective_annotations.csv", "cleaning_audit.csv", "cleaning_by_class.csv", "cleaning_by_image.csv",
                 "cleaning_review_samples.csv", "cleaning_summary.json", "cleaning_summary.md",
                 "annotation_corrections_audit.csv", "annotation_corrections_summary.json"):
        if (prepared_dir / name).is_file():
            shutil.copyfile(prepared_dir / name, destination / name)
    if (prepared_dir / "annotation_corrections").is_dir():
        shutil.copytree(prepared_dir / "annotation_corrections", destination / "annotation_corrections",
                        dirs_exist_ok=True)


def _restore_annotation_corrections(cfg, expected, split_context):
    """Use the artifact's immutable decisions instead of a training-machine path."""
    if not expected.get("preparation", {}).get("annotation_corrections_policy"):
        return
    from src.annotation_corrections import load_corrections
    path = Path(split_context) / "annotation_corrections" / "decisions.csv"
    patch = load_corrections(path)
    if any(expected["preparation"].get(key) != value for key, value in patch["identity"].items()):
        raise ValueError("Artifact annotation corrections differ from the training manifest")
    OmegaConf.update(cfg, "data.annotation_corrections", str(path.resolve()), force_add=True)


def initialize_run(directory, cfg, run):
    """Save portable metadata before training, without environment secrets."""
    directory = Path(directory)
    _copy_split_context(cfg.data.prepared_dir, directory / "split")
    OmegaConf.save(OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)), directory / "resolved_config.yaml")
    OmegaConf.save(OmegaConf.create(task_overrides()), directory / "overrides.yaml")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    versions = {}
    for name in ("torch", "torchvision", "ultralytics", "wandb", "hydra-core", "numpy", "pycocotools",
                 "matplotlib", "Pillow", "PyYAML", "albumentations"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    import torch
    write_json(directory / "environment.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": versions, "git_commit": commit, "git_dirty": dirty,
        "gpu": torch.cuda.get_device_name(int(cfg.model.device)) if str(cfg.model.device) != "cpu" and torch.cuda.is_available() else None,
    })
    write_json(directory / "run_manifest.json", {
        "run_name": directory.name, "wandb_run_name": run.name, "run_id": run.id,
        "entity": run.entity, "project": run.project, "wandb_url": run.url,
        "backend": cfg.model.backend, "git_commit": commit,
        "artifact_uri": None, "stages": {"training": {"status": "running"}},
        "annotation_preparation": read_json(Path(cfg.data.prepared_dir) / "split.json")["preparation"],
    })


def publish_best(directory, checkpoint, run, online=True):
    """Publish weights and their context together; wait before advertising the URI."""
    import wandb
    directory = Path(directory)
    manifest = read_json(directory / "run_manifest.json")
    manifest["stages"]["training"] = {"status": "complete"}
    manifest["model_upload"] = "pending" if online else "offline"
    write_json(directory / "run_manifest.json", manifest)
    artifact = wandb.Artifact(f"run_{run.id}_model", type="model")
    artifact.add_file(str(checkpoint), name="best.pt")
    for name in ("run_manifest.json", "resolved_config.yaml", "overrides.yaml", "environment.json"):
        artifact.add_file(str(directory / name), name=name)
    artifact.add_dir(str(directory / "split"), name="split")
    if (directory / "results.csv").is_file():
        artifact.add_file(str(directory / "results.csv"), name="training/results.csv")
    logged = run.log_artifact(artifact, aliases=["best"])
    if online:
        logged.wait()
        manifest["artifact_uri"] = f"wandb://{run.entity}/{run.project}/{logged.name}"
        manifest["model_upload"] = "complete"
    write_json(directory / "run_manifest.json", manifest)
    return manifest


def _merge_source_config(cfg, saved):
    result = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    # Recover only data/split provenance from training. Each post-training
    # stage keeps its own runtime settings from the current config/CLI.
    if "data" in saved:
        runtime_root = result.data.root
        runtime_prepared = result.data.prepared_dir
        runtime_split = OmegaConf.select(result, "data.split_manifest")
        result.data = saved.data
        result.data.root = runtime_root
        result.data.prepared_dir = runtime_prepared
        # Artifact paths belong to the training machine. Rebuild from its embedded
        # manifest unless the caller explicitly supplies an alternate partition.
        result.data.split_manifest = runtime_split
    if "seed" in saved:
        result.seed = saved.seed
    if OmegaConf.select(saved, "model.backend") is not None:
        result.model.backend = saved.model.backend
    return result


def resolve_analysis(cfg, section="evaluation"):
    """Download an immutable W&B model version and recover available context."""
    clean_annotations = None
    if section in {"evaluation", "small_evaluation"}:
        mode = OmegaConf.select(cfg, f"{section}.ground_truth", default="artifact")
        if mode not in {"artifact", "clean"}:
            raise ValueError(f"{section}.ground_truth must be artifact or clean")
        if mode == "clean":
            clean_annotations = {key: OmegaConf.select(cfg, f"data.{key}")
                                 for key in ("same_class_merge_iou", "annotation_corrections")}
    reference = OmegaConf.select(cfg, "analysis.checkpoint")
    requested = OmegaConf.select(cfg, "analysis.run_dir")
    if not reference:
        raise ValueError("Set analysis.checkpoint explicitly to a W&B model artifact URI")
    reference = str(reference)
    if not reference.startswith("wandb://"):
        raise ValueError("Post-training stages require analysis.checkpoint=wandb://<entity>/<project>/<artifact>:<version>")
    manifest_names = {
        "evaluation": "evaluate_run_manifest.json",
        "small_evaluation": "small_evaluate_run_manifest.json",
        "tuning": "tune_run_manifest.json",
        "diagnostic": "diagnostic_run_manifest.json",
    }
    OmegaConf.update(
        cfg, "analysis.manifest_name",
        manifest_names.get(section, "analysis_run_manifest.json"), force_add=True,
    )
    import wandb
    uri = reference.removeprefix("wandb://")
    artifact = wandb.Api().artifact(uri, type="model")
    pinned = f"{artifact.entity}/{artifact.project}/{artifact.name}"
    cache = Path(cfg.analysis.cache_dir).resolve() / hashlib.sha256(pinned.encode()).hexdigest()[:20]
    source = Path(artifact.download(root=str(cache)))
    checkpoint = source / "best.pt"
    if not checkpoint.is_file():
        raise ValueError("This W&B model artifact does not contain best.pt")
    identity = {"artifact_uri": f"wandb://{pinned}", "checkpoint_sha256": sha256(checkpoint)}
    source_manifest_path = source / "run_manifest.json"
    source_manifest = read_json(source_manifest_path) if source_manifest_path.is_file() else {}
    has_context = (
        source_manifest_path.is_file()
        and (source / "resolved_config.yaml").is_file()
        and (source / "split" / "split.json").is_file()
    )
    if not has_context:
        warnings.warn(
            "The W&B artifact has no complete training context (run manifest, resolved config, and split). "
            "Continuing with the current configuration and dataset; the original training split and "
            "settings cannot be verified.",
            RuntimeWarning,
            stacklevel=2,
        )

    artifact_base = str(artifact.name).split(":", 1)[0]
    match = re.fullmatch(r"run_(.+)_model", artifact_base)
    inferred_run_id = match.group(1) if match else str(getattr(artifact, "id", artifact_base))
    run_id = str(source_manifest.get("run_id") or inferred_run_id)
    run_name = str(source_manifest.get("run_name") or requested and Path(requested).name or artifact_base)
    root = Path(requested).resolve() if requested else Path(cfg.output_dir).resolve() / run_name
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = analysis_manifest_path(root, cfg)
    if manifest_path.exists():
        existing = read_json(manifest_path)
        if existing.get("run_id") and existing["run_id"] != run_id:
            raise ValueError("analysis.run_dir belongs to another W&B run")
        if existing.get("checkpoint_sha256") and existing["checkpoint_sha256"] != identity["checkpoint_sha256"]:
            raise ValueError("This directory contains results for different weights; choose another analysis.run_dir")

    if has_context:
        for name in ("resolved_config.yaml", "overrides.yaml", "environment.json", "split", "training"):
            src, dst = source / name, root / name
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            elif src.is_file():
                shutil.copyfile(src, dst)
        saved = OmegaConf.load(source / "resolved_config.yaml")
        cfg = _merge_source_config(cfg, saved)
        expected = read_json(source / "split" / "split.json")
        if clean_annotations is None:
            # Normal stages retain the artifact's immutable annotation identity.
            OmegaConf.update(cfg, "data.annotation_corrections", None, force_add=True)
            _restore_annotation_corrections(cfg, expected, source / "split")
    else:
        expected = None

    if clean_annotations is not None:
        for key, value in clean_annotations.items():
            OmegaConf.update(cfg, f"data.{key}", value, force_add=True)

    if cfg.model.backend not in {"yolo", "fasterrcnn"}:
        raise ValueError(f"Unsupported analysis backend: {cfg.model.backend}")

    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    manifest.setdefault("run_name", run_name)
    manifest.setdefault("wandb_run_name", source_manifest.get("wandb_run_name", run_name))
    manifest.setdefault("run_id", run_id)
    manifest.setdefault("entity", str(artifact.entity))
    manifest.setdefault("project", str(artifact.project))
    manifest.setdefault("wandb_url", source_manifest.get("wandb_url"))
    manifest.setdefault("backend", cfg.model.backend)
    manifest.setdefault("stages", {})
    prior = manifest.get("checkpoint_sha256")
    if prior and prior != identity["checkpoint_sha256"]:
        raise ValueError("This analysis directory already contains results for different weights; choose another analysis.run_dir")
    manifest.update(identity)
    manifest["context_source"] = "artifact" if has_context else "current_config_with_missing_artifact_context"
    if section in {"evaluation", "small_evaluation"}:
        manifest["ground_truth_source"] = OmegaConf.select(cfg, f"{section}.ground_truth", default="artifact")
        manifest["training_annotation_preparation"] = (
            expected.get("preparation", {}) if expected is not None
            else source_manifest.get("annotation_preparation"))
    if expected is not None:
        manifest["validation_split_sha256"] = split_hash(expected)
    else:
        manifest.setdefault("validation_split_sha256", None)
    manifest["model_upload"] = "complete"
    write_json(manifest_path, manifest)
    cfg.analysis.run_dir = str(root)
    if OmegaConf.select(cfg, "analysis.thresholds_file"):
        raise ValueError(
            "analysis.thresholds_file is no longer applied implicitly; pass the chosen values "
            "as explicit evaluation.* or diagnostic.* overrides"
        )
    return cfg, root, checkpoint, expected


def clean_evaluation_config(cfg, checkpoint_sha256, *, cache_tag="evaluation"):
    """Isolate prepared labels by checkpoint and the explicitly requested GT inputs."""
    from src.annotation_corrections import load_corrections
    from src.data import resolve_data_root
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    split = OmegaConf.select(cfg, "data.split_manifest")
    if not split or not Path(str(split)).expanduser().is_file():
        raise ValueError("Clean ground truth requires an existing data.split_manifest")
    corrections = cfg.data.annotation_corrections
    if cfg.data.same_class_merge_iou is None and corrections is None:
        raise ValueError("Clean ground truth requires a cleaning threshold or annotation corrections")
    signature = {
        "checkpoint_sha256": checkpoint_sha256,
        "source_csv": sha256(resolve_data_root(cfg.data.root) / "traffic_train" / "annotation.csv"),
        "split": sha256(Path(str(split)).expanduser()),
        "same_class_merge_iou": cfg.data.same_class_merge_iou,
        "corrections": load_corrections(corrections)["identity"] if corrections else None,
        "seed": cfg.seed, "val_fraction": cfg.data.val_fraction,
    }
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    base = Path(cfg.data.prepared_dir).expanduser().resolve()
    cfg.data.prepared_dir = str(base.with_name(f"{base.name}-{cache_tag}-clean-{digest[:16]}"))
    return cfg


def prepare_analysis(cfg, expected, *, ground_truth="artifact"):
    from src.data import preparation_options, prepare
    from src.splits import same_train_pool
    if ground_truth not in {"artifact", "clean"}:
        raise ValueError("ground_truth must be artifact or clean")
    clean = ground_truth == "clean"
    if clean:
        from src.data import resolve_data_root
        split_path = OmegaConf.select(cfg, "data.split_manifest")
        if not split_path:
            raise ValueError("Clean ground truth requires data.split_manifest")
        if (OmegaConf.select(cfg, "data.same_class_merge_iou") is None
                and OmegaConf.select(cfg, "data.annotation_corrections") is None):
            raise ValueError("Clean ground truth requires a cleaning threshold or annotation corrections")
        requested_split = read_json(Path(str(split_path)).expanduser())
        if expected is not None:
            source_hash = sha256(resolve_data_root(cfg.data.root) / "traffic_train" / "annotation.csv")
            if source_hash != expected["preparation"]["csv_sha256"]:
                raise ValueError("Dataset CSV differs from the training run")
            if "train" in expected["splits"] and not same_train_pool(requested_split["splits"], expected["splits"]):
                raise ValueError("Training split differs from the training run")
    if not clean and expected is not None and expected.get("preparation", {}).get("annotation_corrections_policy"):
        _restore_annotation_corrections(cfg, expected, Path(cfg.analysis.run_dir) / "split")
    data_yaml = prepare(cfg.data.root, cfg.data.prepared_dir, cfg.seed, cfg.data.val_fraction,
                        **preparation_options(cfg.data, expected))
    actual = read_json(Path(data_yaml).parent / "split.json")
    if expected is not None and (
        actual["preparation"]["csv_sha256"] != expected["preparation"]["csv_sha256"]
        or ((not clean or "train" in expected["splits"])
            and not same_train_pool(actual["splits"], expected["splits"]))
        or (not clean and any(actual["preparation"].get(key) != expected["preparation"].get(key)
               for key in ("cleaning_policy", "same_class_merge_iou", "effective_csv_sha256",
                           "annotation_corrections_policy", "annotation_corrections_sha256",
                           "annotation_corrections_manifest_sha256")))
    ):
        raise ValueError("Dataset CSV, cleaning policy or training split differs from the training run")
    root = Path(cfg.analysis.run_dir)
    # The root split is the immutable training context; each attempt owns its
    # evaluation snapshot, so selecting a new partition cannot rewrite history.
    snapshot_root = Path(OmegaConf.select(cfg, "analysis.stage_dir") or root / "analysis_context")
    _copy_split_context(Path(data_yaml).parent, snapshot_root / "split")
    manifest_path = analysis_manifest_path(root, cfg)
    manifest = read_json(manifest_path)
    manifest["validation_split_sha256"] = split_hash(actual)
    manifest["annotation_preparation"] = actual["preparation"]
    if clean or OmegaConf.select(cfg, "analysis.manifest_name") in {
        "evaluate_run_manifest.json", "small_evaluate_run_manifest.json",
    }:
        manifest["ground_truth_source"] = ground_truth
        manifest["evaluation_annotation_preparation"] = actual["preparation"]
    manifest["train_membership_verified"] = expected is not None and "train" in expected["splits"]
    write_json(manifest_path, manifest)
    return data_yaml


@contextmanager
def analysis_stage(root, name, cfg):
    variant = str(OmegaConf.select(cfg, "analysis.variant", default="baseline"))
    if variant not in ("baseline", "tuned"):
        raise ValueError("analysis.variant must be baseline or tuned")
    key = name if name == "tuning" else f"{name}/{variant}"
    if name in {"evaluation", "small_evaluation"}:
        subset = str(OmegaConf.select(cfg, "evaluation.split", default="val"))
        if subset not in ("val", "test"):
            raise ValueError("evaluation.split must be val or test")
        key = f"{name}/{subset}/{variant}"
    path = root / key / f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    path.mkdir(parents=True)
    OmegaConf.update(cfg, "analysis.stage_dir", str(path), force_add=True)
    OmegaConf.save(cfg, path / "config.yaml", resolve=True)
    manifest_path = analysis_manifest_path(root, cfg)

    def record(status, error=None):
        manifest = read_json(manifest_path)
        manifest.setdefault("stages", {})[key] = {"status": status, "path": path.relative_to(root).as_posix()}
        if error:
            manifest["stages"][key]["error"] = str(error)
        write_json(manifest_path, manifest)

    record("running")
    try:
        yield path
    except Exception as error:
        record("failed", error)
        raise
    else:
        record("complete")
        print(f"{name}: {path}")
