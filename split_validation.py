"""Split an existing validation set by street while preserving training membership."""

import argparse
import hashlib
import json
from pathlib import Path

from src.data import _reuse_split, read_annotations, resolve_data_root, split_by_street


def create_split(data_root, source_split, test_fraction=0.5, seed=42):
    root = resolve_data_root(data_root)
    parent = json.loads(Path(source_split).read_text(encoding="utf-8"))
    parent = parent.get("split_manifest", parent)  # Reviewed decisions manifest is also a source.
    csv_hash = hashlib.sha256((root / "traffic_train" / "annotation.csv").read_bytes()).hexdigest()
    images, names = read_annotations(root)
    original, _ = _reuse_split(images, parent, csv_hash)
    if "test" in original:
        raise ValueError("Source must be the original two-way train/val split")
    held_out = {i: images[i] for i in original["val"]}
    val, test, _, _ = split_by_street(held_out, seed=seed, val_fraction=test_fraction)
    splits = {"train": original["train"], "val": val, "test": test}
    stats = {}
    for subset, ids in splits.items():
        stats[subset] = {
            "image_count": len(ids), "street_count": len({images[i]["street_id"] for i in ids}),
            "bbox_counts_by_class": [sum(label[0] == c for i in ids for label in images[i]["labels"])
                                     for c in range(len(names))],
        }
    return {
        "preparation": {"csv_sha256": csv_hash},
        "derivation": {
            "policy": "preserve_train_split_validation_by_street_v1", "seed": seed,
            "test_fraction_of_original_val": test_fraction,
            "parent_membership_sha256": hashlib.sha256(json.dumps(
                original, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        },
        "splits": splits,
        "street_ids": {k: sorted({images[i]["street_id"] for i in ids}) for k, ids in splits.items()},
        "split_stats": stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--source-split", required=True, help="Original split.json or decisions.manifest.json")
    parser.add_argument("--test-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="splits/train_val_test_v1.json")
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite fixed split: {destination}")
    manifest = create_split(args.data_root, args.source_split, args.test_fraction, args.seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps(manifest["split_stats"], indent=2))
    print(f"Saved fixed split: {destination}")


if __name__ == "__main__":
    main()
