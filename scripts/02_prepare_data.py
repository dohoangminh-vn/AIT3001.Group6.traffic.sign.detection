import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_utils import (
    CLASS_NAMES_ASCII,
    audit_and_clean_coco,
    coco_bbox_to_yolo,
    coco_cat_to_yolo_cls,
    export_split_manifest,
    filter_coco_by_image_ids,
    load_config,
    split_by_street_id,
)


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst) if os.name == "nt" else os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(description="Làm sạch nhãn & chia dữ liệu theo street_id -> COCO, YOLO & Manifest chung")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("opts", nargs="*", help="Ghi đè cấu hình dạng key=val")
    args = parser.parse_args()

    cfg = load_config(args.config, args.opts)
    raw_dir = Path(cfg["data"]["raw_dir"])
    out_dir = Path(cfg["data"]["processed_dir"])
    raw_img_dir = raw_dir / "images"

    coco_raw = json.loads((raw_dir / "train_traffic_sign_dataset.json").read_text(encoding="utf-8"))
    coco, audit = audit_and_clean_coco(
        coco_raw, cfg["data"]["dedup_iou"], cfg["data"]["conflict_iou"], cfg["data"]["min_box_side"]
    )

    manifest_path = Path(cfg["data"]["split_manifest"])
    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        splits = {k: set(v) for k, v in saved["splits"].items()}
    else:
        splits = split_by_street_id(
            coco, cfg["data"]["n_splits"], cfg["data"]["val_fold"], cfg["data"]["test_fold"], cfg["seed"]
        )

    img_map = {im["id"]: im for im in coco["images"]}
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    streets = {sp: {img_map[i]["street_id"] for i in ids} for sp, ids in splits.items()}
    assert streets["train"].isdisjoint(streets["val"]) and streets["train"].isdisjoint(streets["test"]) and streets["val"].isdisjoint(streets["test"])

    manifest = export_split_manifest(coco, splits, out_dir / "split_street_id.json", seed=cfg["seed"])
    coco_out, yolo_out = Path(cfg["data"]["coco_dir"]), Path(cfg["data"]["yolo_dir"])
    coco_out.mkdir(parents=True, exist_ok=True)

    for sp in ("train", "val", "test"):
        ids = splits[sp]
        sub_coco = filter_coco_by_image_ids(coco, ids)
        (coco_out / f"{sp}.json").write_text(json.dumps(sub_coco, ensure_ascii=False), encoding="utf-8")

        sp_img_dir, sp_lbl_dir = yolo_out / "images" / sp, yolo_out / "labels" / sp
        sp_img_dir.mkdir(parents=True, exist_ok=True)
        sp_lbl_dir.mkdir(parents=True, exist_ok=True)
        for iid in ids:
            im = img_map[iid]
            link_or_copy(raw_img_dir / im["file_name"], sp_img_dir / im["file_name"])
            lines = []
            for a in anns_by_img[iid]:
                xc, yc, wn, hn = coco_bbox_to_yolo(a["bbox"], im["width"], im["height"])
                if wn > 0 and hn > 0:
                    lines.append(f"{coco_cat_to_yolo_cls(a['category_id'])} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            (sp_lbl_dir / f"{Path(im['file_name']).stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    (yolo_out / "dataset.yaml").write_text(
        yaml.safe_dump({"path": str(yolo_out.resolve()), "train": "images/train", "val": "images/val", "test": "images/test", "names": CLASS_NAMES_ASCII}, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"Xong: {len(coco['annotations'])} box sạch (loại {audit['removed_same_cls']}+{audit['removed_cross_cls']}+{audit['removed_degenerate']}) | "
          f"split {manifest['counts']} | SHA256={manifest['sha256'][:12]}")


if __name__ == "__main__":
    main()
