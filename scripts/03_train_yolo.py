import argparse
import json
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_utils import load_config, yolo_cls_to_coco_cat


def export_coco_predictions(weights_path: Path, coco_gt_path: Path, img_dir: Path, imgsz: int, out_json: Path) -> None:
    coco_gt = json.loads(coco_gt_path.read_text(encoding="utf-8"))
    model = YOLO(str(weights_path))
    preds = []
    for im in coco_gt["images"]:
        res = model.predict(source=str(img_dir / im["file_name"]), imgsz=imgsz, conf=0.001, iou=0.65, verbose=False)[0]
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            preds.append({
                "image_id": im["id"],
                "category_id": yolo_cls_to_coco_cat(int(box.cls.item())),
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "score": round(float(box.conf.item()), 5),
            })
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(preds), encoding="utf-8")
    print(f"Đã xuất {len(preds)} dự đoán -> {out_json}")


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện YOLO (YOLOv8 / YOLO26)")
    parser.add_argument("--config", type=Path, default=Path("configs/yolo_baseline.yaml"))
    parser.add_argument("opts", nargs="*", help="Ghi đè cấu hình dạng key=val")
    args = parser.parse_args()

    cfg = load_config(args.config, args.opts)
    train_kwargs = dict(
        data=str(Path(cfg["data_yaml"]).resolve()), epochs=cfg["epochs"], imgsz=cfg["imgsz"],
        batch=cfg["batch"], lr0=cfg["lr0"], optimizer=cfg["optimizer"],
        device=0 if torch.cuda.is_available() else "cpu", workers=cfg["workers"],
        fliplr=cfg["fliplr"], flipud=cfg["flipud"], mosaic=cfg["mosaic"],
        hsv_h=cfg["hsv_h"], hsv_s=cfg["hsv_s"], hsv_v=cfg["hsv_v"],
        seed=cfg["seed"], project=cfg["project"], name=cfg["name"], exist_ok=True, plots=True,
    )

    model = YOLO(cfg["model"])
    model.train(**train_kwargs)
    best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
    export_coco_predictions(
        best_pt, Path(cfg["data"]["coco_dir"]) / "val.json",
        Path(cfg["data"]["yolo_dir"]) / "images/val", cfg["imgsz"],
        Path("outputs/preds") / f"{cfg['name']}_val.json",
    )


if __name__ == "__main__":
    main()
