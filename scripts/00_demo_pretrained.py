"""Demo: YOLOv8n pretrained trên COCO 80 lớp không nhận ra biển báo Việt Nam (ảnh 1306.png)."""
import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

DATA_DIR = Path("data/za_traffic_2020/traffic_train")
IMAGE_ID = 1306
OUT_PATH = Path("outputs/ch0_pretrained_vs_gt.jpg")

coco = json.loads((DATA_DIR / "train_traffic_sign_dataset.json").read_text(encoding="utf-8"))
cat_names = {c["id"]: c["name"] for c in coco["categories"]}
img_info = next(im for im in coco["images"] if im["id"] == IMAGE_ID)
gt_anns = [a for a in coco["annotations"] if a["image_id"] == IMAGE_ID]
img_path = DATA_DIR / "images" / img_info["file_name"]
img = Image.open(img_path).convert("RGB")

result = YOLO("yolov8n.pt").predict(source=str(img_path), imgsz=640, conf=0.25, verbose=False)[0]

# Trên: nhãn thật (xanh lá) | Dưới: YOLOv8n pretrained (đỏ)
fig, axes = plt.subplots(2, 1, figsize=(14, 10))
for ax in axes:
    ax.imshow(img)
    ax.axis("off")
axes[0].set_title(f"NHÃN THẬT (Ground Truth) — {len(gt_anns)} biển báo Việt Nam", fontsize=13, fontweight="bold")
for a in gt_anns:
    x, y, w, h = a["bbox"]
    axes[0].add_patch(patches.Rectangle((x, y), w, h, linewidth=2, edgecolor="lime", facecolor="none"))
    axes[0].text(x, max(0, y - 5), f"{cat_names[a['category_id']]} ({w}x{h})", color="lime", fontsize=8, fontweight="bold",
                 bbox=dict(facecolor="black", alpha=0.5, pad=1, edgecolor="none"))
axes[1].set_title(f"PRETRAINED YOLOv8n (COCO, imgsz=640) — {len(result.boxes)} vật thể", fontsize=13, fontweight="bold")
for box in result.boxes:
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    axes[1].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="red", facecolor="none"))
    axes[1].text(x1, max(0, y1 - 5), f"{result.names[int(box.cls.item())]} {float(box.conf.item()):.2f}", color="yellow", fontsize=8,
                 fontweight="bold", bbox=dict(facecolor="black", alpha=0.5, pad=1, edgecolor="none"))

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=150)
print(f"Đã lưu {OUT_PATH}")
