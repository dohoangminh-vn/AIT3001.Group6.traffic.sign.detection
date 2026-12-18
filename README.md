# Phát hiện biển báo giao thông Việt Nam (ZA Traffic 2020)

> **Liên kết nhanh:** [Dữ liệu Kaggle (`ducmonday/zalo-traffic-sign`)](https://www.kaggle.com/datasets/ducmonday/zalo-traffic-sign) · [Weights & Biases (`Traffic Sign`)](https://wandb.ai/ducholmes-vietnam-national-university-hanoi/Traffic%20Sign) · [Google Drive (Báo cáo, Slide, Trọng số, Demo)](https://drive.google.com/drive/folders/194IE2VjVOYkcZzInsPPtJmBgNE0u-RQ2) · [Slide HTML](slides/index.html)

Bài tập lớn môn **Học sâu (AIT3001 — Nhóm 6)** đối sánh **YOLOv8s** (one-stage, Ultralytics) và **Faster R-CNN ResNet-50-FPN v2** (two-stage, TorchVision) trên bộ dữ liệu camera hành trình Việt Nam **ZA Traffic 2020** (4 500 ảnh, 7 lớp biển báo), quản lý cấu hình bằng Hydra, huấn luyện GPU trên Kaggle và kèm ứng dụng demo video cục bộ (**Streamlit + OpenVINO**).

<p align="center">
  <img src="assets/demo.gif" alt="Demo phát hiện biển báo giao thông Việt Nam bằng YOLOv8s OpenVINO FP32" width="760" />
  <br />
  <em>Suy luận thực tế trên video camera hành trình Việt Nam bằng YOLOv8s (OpenVINO FP32 · 1280 px · conf = 0.45).</em>
</p>

---

## Kết quả chính & Trọng số mô hình

Tất cả mô hình dùng chung phép chia cố định theo tuyến đường (`splits/train_val_test_v1.json`: 27 tuyến train / 5 tuyến val / 6 tuyến test). Ngưỡng chọn trên Val và giữ cố định khi chấm trên tập Test độc lập (`%`).

| Mô hình | Cấu hình chính | Val `mAP@0.5` / `0.5:0.95` | Test `mAP@0.5` / `0.5:0.95` | Trọng số (`.pt`) |
|---|---|---:|---:|---|
| **YOLOv8s Baseline** | `640 px`, không tiling, không HSV, NMS `0.75` | `44.56` / `26.62` | `40.49` / `24.62` | [Drive (`21.5 MB`)](https://drive.google.com/file/d/16Og288w-YArGkri4ukmFQ_MP85sDwIO0/view) · [W&B](https://wandb.ai/ducholmes-vietnam-national-university-hanoi/Traffic%20Sign/artifacts/model/run_yad5c6zr_model/v0) |
| **YOLOv8s Tốt nhất** | `1280 px`, tiling `480`, lọc nhãn, HSV, NMS `0.80` | **`86.71` / `58.85`** | **`79.76` / `54.47`** | [Drive (`21.6 MB`)](https://drive.google.com/file/d/1TnynqAaU0zKiMhhkgGEOoZeAgyEuCRzd/view) · [W&B](https://wandb.ai/ducholmes-vietnam-national-university-hanoi/Traffic%20Sign/artifacts/model/run_tjb64i3d_model/v1) |
| **Faster R-CNN v2 Tốt nhất** | `1280 px`, anchor `[16..256]`, lọc nhãn, HSV, NMS `0.75` | `80.99` / `52.36` | `77.19` / `49.82` | [Drive (`165.5 MB`)](https://drive.google.com/file/d/1YfK5dK95aEdqBPaxbkUIbeGr3PIqp1LM/view) · [W&B](https://wandb.ai/ducholmes-vietnam-national-university-hanoi/Traffic%20Sign/artifacts/model/run_7l2eo10d_model/v0) |

**Hiệu năng biển báo nhỏ** *(tập Val, diện tích bounding box tính trên ảnh gốc)*:

| Mô hình | `< 128 px²` mAP@0.5 / Recall | `< 1024 px²` mAP@0.5 / mAP@0.5:0.95 / Recall | Tổng lỗi (`< 1024 px²`) |
|---|---:|---:|---:|
| YOLOv8s Baseline | `11.92%` / `12.54%` | `39.13%` / `19.87%` / `43.76%` | 534 |
| Faster R-CNN v2 Tốt nhất | `54.75%` / `60.00%` | `76.02%` / `45.95%` / `78.51%` | 312 |
| **YOLOv8s Tốt nhất** | **`70.01%` / `72.84%`** | **`84.47%` / `56.43%` / `85.20%`** | **263** |

### So sánh trực quan trên biển báo nhỏ (ảnh `3363.png`)

<p align="center">
  <img src="assets/small_sign_3363_comparison.png" alt="So sánh trực quan trên ảnh 3363.png giữa YOLOv8s baseline, Faster R-CNN v2 tốt nhất và YOLOv8s tốt nhất trên 5 biển báo cực nhỏ" width="880" />
</p>

Trên cùng ảnh `3363.png` (tập Val) gồm **5 biển báo cực nhỏ (`30–168 px²`)** — khung xanh lá nét liền là ground truth (GT), khung hồng nét đứt là prediction:

- **YOLOv8s Baseline (`640 px`) — `0/5` đúng**: bỏ sót toàn bộ 5/5 biển báo nhỏ.
- **Faster R-CNN v2 Tốt nhất (`1280 px`, anchor `16`) — `1/5` đúng**: phát hiện chính xác `GT#3` (*Nguy hiểm*, `12×14 px`, `IoU=0.864`, `conf=0.996`); lệch vị trí kèm nhầm lớp `GT#2` (*Cấm rẽ*, `9×10 px`, `IoU=0.493`) sang *Cấm còn lại* cùng `1 FP` gần kề; bỏ sót 3 biển `30 px²`.
- **YOLOv8s Tốt nhất (`1280 px`, tiling `480`) — `2/5` đúng (`0 FP`)**: phát hiện đúng `GT#3` (`IoU=0.830`) và là mô hình **duy nhất** bắt được biển siêu nhỏ `GT#5` (*Cấm ngược chiều*, `6×5 px`, `30 px²`, `IoU=0.647`); định vị đúng `GT#2` (`IoU=0.670`, chỉ nhầm lớp do ký hiệu mũi tên quá mờ). Cả 3 mô hình đều bỏ sót 2 biển `5×6 px` (`GT#4`, `GT#6`).

> *(Tất cả sản phẩm nộp bài — `Nhom06_DeTai01.pdf`, `Nhom06_DeTai01_Slides.pdf`, `traffic_sign_slides.html`, `weights/`, `demo_sample_video.mp4` — đều nằm trong [thư mục Google Drive công khai](https://drive.google.com/drive/folders/194IE2VjVOYkcZzInsPPtJmBgNE0u-RQ2).)*

---

## 1. Cài đặt

- **Python 3.10–3.13** cho huấn luyện/đánh giá (**Python 3.11+** cho ứng dụng demo Streamlit + OpenVINO).
- Khuyến nghị huấn luyện trên **Kaggle GPU (Tesla T4 16 GB)**; chạy cục bộ GPU cần cài `torch`/`torchvision` khớp phiên bản CUDA.

```bash
git clone https://github.com/dohoangminh-vn/AIT3001.Group6.traffic.sign.detection.git
cd AIT3001.Group6.traffic.sign.detection

python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# Nếu chạy thêm ứng dụng demo video cục bộ:
python -m pip install -r requirements-demo.txt
```

- **Weights & Biases (W&B)** *(chỉ cần khi huấn luyện hoặc đánh giá từ W&B artifact; **không** lưu API key vào Git/YAML)*:
  - Máy cục bộ: `wandb login` (hoặc đặt biến môi trường `WANDB_API_KEY`).
  - Kaggle: bật Secret `WANDB_API_KEY` trong phần **Add-ons → Secrets**.

---

## 2. Tải dữ liệu

Nguồn bộ dữ liệu ZA Traffic 2020: [`ducmonday/zalo-traffic-sign`](https://www.kaggle.com/datasets/ducmonday/zalo-traffic-sign)

- **Trên Kaggle (khuyến nghị)**: chọn **Add Input → Datasets** → tìm `ducmonday/zalo-traffic-sign`. Đường dẫn gốc mặc định là `/kaggle/input/datasets/ducmonday/zalo-traffic-sign/za_traffic_2020`.
- **Tải về máy cục bộ (Kaggle CLI)**:
  ```bash
  pip install kaggle
  kaggle datasets download -d ducmonday/zalo-traffic-sign -p archive --unzip
  ```

Giữ nguyên thư mục nguồn ở chế độ **chỉ đọc** (`data.root`):

```text
za_traffic_2020/
├── traffic_train/       # annotation.csv + images/ (4 500 ảnh)
└── traffic_public_test/ # images/ (không nhãn)
```

Phép chia cố định theo tuyến đường (`splits/train_val_test_v1.json`) và gói sửa nhãn thủ công (`annotation_patches/cross_class_v1/decisions.csv`) đã có sẵn trong repository.

---

## 3. Hướng dẫn chạy Notebook trên Kaggle

### Thiết lập chung cho mọi phiên Kaggle
1. Tải lên [notebooks/kaggle_yolo_pipeline.ipynb](notebooks/kaggle_yolo_pipeline.ipynb) (YOLOv8) hoặc [notebooks/kaggle_fasterrcnn_pipeline.ipynb](notebooks/kaggle_fasterrcnn_pipeline.ipynb) (Faster R-CNN v2) vào Kaggle.
2. Bật **Accelerator: GPU T4**, bật **Internet**, thêm dataset `ducmonday/zalo-traffic-sign` và bật Secret `WANDB_API_KEY`.
3. Chạy 3 ô đầu tiên: **Cấu hình** (đã mặc định `REPO_REF = 'main'`) → **Install and preflight** → **Command runner**.

### Thông số nhanh để tái tạo 3 mô hình chính (Eval / Test / Small sign)

| Mô hình | `ARTIFACT_URI` | `imgsz` | `tile` | `conf` | `nms_iou` |
|---|---|---:|---:|---:|---:|
| **YOLOv8s Baseline** | `wandb://ducholmes-vietnam-national-university-hanoi/Traffic Sign/run_yad5c6zr_model:v0` | `640` | `false` | `0.25` | `0.75` |
| **YOLOv8s Tốt nhất** | `wandb://ducholmes-vietnam-national-university-hanoi/Traffic Sign/run_tjb64i3d_model:v1` | `1280` | `480` | `0.45` | `0.80` |
| **Faster R-CNN v2 Tốt nhất** | `wandb://ducholmes-vietnam-national-university-hanoi/Traffic Sign/run_7l2eo10d_model:v0` | `1280` | `false` | `0.25` | `0.75` |

### 3.1. Notebook YOLOv8 (`notebooks/kaggle_yolo_pipeline.ipynb`)
- **Train**:
  - Ô 1: Baseline đặt `SAME_CLASS_MERGE_IOU = None`, `ANNOTATION_CORRECTIONS = None`; bản tốt nhất đặt `SAME_CLASS_MERGE_IOU = 0.5`, `ANNOTATION_CORRECTIONS = 'annotation_patches/cross_class_v1/decisions.csv'`.
  - Chạy **Prepare the grouped street split** → **Train one selected model** (chỉnh `data.image_size`, `model.train_args.tile`, `augmentation.enabled` tương ứng `640/false/false` hoặc `1280/480/true`) → bỏ comment ô **Select the exact source run** để lấy `RUN_NAME` và `ARTIFACT_URI`.
- **Eval trên tập Val** *(không cần train lại nếu dùng sẵn `ARTIFACT_URI` ở bảng trên)*:
  - Ô 1: đặt `EVAL_SPLIT = 'val'` và chỉnh `EVALUATION_ARGS` (`imgsz`, `tile`, `conf`, `inference.nms_iou`) theo bảng trên.
  - Xuống mục **Optional: evaluate a W&B artifact in a new Kaggle session**, bỏ comment ô đầu, dán `RUN_NAME` + `ARTIFACT_URI` rồi chạy *(nếu nối tiếp ngay sau khi train trong cùng phiên, chỉ cần bỏ comment ô **Evaluate best model from W&B**)*.
- **Test độc lập**:
  - Đổi `EVAL_SPLIT = 'test'` ở ô 1 rồi chạy lại ô Evaluate — **hoặc** bỏ comment ô **Final test evaluation** (`evaluation.split=test`, giữ nguyên `imgsz`, `tile`, `conf`, `nms_iou` như lúc chấm Val).
- **Đánh giá biển báo nhỏ (Small sign `<128`, `<256`, `<512`, `<1024 px²`)**:
  - Chạy trực tiếp ô **Small-sign metrics** (ô thứ 2 dưới *Optional: evaluate a W&B artifact in a new Kaggle session*, **không cần chạy Evaluate trước**).
  - Dán `RUN_NAME` + `ARTIFACT_URI` ở đầu ô, sửa các tham số nội tuyến (`evaluation.imgsz`, `evaluation.tile`, `evaluation.conf`, `evaluation.inference.nms_iou`, `evaluation.device=0` nếu dùng 1 GPU). Mặc định dùng nhãn sạch chung (`small_evaluation.ground_truth=clean`); có thể truyền `SMALL_SAMPLE_MANIFEST` / `SMALL_COMPARE_TO` để so sánh cùng 6 ảnh mẫu với baseline.
- **Xuất báo cáo HTML**: chạy ô cuối **Export this run — CPU only** để tải tệp `.zip` và mở `index.html` ngoại tuyến.

### 3.2. Notebook Faster R-CNN v2 (`notebooks/kaggle_fasterrcnn_pipeline.ipynb`)
Tách riêng phiên Train và phiên Đánh giá bằng biến `RUN_TRAINING` ở ô 1:
- **Train (`RUN_TRAINING = True`)**:
  - Ô 1: giữ `RUN_TRAINING = True`, nhãn lọc hai tầng (`SAME_CLASS_MERGE_IOU = 0.5`, `ANNOTATION_CORRECTIONS = 'annotation_patches/cross_class_v1/decisions.csv'`), đặt `TRAIN_BATCH = 4` cho `1280 px`.
  - Chạy **Prepare** → **Train Faster R-CNN** (sửa `data.image_size=1280` và thêm `'model.anchor_sizes=[16,32,64,128,256]'`) → **Record the best model** để sao chép `ARTIFACT_URI`.
- **Eval trên tập Val (`RUN_TRAINING = False`)**:
  - Bắt đầu phiên mới, đặt `RUN_TRAINING = False` ở ô 1, chạy 3 ô đầu (tự bỏ qua Prepare/Train).
  - Ô **Evaluation settings for a new session**: dán `ARTIFACT_URI` từ bảng trên, đặt `EVAL_SPLIT = 'val'`, `EVALUATION_GROUND_TRUTH = 'clean'`, sửa `'evaluation.imgsz=1280'` (giữ `tile=false`, `conf=0.25`, `nms_iou=0.75`), sau đó chạy ô **Evaluate best model from W&B**.
- **Test độc lập (`RUN_TRAINING = False`)**:
  - Đổi `EVAL_SPLIT = 'test'` ở ô **Evaluation settings for a new session** rồi chạy lại ô Evaluate — **hoặc** bỏ comment ô **Final test evaluation** (`evaluation.split=test`, `evaluation.imgsz=1280`).
- **Đánh giá biển báo nhỏ (Small sign, `RUN_TRAINING = False`)**:
  - Chạy trực tiếp ô **Small-sign metrics** sau ô Evaluation settings (tự dùng chung `ARTIFACT_URI`, `EVAL_SPLIT`, `EVALUATION_GROUND_TRUTH`; nhớ sửa `'evaluation.imgsz=1280'`).
- **Xuất báo cáo HTML**: chạy ô cuối **Export this run — CPU only**.

---

## 4. Huấn luyện và đánh giá qua CLI

Các lệnh cốt lõi chạy trực tiếp từ thư mục gốc repository (thay `/path/to/za_traffic_2020` bằng đường dẫn dữ liệu của bạn):

### Huấn luyện 3 cấu hình chính (`train.py`)

```bash
# 1) YOLOv8s Baseline (640 px, nhãn gốc khử trùng khít, tắt augmentation)
python train.py model=yolov8 data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/za_traffic_exact data.split_manifest=splits/train_val_test_v1.json \
  augmentation.enabled=false model.batch_size=16 model.epochs=50 tracking.name=baseline-yolov8s

# 2) YOLOv8s Tốt nhất (1280 px, tiling 480, lọc nhãn hai tầng, HSV)
python train.py model=yolov8 data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/za_traffic_clean_iou050_review_v1 data.split_manifest=splits/train_val_test_v1.json \
  data.same_class_merge_iou=0.5 data.annotation_corrections=annotation_patches/cross_class_v1/decisions.csv \
  data.image_size=1280 model.train_args.tile=480 augmentation.enabled=true tracking.name=yolov8s-best

# 3) Faster R-CNN v2 Tốt nhất (1280 px, anchor [16..256], lọc nhãn hai tầng, HSV, 1 GPU)
python train.py model=fasterrcnn data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/za_traffic_clean_iou050_review_v1 data.split_manifest=splits/train_val_test_v1.json \
  data.same_class_merge_iou=0.5 data.annotation_corrections=annotation_patches/cross_class_v1/decisions.csv \
  data.image_size=1280 'model.anchor_sizes=[16,32,64,128,256]' model.batch_size=4 model.epochs=20 \
  augmentation.enabled=true tracking.name=fasterrcnn-v2-best
```

*(Thay `data.prepared_dir` mới mỗi khi đổi chính sách lọc nhãn hoặc split manifest. Thêm `prepare_only=true` nếu chỉ muốn chuẩn bị dữ liệu.)*

### Đánh giá Val / Test, Biển nhỏ và Xuất báo cáo HTML

```bash
# Đánh giá tổng thể trên Val (đổi evaluation.split=test để chấm Test độc lập; ví dụ với YOLOv8s tốt nhất)
python evaluate.py \
  'analysis.checkpoint=wandb://ducholmes-vietnam-national-university-hanoi/Traffic Sign/run_tjb64i3d_model:v1' \
  analysis.run_dir=outputs/runs/yolov8s-best data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/eval_three_way data.split_manifest=splits/train_val_test_v1.json \
  evaluation.split=val evaluation.imgsz=1280 evaluation.tile=480 \
  evaluation.inference.nms_iou=0.80 evaluation.conf=0.45 evaluation.batch_size=1 evaluation.device=0

# Đánh giá biển báo nhỏ (<128, <256, <512, <1024 px² trên ảnh gốc)
python small_evaluate.py \
  'analysis.checkpoint=wandb://ducholmes-vietnam-national-university-hanoi/Traffic Sign/run_tjb64i3d_model:v1' \
  analysis.run_dir=outputs/runs/yolov8s-best data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/eval_three_way data.split_manifest=splits/train_val_test_v1.json \
  small_evaluation.ground_truth=clean data.same_class_merge_iou=0.5 \
  data.annotation_corrections=annotation_patches/cross_class_v1/decisions.csv \
  evaluation.split=val evaluation.imgsz=1280 evaluation.tile=480 \
  evaluation.inference.nms_iou=0.80 evaluation.conf=0.45 evaluation.batch_size=1 evaluation.device=0

# Xuất báo cáo HTML ngoại tuyến (không gồm trọng số và ảnh gốc)
python export_reports.py analysis.run_dir=outputs/runs/yolov8s-best analysis.export_dir=outputs/exports
```

*(Với Faster R-CNN thêm `model=fasterrcnn evaluation.tile=false evaluation.inference.nms_iou=0.75 evaluation.conf=0.25`. Kho còn kèm các script phụ trợ: `tune.py` quét ngưỡng trên Val, `diagnose.py` chẩn đoán 6 loại lỗi, `predict.py` suy luận ảnh public test, `eda.py` và `review_annotations.py` rà soát nhãn.)*

---

## 5. Hướng dẫn chạy Demo video cục bộ

Ứng dụng [demo.py](demo.py) chạy phát hiện biển báo trên video MP4 trực tiếp bằng **OpenVINO FP32** (CPU), không cần FFmpeg hay bộ dữ liệu huấn luyện:

1. **Cài gói demo** *(Python 3.11+)*:
   ```bash
   python -m pip install -r requirements-demo.txt
   ```
2. **Lấy trọng số YOLOv8s tốt nhất (`outputs/demo/model/best.pt`)**:
   - **Cách nhanh (không cần W&B)**: tải [`yolov8s_best.pt`](https://drive.google.com/file/d/1TnynqAaU0zKiMhhkgGEOoZeAgyEuCRzd/view) từ Google Drive và lưu thành `outputs/demo/model/best.pt`.
   - **Hoặc tải từ W&B** *(sau `wandb login`)*:
     ```bash
     python download_demo_model.py "ducholmes-vietnam-national-university-hanoi/Traffic Sign/run_tjb64i3d_model:v1"
     ```
3. **Khởi chạy**:
   ```bash
   python -m streamlit run demo.py --server.address 127.0.0.1 -- --checkpoint outputs/demo/model/best.pt
   ```
   Mở `http://127.0.0.1:8501` và tải lên video MP4 (tối đa 200 MB; có sẵn `demo_sample_video.mp4` trong [Google Drive](https://drive.google.com/drive/folders/194IE2VjVOYkcZzInsPPtJmBgNE0u-RQ2)).

*(Tùy chọn xuất trước OpenVINO FP32/INT8: `python export_demo_openvino.py --checkpoint outputs/demo/model/best.pt --imgsz 1280`.)*

---

## 6. Cấu trúc dự án & Thành viên

```text
├── configs/             # Cấu hình Hydra (config.yaml, model/yolov8*.yaml, model/fasterrcnn.yaml)
├── src/                 # Mã nguồn lõi (dữ liệu, YOLO, Faster R-CNN, đánh giá, chẩn đoán, demo)
├── notebooks/           # Notebook Kaggle: kaggle_yolo_pipeline.ipynb & kaggle_fasterrcnn_pipeline.ipynb
├── splits/              # Phép chia cố định theo tuyến đường (train_val_test_v1.json)
├── annotation_patches/  # Gói rà soát nhãn thủ công (cross_class_v1/decisions.csv)
├── slides/ & assets/    # Slide thuyết trình HTML & ảnh GIF demo
├── train.py, evaluate.py, small_evaluate.py, export_reports.py, demo.py
└── requirements.txt & requirements-demo.txt
```

| Thành viên | MSSV | Đóng góp chính |
|---|---|---|
| **Phan Anh Đức** | `24022297` | Pipeline huấn luyện/đánh giá/chẩn đoán chung, thí nghiệm YOLOv8, demo video, báo cáo & slide |
| **Đỗ Hoàng Minh** | `24022399` | Tiền xử lý letterbox, cài đặt & huấn luyện Faster R-CNN v2, báo cáo & slide |
| **Nguyễn Tiến Ngọc Khánh** | `24022363` | Khám phá dữ liệu (EDA), phát hiện xung đột nhãn, lọc nhãn hai tầng & rà soát thủ công |
