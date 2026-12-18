# Phát hiện biển báo giao thông Việt Nam (ZA Traffic 2020)

> **Liên kết nhanh:** [Bộ dữ liệu Kaggle (`ducmonday/zalo-traffic-sign`)](https://www.kaggle.com/datasets/ducmonday/zalo-traffic-sign) · [Weights & Biases (Nhật ký & Artifacts)](https://wandb.ai/ducholmes-vietnam-national-university-hanoi/Traffic%20Sign) · [Google Drive (Báo cáo PDF, Slide, Trọng số `best.pt`, Demo)](https://drive.google.com/drive/folders/194IE2VjVOYkcZzInsPPtJmBgNE0u-RQ2)

Repository bài tập lớn môn **Học sâu (AIT3001 — Nhóm 6)** đối sánh có kiểm soát hai họ mô hình phát hiện đối tượng trên bộ dữ liệu **Zalo AI Challenge 2020 (ZA Traffic 2020)**:

- **YOLOv8** (`yolov8` / YOLOv8s, `yolov8m`, `yolov8l`) một giai đoạn trên Ultralytics `8.4.204`.
- **Faster R-CNN ResNet-50-FPN v2** (`fasterrcnn`) hai giai đoạn trên TorchVision.

Toàn bộ cấu hình thí nghiệm được quản lý bằng **Hydra** (`configs/`), huấn luyện GPU trên **Kaggle**, lưu nhật ký và checkpoint/artifact trên **[Weights & Biases (W&B)](https://wandb.ai/ducholmes-vietnam-national-university-hanoi/Traffic%20Sign)**, xuất báo cáo HTML ngoại tuyến và đi kèm ứng dụng minh họa phát hiện biển báo trên video hành trình cục bộ bằng **Streamlit + OpenVINO**.

<p align="center">
  <img src="assets/demo.gif" alt="Demo phát hiện biển báo giao thông Việt Nam bằng YOLOv8s OpenVINO FP32" width="760" />
  <br />
  <em>Minh họa suy luận thực tế trên video camera hành trình Việt Nam bằng YOLOv8s (OpenVINO FP32, 1280 px, conf = 0.45).</em>
</p>

---

## Mục lục

1. [Tài nguyên tải ngoài (Dữ liệu, Trọng số, Slide, Báo cáo)](#tài-nguyên-tải-ngoài)
2. [Kết quả chính](#kết-quả-chính)
3. [Cấu trúc dự án](#cấu-trúc-dự-án)
4. [Hướng dẫn cài đặt](#1-hướng-dẫn-cài-đặt)
5. [Hướng dẫn tải và chuẩn bị dữ liệu](#2-hướng-dẫn-tải-và-chuẩn-bị-dữ-liệu)
6. [Hướng dẫn huấn luyện và tái tạo bảng kết quả chính](#3-hướng-dẫn-huấn-luyện-và-tái-tạo-bảng-kết-quả-chính)
7. [Hướng dẫn đánh giá, phân tích và xuất báo cáo](#4-hướng-dẫn-đánh-giá-phân-tích-và-xuất-báo-cáo)
8. [Ứng dụng demo video cục bộ (Streamlit + OpenVINO)](#5-ứng-dụng-demo-video-cục-bộ-streamlit--openvino)
9. [Thành viên thực hiện](#6-thành-viên-thực-hiện)

---

## Tài nguyên tải ngoài

Theo yêu cầu môn học, kho GitHub **không lưu dữ liệu lớn hay trọng số mô hình lớn**; toàn bộ dữ liệu và sản phẩm đi kèm được cung cấp qua liên kết ngoài:

| Tài nguyên | Nguồn tải | Ghi chú |
|---|---|---|
| **Bộ dữ liệu ZA Traffic 2020** (4 500 ảnh train + public test) | [Kaggle: `ducmonday/zalo-traffic-sign`](https://www.kaggle.com/datasets/ducmonday/zalo-traffic-sign) | Dùng trực tiếp trên Kaggle Notebook hoặc tải về qua Kaggle CLI |
| **Nhật ký thí nghiệm & Model Artifacts (W&B)** | [W&B Project: `Traffic Sign`](https://wandb.ai/ducholmes-vietnam-national-university-hanoi/Traffic%20Sign) | Toàn bộ log huấn luyện, biểu đồ loss/mAP và model artifact của YOLOv8 & Faster R-CNN v2 |
| **Thư mục Google Drive nhóm** *(báo cáo, slide, trọng số demo, video mẫu, mã LaTeX)* | [Google Drive: `AIT3001_Nhom06_DeTai01_Traffic_Sign_Detection`](https://drive.google.com/drive/folders/194IE2VjVOYkcZzInsPPtJmBgNE0u-RQ2) | Chứa `Nhom06_DeTai01.pdf`, `traffic_sign_slides.html`, `Nhom06_DeTai01_Slides.pdf`, `best.pt` (YOLOv8s demo), `demo_sample_video.mp4` và `Traffic_Sign_Overleaf.zip` |
| **Slide thuyết trình HTML** | [slides/index.html](slides/index.html) *(hoặc bản độc lập trên Drive)* | Hỗ trợ trình chiếu trực tiếp trên trình duyệt (`←`/`→`, phím `G` xem tổng quan, `Ctrl+P` in PDF) |

---

## Kết quả chính

### Đối sánh trên tập Val (486 ảnh) và tập Test độc lập (401 ảnh)

Tất cả mô hình sử dụng chung phép chia cố định theo tuyến đường (`splits/train_val_test_v1.json`: 27 tuyến train / 5 tuyến val / 6 tuyến test) để tránh rò rỉ khung hình liên tiếp. Ngưỡng được chọn trên tập Val và giữ cố định khi chấm trên tập Test độc lập (đơn vị `%`):

| Mô hình và cấu hình | Val mAP@0.5 | Val mAP@0.5:0.95 | Test mAP@0.5 | Test mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| YOLOv8s baseline (`640 px`, không tiling, không HSV, NMS `0.75`) | 44.56 | 26.62 | 40.49 | 24.62 |
| Faster R-CNN v2 tốt nhất (`1280 px`, anchor `[16..256]`, lọc nhãn, HSV, NMS `0.75`) | 80.99 | 52.36 | 77.19 | 49.82 |
| **YOLOv8s cải tiến tốt nhất** (`1280 px`, tiling `480`, lọc nhãn, HSV, NMS `0.80`) | **86.71** | **58.85** | **79.76** | **54.47** |

### Đánh giá chuyên sâu trên biển báo nhỏ (tập Val, diện tích GT trên ảnh gốc)

| Mô hình | `< 128 px²` mAP@0.5 | `< 128 px²` Recall | `< 1024 px²` mAP@0.5 | `< 1024 px²` mAP@0.5:0.95 | `< 1024 px²` Recall | Tổng lỗi (`< 1024 px²`) |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8s baseline | 11.92% | 12.54% | 39.13% | 19.87% | 43.76% | 534 |
| Faster R-CNN v2 cải tiến | 54.75% | 60.00% | 76.02% | 45.95% | 78.51% | 312 |
| **YOLOv8s cải tiến** | **70.01%** | **72.84%** | **84.47%** | **56.43%** | **85.20%** | **263** |

---

## Cấu trúc dự án

```text
.
├── assets/                   # Ảnh GIF minh họa demo video cho README (demo.gif)
├── configs/                  # Cấu hình Hydra (config.yaml, model/yolov8*.yaml, model/fasterrcnn.yaml)
├── src/                      # Mã nguồn lõi: chuẩn bị dữ liệu, huấn luyện, đánh giá, chẩn đoán, demo
├── splits/                   # Manifest chia tập cố định theo tuyến (train_val_test_v1.json)
├── annotation_patches/       # Gói rà soát nhãn thủ công (cross_class_v1/decisions.csv & manifest)
├── notebooks/                # Notebook chạy trọn luồng trên Kaggle (YOLOv8 & Faster R-CNN)
├── slides/                   # Slide thuyết trình HTML (index.html & assets/)
├── train.py                  # Chuẩn bị dữ liệu (prepare_only=true) và huấn luyện YOLO / Faster R-CNN
├── evaluate.py               # Đánh giá tổng thể từ artifact W&B cố định (val / test)
├── small_evaluate.py         # Đánh giá chuyên sâu biển báo nhỏ (<128, <256, <512, <1024 px²)
├── tune.py                   # Quét ngưỡng NMS IoU và confidence trên tập val
├── diagnose.py               # Chẩn đoán 6 loại lỗi và xuất ảnh minh họa trên tập val
├── predict.py                # Suy luận ảnh tĩnh trên tập public test không nhãn
├── export_reports.py         # Đóng gói báo cáo HTML/CSV/PNG ngoại tuyến (không kèm trọng số)
├── eda.py                    # Khám phá dữ liệu, kiểm tra chồng lấn nhãn và ứng viên IoU thấp
├── review_annotations.py     # Xuất giao diện rà soát nhãn thủ công
├── split_validation.py       # Tái tạo manifest chia tập val/test theo tuyến đường
├── demo.py                   # Ứng dụng minh họa phát hiện biển báo trên video (Streamlit)
├── download_demo_model.py    # Tải artifact model từ W&B cho ứng dụng demo
├── export_demo_openvino.py   # Chuyển đổi trọng số YOLO sang OpenVINO FP32 / INT8
├── requirements.txt          # Thư viện huấn luyện và đánh giá
└── requirements-demo.txt     # Thư viện bổ sung cho ứng dụng demo Streamlit + OpenVINO
```

---

## 1. Hướng dẫn cài đặt

### Yêu cầu hệ thống

- **Python 3.10–3.13** cho huấn luyện, đánh giá và phân tích (ứng dụng demo Streamlit + OpenVINO yêu cầu **Python 3.11+**).
- Huấn luyện GPU khuyến nghị chạy trên **Kaggle** (NVIDIA Tesla T4 16 GB VRAM); nếu chạy GPU cục bộ cần cài bản `torch` và `torchvision` tương thích với CUDA trên máy.

### Cài đặt trên máy cục bộ

```bash
git clone https://github.com/dohoangminh-vn/AIT3001.Group6.traffic.sign.detection.git
cd AIT3001.Group6.traffic.sign.detection

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu chạy thêm ứng dụng demo video cục bộ (Streamlit + OpenVINO):

```bash
python -m pip install -r requirements-demo.txt
```

### Cấu hình Weights & Biases (W&B) *(dùng cho huấn luyện và đánh giá từ artifact)*

Dự án W&B theo dõi toàn bộ các lần chạy của nhóm: <https://wandb.ai/ducholmes-vietnam-national-university-hanoi/Traffic%20Sign>

**Không lưu API key trong file YAML, mã nguồn, notebook hay Git.**

- **Trên máy cục bộ**: chạy `wandb login` hoặc đặt biến môi trường `WANDB_API_KEY`.
- **Trên Kaggle**: bật **Internet**, chọn **GPU**, và cấp quyền **Kaggle Secret** mang tên `WANDB_API_KEY` trong notebook.
- *(Chạy ứng dụng demo cục bộ với tệp `best.pt` tải từ Google Drive **không** cần tài khoản W&B.)*

### Kiểm tra cài đặt (tùy chọn)

```bash
python -m unittest discover -s tests -v
```

*(Bộ unit test kiểm tra dữ liệu tổng hợp, khớp hộp bao, provenance, giả lập artifact và xuất báo cáo; không thay thế kiểm thử VRAM/W&B thực tế trên GPU Kaggle.)*

---

## 2. Hướng dẫn tải và chuẩn bị dữ liệu

### 2.1. Tải bộ dữ liệu ZA Traffic 2020

Bộ dữ liệu gốc ZA Traffic 2020 được đóng gói trên Kaggle tại:
`https://www.kaggle.com/datasets/ducmonday/zalo-traffic-sign`

- **Cách 1 — Dùng trực tiếp trên Kaggle (khuyến nghị)**:
  Mở [notebooks/kaggle_pipeline.ipynb](notebooks/kaggle_pipeline.ipynb) hoặc [notebooks/kaggle_fasterrcnn_pipeline.ipynb](notebooks/kaggle_fasterrcnn_pipeline.ipynb), chọn **Add Input → Datasets** và thêm `ducmonday/zalo-traffic-sign`. Đường dẫn gốc mặc định trên Kaggle là:
  `/kaggle/input/datasets/ducmonday/zalo-traffic-sign/za_traffic_2020`

- **Cách 2 — Tải về máy cục bộ bằng Kaggle CLI**:
  ```bash
  python -m pip install kaggle
  kaggle datasets download -d ducmonday/zalo-traffic-sign -p archive --unzip
  ```
  *(Cần tệp chứng thực Kaggle API `~/.kaggle/kaggle.json` hoặc biến môi trường tương ứng của Kaggle CLI.)*

Sau khi giải nén, giữ nguyên thư mục nguồn (`data.root`, ví dụ `archive/za_traffic_2020`) ở chế độ **chỉ đọc** với cấu trúc:

```text
za_traffic_2020/
├── traffic_train/
│   ├── annotation.csv
│   └── images/
└── traffic_public_test/
    └── images/
```

### 2.2. Chuẩn bị dữ liệu, lọc nhãn hai tầng và chia tập cố định

Bước chuẩn bị luôn giữ thư mục nguồn chỉ đọc, tự kiểm tra tọa độ, ghi mã băm SHA-256 và danh sách ảnh theo tập vào `split.json`. **Mỗi khi thay đổi CSV nguồn, seed, chính sách lọc nhãn hoặc manifest chia tập, hãy dùng một `data.prepared_dir` mới.**

Phép chia cố định theo tuyến đường và gói sửa nhãn đã lưu sẵn trong repository:
- `splits/train_val_test_v1.json`: **3 613 ảnh train (27 tuyến)**, **486 ảnh val (5 tuyến)** và **401 ảnh test độc lập (6 tuyến)**.
- `annotation_patches/cross_class_v1/decisions.csv` (và `decisions.manifest.json`): gói quyết định rà soát thủ công các ca xung đột nhãn và IoU thấp.

Chuẩn bị dữ liệu gốc (chỉ khử bản ghi trùng khít, dùng cho mốc baseline):

```bash
python train.py prepare_only=true \
  data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/za_traffic_exact \
  data.split_manifest=splits/train_val_test_v1.json
```

Chuẩn bị dữ liệu đã lọc hai tầng (gộp tự động cùng lớp ở `IoU >= 0.5` + áp dụng gói rà soát thủ công `cross_class_v1`):

```bash
python train.py prepare_only=true \
  data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/za_traffic_clean_iou050_review_v1 \
  data.split_manifest=splits/train_val_test_v1.json \
  data.same_class_merge_iou=0.5 \
  data.annotation_corrections=annotation_patches/cross_class_v1/decisions.csv
```

### 2.3. Tái tạo split, EDA và rà soát nhãn thủ công (tùy chọn)

- Tái tạo tệp chia tập sang đường dẫn mới (không ghi đè tệp cũ):
  ```bash
  python split_validation.py \
    --data-root /path/to/za_traffic_2020 \
    --source-split annotation_patches/cross_class_v1/decisions.manifest.json \
    --test-fraction 0.5 --seed 42 --output /new/path/split.json
  ```
- Chạy EDA trên nhãn đã lọc và quét ứng viên `IoU < 0.5` (theo `IoS` và khoảng cách tâm chuẩn hóa):
  ```bash
  python eda.py \
    --data-root /path/to/za_traffic_2020 \
    --annotation-csv data/za_traffic_clean_iou050_review_v1/effective_annotations.csv \
    --output-dir outputs/eda_clean --inspect-low-iou

  python visualize_image.py 10011 \
    --data-root /path/to/za_traffic_2020 \
    --annotation-csv data/za_traffic_clean_iou050_review_v1/effective_annotations.csv \
    --output outputs/review_clean_10011.png
  ```
- Xuất báo cáo rà soát nhãn thủ công (`keep`, `delete`, `relabel` sang `new_category_id` từ `1–7`):
  ```bash
  python review_annotations.py \
    --data-root /path/to/za_traffic_2020 \
    --prepared-dir data/za_traffic_clean_iou050 \
    --patch-dir annotation_patches/cross_class_v1 \
    --output-dir outputs/annotation_review/cross_class_v1 --iou 0.5
  ```

---

## 3. Hướng dẫn huấn luyện và tái tạo bảng kết quả chính

Khuyến nghị chạy trọn luồng trên GPU Kaggle bằng hai notebook đã dựng sẵn (hỗ trợ tách phiên huấn luyện và phiên đánh giá):

- **Nhánh YOLOv8** (baseline + cải tiến): [notebooks/kaggle_pipeline.ipynb](notebooks/kaggle_pipeline.ipynb)
- **Nhánh Faster R-CNN ResNet-50-FPN v2**: [notebooks/kaggle_fasterrcnn_pipeline.ipynb](notebooks/kaggle_fasterrcnn_pipeline.ipynb)

### Tóm tắt cấu hình tái tạo 3 mô hình trong bảng kết quả chính

| Cấu hình | Notebook Kaggle | Tham số CLI chính (`train.py`) | Đánh giá (`evaluate.py`) |
|---|---|---|---|
| **YOLOv8s baseline** | `kaggle_pipeline.ipynb` | `model=yolov8 data.image_size=640 augmentation.enabled=false model.train_args.tile=false` (dữ liệu `za_traffic_exact`) | `evaluation.imgsz=640 evaluation.tile=false evaluation.inference.nms_iou=0.75 evaluation.conf=0.25` |
| **YOLOv8s cải tiến tốt nhất** | `kaggle_pipeline.ipynb` | `model=yolov8 data.image_size=1280 model.train_args.tile=480 augmentation.enabled=true` (dữ liệu đã lọc hai tầng) | `evaluation.imgsz=1280 evaluation.tile=480 evaluation.inference.nms_iou=0.80 evaluation.conf=0.45` |
| **Faster R-CNN v2 tốt nhất** | `kaggle_fasterrcnn_pipeline.ipynb` | `model=fasterrcnn data.image_size=1280 'model.anchor_sizes=[16,32,64,128,256]' model.batch_size=4 augmentation.enabled=true` (dữ liệu đã lọc hai tầng) | `evaluation.imgsz=1280 evaluation.tile=false evaluation.inference.nms_iou=0.75 evaluation.conf=0.25` |

### 3.1. Huấn luyện YOLOv8 qua CLI

Hỗ trợ `model=yolov8` (YOLOv8s), `model=yolov8m`, `model=yolov8l`. Tùy chọn tiling của Ultralytics (`model.train_args.tile`) mặc định tắt (`false`) và nhận kích thước ô nguyên dương (`480` hoặc `640`).

**Mốc baseline YOLOv8s** (640 px, nhãn gốc khử trùng khít, tắt tăng cường):

```bash
python train.py \
  model=yolov8 \
  data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/za_traffic_exact \
  data.split_manifest=splits/train_val_test_v1.json \
  output_dir=outputs/runs \
  tracking.name=baseline-yolov8s \
  tracking.mode=online \
  augmentation.enabled=false \
  model.batch_size=16 \
  model.epochs=50
```

**YOLOv8s cải tiến tốt nhất** (1280 px, tiling 480, nhãn lọc hai tầng, tăng cường màu HSV bảo toàn hướng):

```bash
python train.py \
  model=yolov8 \
  data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/za_traffic_clean_iou050_review_v1 \
  data.split_manifest=splits/train_val_test_v1.json \
  data.same_class_merge_iou=0.5 \
  data.annotation_corrections=annotation_patches/cross_class_v1/decisions.csv \
  data.image_size=1280 \
  model.train_args.tile=480 \
  augmentation.enabled=true \
  output_dir=outputs/runs \
  tracking.name=yolov8s-1280-tile480-clean-hsv \
  tracking.mode=online
```

*(Giảm `model.batch_size` nếu thiếu VRAM. Khi kết thúc, `train.py` tải `best.pt` kèm ngữ cảnh chạy lên W&B và in URI cố định `wandb://<entity>/<project>/run_<id>_model:vN` để dùng ở bước đánh giá.)*

### 3.2. Huấn luyện Faster R-CNN ResNet-50-FPN v2 qua CLI

Faster R-CNN dùng letterbox căn giữa, tăng cường `RandomHSV` trên tập train (`hsv_h=0.015`, `hsv_s=0.2`, `hsv_v=0.4`, tắt biến đổi hình học), tối ưu AdamW kèm warmup 3 epoch + cosine 17 epoch, chạy trên **1 GPU** và giữ `tile=false` trên nhánh mã nguồn này:

```bash
python train.py \
  model=fasterrcnn \
  data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/za_traffic_clean_iou050_review_v1 \
  data.split_manifest=splits/train_val_test_v1.json \
  data.same_class_merge_iou=0.5 \
  data.annotation_corrections=annotation_patches/cross_class_v1/decisions.csv \
  data.image_size=1280 \
  'model.anchor_sizes=[16,32,64,128,256]' \
  model.batch_size=4 \
  model.epochs=20 \
  augmentation.enabled=true \
  output_dir=outputs/runs \
  tracking.name=fasterrcnn-1280-a16-clean-hsv \
  tracking.mode=online
```

*(Với `data.image_size=640`, có thể dùng `model.batch_size=16` và anchor mặc định `[32,64,128,256,512]`. Có thể thêm `model.fraction=0.02 model.epochs=2` để chạy smoke test nhanh.)*

### 3.3. Tiếp tục huấn luyện từ checkpoint (Resume — chỉ hỗ trợ YOLO)

```bash
python train.py \
  resume=<entity>/<project>/run_<id>_checkpoint:latest \
  data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/za_traffic_clean_iou050_review_v1
```

---

## 4. Hướng dẫn đánh giá, phân tích và xuất báo cáo

Mọi bước sau huấn luyện chạy từ URI model artifact cố định trên W&B (`analysis.checkpoint=wandb://<entity>/<project>/run_<id>_model:vN`), tự kiểm tra tính khớp giữa checkpoint, CSV nguồn, chính sách nhãn và tập train.

- **Quy ước đánh giá trong mã nguồn**:
  - `evaluate.py` tính `mAP@0.5` và `mAP@0.5:0.95` tại ngưỡng tin cậy `0.001` (với YOLO xuất tách biệt Ultralytics AP gốc và COCO AP bổ sung; với Faster R-CNN dùng COCO AP).
  - Precision, Recall và F1 vận hành tính tại `evaluation.conf` (mặc định `0.25`) và ngưỡng khớp `evaluation.match_iou=0.5`, tách biệt với ngưỡng NMS `evaluation.inference.nms_iou`.

### 4.1. Đánh giá tổng thể trên tập Val và Test độc lập (`evaluate.py`)

```bash
# Đánh giá trên tập val (ví dụ với YOLOv8s cải tiến; đổi evaluation.split=test để chấm tập test độc lập)
python evaluate.py \
  'analysis.checkpoint=wandb://<entity>/<project>/run_<id>_model:vN' \
  analysis.run_dir=outputs/runs/<run-name> \
  data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/eval_three_way \
  data.split_manifest=splits/train_val_test_v1.json \
  evaluation.split=val \
  evaluation.imgsz=1280 \
  evaluation.tile=480 \
  evaluation.inference.nms_iou=0.80 \
  evaluation.conf=0.45 \
  evaluation.batch_size=1 evaluation.workers=0 evaluation.device=0 evaluation.amp=true
```

- Để chấm **tập test độc lập**, giữ nguyên toàn bộ thông số và chỉ đổi `evaluation.split=test`.
- Với **Faster R-CNN**, đặt `evaluation.tile=false`, `evaluation.inference.nms_iou=0.75`, `evaluation.conf=0.25`.
- Mặc định `evaluation.ground_truth=artifact` giữ đúng bộ nhãn lúc huấn luyện. Để chấm lại mô hình huấn luyện trên nhãn gốc (như baseline) bằng bộ nhãn đã lọc hai tầng, bổ sung:
  ```bash
  evaluation.ground_truth=clean \
  data.same_class_merge_iou=0.5 \
  data.annotation_corrections=annotation_patches/cross_class_v1/decisions.csv \
  data.split_manifest=splits/train_val_test_v1.json
  ```

### 4.2. Đánh giá chuyên sâu biển báo nhỏ (`small_evaluate.py`)

Đo `mAP@0.5`, `mAP@0.5:0.95` và Recall vận hành theo các ngưỡng diện tích tích lũy `<128`, `<256`, `<512`, `<1024 px²` trên ảnh gốc (kèm biểu đồ recall theo các khoảng kích thước rời và bộ ảnh 6 loại lỗi):

```bash
python small_evaluate.py \
  'analysis.checkpoint=wandb://<entity>/<project>/run_<id>_model:vN' \
  analysis.run_dir=outputs/runs/<run-name> \
  data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/eval_three_way \
  data.split_manifest=splits/train_val_test_v1.json \
  small_evaluation.ground_truth=clean \
  data.same_class_merge_iou=0.5 \
  data.annotation_corrections=annotation_patches/cross_class_v1/decisions.csv \
  evaluation.split=val evaluation.imgsz=1280 evaluation.tile=480 \
  evaluation.inference.nms_iou=0.80 evaluation.conf=0.45 \
  evaluation.device=0 evaluation.batch_size=1
```

Để so sánh trực tiếp cùng 6 ảnh mẫu cố định với mô hình baseline đã chạy trước đó, thêm `small_evaluation.sample_manifest=/path/to/baseline/sample_manifest.json` hoặc `small_evaluation.compare_to=/path/to/baseline/attempt`.

### 4.3. Tinh chỉnh ngưỡng, chẩn đoán lỗi và suy luận ảnh tĩnh (tùy chọn)

- **Tinh chỉnh ngưỡng (`tune.py`)** — chỉ chạy trên tập `val` (quét NMS IoU theo `map50_95`, sau đó quét confidence theo `f1`; kết quả là *validation-selected*, không phải hiệu năng tập test):
  ```bash
  python tune.py \
    'analysis.checkpoint=wandb://<entity>/<project>/run_<id>_model:vN' \
    analysis.run_dir=outputs/runs/<run-name> \
    data.root=/path/to/za_traffic_2020 \
    data.prepared_dir=data/eval_three_way \
    data.split_manifest=splits/train_val_test_v1.json \
    tuning.nms_iou.metric=map50_95 \
    tuning.conf.metric=f1 \
    tuning.batch_size=1
  ```
- **Chẩn đoán lỗi (`diagnose.py`)** — chạy trên tập `val`, tách 6 loại lỗi và xuất `class_error_summary.csv`, `errors.csv`, `class_confusions.csv`, `error_examples.csv`:
  ```bash
  python diagnose.py \
    'analysis.checkpoint=wandb://<entity>/<project>/run_<id>_model:vN' \
    analysis.run_dir=outputs/runs/<run-name> \
    data.root=/path/to/za_traffic_2020 \
    data.prepared_dir=data/eval_three_way \
    data.split_manifest=splits/train_val_test_v1.json \
    diagnostic.batch_size=1 diagnostic.conf=0.45
  ```
- **Suy luận ảnh tĩnh trên public test (`predict.py`)**: xuất ảnh dự đoán trực quan cho tập `traffic_public_test/images/` không nhãn (không tính mAP và không phải luồng video).

### 4.4. Xuất báo cáo HTML ngoại tuyến (`export_reports.py`)

```bash
python export_reports.py \
  analysis.run_dir=outputs/runs/<run-name> \
  analysis.export_dir=outputs/exports
```

Giải nén tệp `<run-name>-reports-<export-id>.zip` và mở `index.html` trên trình duyệt bất kỳ (không cần máy chủ, Internet, Python hay bộ dữ liệu; tệp ZIP đã loại trừ trọng số và ảnh gốc).

---

## 5. Ứng dụng demo video cục bộ (Streamlit + OpenVINO)

Ứng dụng [demo.py](demo.py) cho phép tải lên video MP4 camera hành trình và hiển thị phát hiện biển báo giao thông theo từng khung hình trên máy cá nhân, không cần FFmpeg hay bộ dữ liệu huấn luyện.

1. **Cài đặt gói demo** (trên **Python 3.11+**):
   ```bash
   python -m pip install -r requirements-demo.txt
   ```
2. **Tải trọng số YOLOv8s (`best.pt`)**:
   - **Cách 1 — Tải từ Google Drive (nhanh nhất, không cần tài khoản W&B)**: tải `best.pt` từ [thư mục Google Drive nhóm](https://drive.google.com/drive/folders/194IE2VjVOYkcZzInsPPtJmBgNE0u-RQ2) và đặt tại `outputs/demo/model/best.pt`.
   - **Cách 2 — Tải từ W&B artifact** (sau khi `wandb login`):
     ```bash
     python download_demo_model.py "ducholmes-vietnam-national-university-hanoi/Traffic Sign/run_9rjnfo3y_model:v1"
     ```
3. **Khởi chạy ứng dụng Streamlit** (mặc định dùng **OpenVINO FP32** trên CPU; có thể chuyển sang **PyTorch** hoặc **OpenVINO INT8** trong *Cài đặt nâng cao → Backend*):
   ```bash
   python -m streamlit run demo.py --server.address 127.0.0.1 -- --checkpoint outputs/demo/model/best.pt
   ```
   Mở `http://127.0.0.1:8501`, tải lên video MP4 (tối đa 200 MB; có thể dùng `demo_sample_video.mp4` trên Google Drive).
4. *(Tùy chọn)* Chuyển đổi trước mô hình sang OpenVINO FP32 hoặc INT8:
   ```bash
   # OpenVINO FP32 (không cần dữ liệu hiệu chuẩn)
   python export_demo_openvino.py --checkpoint outputs/demo/model/best.pt --imgsz 1280

   # OpenVINO INT8 (cần tập huấn luyện chuẩn bị sẵn và NNCF cho bước hiệu chuẩn)
   python export_demo_openvino.py --precision int8 --data data/za_traffic_clean_iou050/data.yaml
   ```

**Lưu ý vận hành demo**:
- `.streamlit/config.toml` tắt `runner.postScriptGC` để tránh độ trễ thu gom rác ~142 ms của Streamlit 1.58 mỗi chu kỳ làm mới; nếu chạy ngoài thư mục dự án, thêm `--runner.postScriptGC false` trước dấu `--`.
- `requirements-demo.txt` ghim `starlette==0.49.3` tương thích với `streamlit==1.58.0`; nếu gặp lỗi ASGI khi hiển thị ảnh/video, dừng server và cài lại `requirements-demo.txt`.

---

## 6. Thành viên thực hiện

| Thành viên | Mã sinh viên | Đóng góp chính |
|---|---|---|
| **Phan Anh Đức** | `24022297` | Quy trình huấn luyện, đánh giá và chẩn đoán dùng chung; thí nghiệm YOLOv8; ứng dụng demo video; hỗ trợ EDA, lọc nhãn, báo cáo và slide |
| **Đỗ Hoàng Minh** | `24022399` | Tiền xử lý letterbox và cài đặt, huấn luyện các cấu hình Faster R-CNN v2; biên soạn báo cáo và slide |
| **Nguyễn Tiến Ngọc Khánh** | `24022363` | Khám phá dữ liệu (EDA), phát hiện nhiễu/xung đột nhãn, lọc nhãn hai tầng và rà soát thủ công |
