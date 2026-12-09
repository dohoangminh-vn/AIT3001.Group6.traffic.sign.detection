"""Run with: streamlit run demo.py -- --checkpoint outputs/demo/model/best.pt"""

import argparse
import time
from pathlib import Path
from uuid import uuid4

import streamlit as st

from src.video_demo import PreviewRefresh, VideoJob, VideoOptions, idle_preview, resolve_device
from src.demo_model import load_demo_model


STYLE = """
<style>
.stMainBlockContainer { max-width: 1320px; padding-top: 4rem; padding-bottom: 2rem; }
[data-testid="stSidebar"] { border-right: 1px solid #8296aa33; }
h1 { font-size: clamp(1.65rem, 3vw, 2.3rem) !important; letter-spacing: -0.04em; }
.demo-eyebrow { color: #087f8c; font-size: .75rem; font-weight: 700;
                letter-spacing: .16em; margin-bottom: .35rem; }
[data-testid="stMetric"] { background: var(--secondary-background-color); border: 1px solid #8296aa33;
    border-radius: 12px; padding: .8rem 1rem; }
[data-testid="stMetricValue"] { font-size: 1.65rem; }
.st-key-live-stage { border-radius: 14px; overflow: hidden; background: #101417;
    border: 1px solid #263640; box-shadow: 0 8px 28px #10203012; }
.st-key-live-stage [data-testid="stImage"] { margin: 0; }
.st-key-live-stage img { display: block; width: 100%; height: auto; }
button[kind="primary"] { background: #087f8c; border-color: #087f8c; }
@media (max-width: 640px) {
    .stMainBlockContainer { padding: 3.75rem 1rem 1rem; }
    [data-testid="stMetric"] { padding: .5rem; }
}
</style>
"""


def start_job(model, upload, options):
    """Persist this upload once and start an independent live playback worker."""
    if upload.size > 200 * 1024 * 1024:
        raise ValueError("Video vượt quá giới hạn 200 MB.")
    directory = Path("outputs/demo/jobs") / uuid4().hex
    directory.mkdir(parents=True)
    source = directory / "input.mp4"
    source.write_bytes(upload.getbuffer())
    job = VideoJob(model, source, directory, options)
    job.start()
    return job


class LiveDisplay:
    """Update persistent placeholders; timers do not redraw unchanged images."""

    def __init__(self, image, metrics, progress, caption, message):
        self.image = image
        self.metrics = metrics
        self.progress = progress
        self.caption = caption
        self.message = message
        self.refresh = PreviewRefresh()

    def seed(self, state):
        """Every full rerun rebuilds placeholders from this job's latest snapshot."""
        preview = state["preview"] if state else None
        self.image.image(preview if preview is not None else idle_preview(),
                         width="stretch", output_format="JPEG")
        self.refresh.preview_seq = state["preview_seq"] if preview is not None else 0

    def render(self, state, *, alive, cancelling, start_error=None):
        image_changed, stats_changed = self.refresh.changes(
            state, alive=alive, cancelling=cancelling, now=time.monotonic())
        if image_changed:
            self.image.image(state["preview"], width="stretch", output_format="JPEG")
        if not stats_changed:
            return
        self.metrics[0].metric("FPS detection", f"{state['fps']:.1f}" if state else "—")
        self.metrics[1].metric("FPS nguồn", f"{state['source_fps']:.1f}" if state else "—")
        self.metrics[2].metric("Suy luận / frame", f"{state['inference_ms']:.0f} ms" if state else "—")
        self.metrics[3].metric("Frame bỏ qua", str(state["dropped_frames"]) if state else "—")
        if state is None:
            self.progress.empty()
            self.caption.empty()
            self.message.info("Chọn Chạy lại từ đầu để thử lại, hoặc upload video khác." if start_error
                              else "Sẵn sàng · Upload video MP4 ở thanh bên để bắt đầu.")
            return
        duration = state["duration"]
        progress = min(state["position"] / duration, 1.0) if duration else 0.0
        self.progress.progress(progress, text=f"{state['position']:.1f} / {duration:.1f} giây"
                               if duration else f"{state['position']:.1f} giây · Chưa rõ thời lượng")
        self.caption.caption(f"Đã xử lý: {state['processed_frames']} frame · "
                             f"Thời gian chạy: {state['elapsed']:.1f} giây")
        if cancelling and alive:
            self.message.info("Đang dừng… chờ lần suy luận hiện tại kết thúc.")
        elif state["status"] == "error":
            self.message.error(state["error"])
        elif state["status"] == "cancelled":
            self.message.warning("Đã dừng. Bạn có thể đổi thiết lập và chạy lại từ đầu.")
        elif state["status"] == "complete":
            self.message.success("Đã phát hết video. Chọn Chạy lại từ đầu để xem lại.")
        elif state["preview"] is None:
            self.message.info("Đang chuẩn bị frame đầu tiên và khởi động model…")
        else:
            self.message.caption("● Đang nhận diện trực tiếp")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/demo/model/best.pt")
    parser.add_argument("--backend", choices=("openvino", "pytorch"), default="openvino")
    args = parser.parse_args()
    st.set_page_config(page_title="Traffic Sign · Live Demo", page_icon="🚦", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown('<div class="demo-eyebrow">TRAFFIC SIGN DETECTION / LIVE DEMO</div>',
                unsafe_allow_html=True)
    st.title("Nhận diện biển báo giao thông")
    st.caption("Tải video lên để xem nhận diện trực tiếp. Chủ động chọn số frame bỏ qua để giảm tải.")
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        st.error(f"Không tìm thấy checkpoint: {checkpoint}. Hãy chạy download_demo_model.py trước.")
        return
    try:
        import torch
    except ImportError as error:
        st.error(str(error))
        return

    job = st.session_state.get("video_job")
    busy = job is not None and job.thread.is_alive()
    with st.sidebar:
        st.header("Video & thiết lập")
        st.caption("Chọn thiết lập trước khi upload. Video sẽ tự chạy khi tải lên xong.")
        upload = st.file_uploader("Video MP4 · tối đa 200 MB", type=["mp4"], disabled=busy,
                                  key="video_upload")
        confidence = st.slider("Ngưỡng tin cậy", 0.01, 0.99, 0.25, 0.01, disabled=busy)
        skip_frames = st.slider("Bỏ qua giữa hai lần nhận diện (frame)", 0, 29, 0, 1,
                                disabled=busy, key="skip_frames",
                                help="0: nhận diện mọi frame. 2: nhận diện 1 frame rồi bỏ 2 frame. "
                                     "Chỉ bỏ đúng số frame bạn chọn; không tự bỏ thêm khi máy chậm.")
        st.caption(f"Nhận diện mỗi {skip_frames + 1} frame · "
                   "Nếu máy xử lý chậm, video sẽ chạy chậm theo.")
        with st.expander("Cài đặt nâng cao"):
            backend = st.selectbox("Backend", ["openvino", "pytorch"], key="inference_backend",
                                   index=0 if args.backend == "openvino" else 1, disabled=busy,
                                   format_func=lambda value: "OpenVINO FP32" if value == "openvino" else "PyTorch")
            devices = (["CPU"] if backend == "openvino" else
                       ["Auto", "CPU"] + (["CUDA"] if torch.cuda.is_available() else []))
            requested = st.selectbox("Thiết bị", devices, disabled=busy, key="inference_device")
            device = "cpu" if backend == "openvino" else resolve_device(requested, torch.cuda.is_available())
            imgsz = st.selectbox("Kích thước inference", [320, 640, 960, 1280], index=1, disabled=busy)
            labels = st.checkbox("Hiện tên lớp", value=True, disabled=busy)
            show_confidence = st.checkbox("Hiện confidence trên box", value=True, disabled=busy)
            line_width = st.slider("Độ dày bounding box", 1, 5, 2, disabled=busy)

    key = (str(checkpoint), checkpoint.stat().st_mtime_ns, device, backend,
           imgsz if backend == "openvino" else None)
    try:
        if st.session_state.get("model_key") != key:
            if busy:
                st.error("Chờ lượt xử lý hiện tại kết thúc trước khi đổi checkpoint.")
                return
            with st.spinner("Đang chuẩn bị OpenVINO FP32 (lần đầu cần chuyển đổi model)…"
                            if backend == "openvino" else "Đang tải model local…"):
                st.session_state.demo_model = load_demo_model(checkpoint, backend, imgsz)
                st.session_state.model_key = key
        model = st.session_state.demo_model
        names = model.names
    except Exception as error:
        st.error(f"Không tải được model: {error}")
        return
    with st.sidebar:
        with st.expander("Lọc lớp biển báo"):
            selected = st.multiselect("Các lớp cần nhận diện", list(names), default=list(names),
                                      format_func=lambda value: f"{value}: {names[value]}", disabled=busy)
            if not selected:
                st.caption("Chưa chọn lớp nào: chỉ hiển thị video gốc, FPS detection bằng 0.")
        replay = st.button("Chạy lại từ đầu", type="primary", disabled=busy or upload is None,
                           width="stretch")
        st.divider()
        st.caption(f"{'OpenVINO FP32' if backend == 'openvino' else 'PyTorch'} · "
                   f"{'CUDA' if device == '0' else 'CPU'} · {imgsz} px")
        st.caption("FPS detection là tốc độ nhận diện thực tế, không phải FPS gốc. Video không có âm thanh.")

    # UploadedFile.file_id stays stable across reruns and changes on a new upload,
    # including a second upload of the same file. Avoid hashing/copying 200 MB per tick.
    upload_id = upload.file_id if upload is not None else None
    new_upload = upload_id != st.session_state.get("seen_upload_id")
    if not busy and (replay or (upload is not None and new_upload)):
        st.session_state.seen_upload_id = upload_id
        st.session_state.pop("start_error", None)
        st.session_state.pop("video_job", None)
        job = None
        try:
            options = VideoOptions(confidence=confidence, imgsz=imgsz, device=device,
                                   classes=tuple(selected), labels=labels,
                                   show_confidence=show_confidence, line_width=line_width,
                                   skip_frames=skip_frames, backend=backend)
            st.session_state.video_job = start_job(model, upload, options)
            st.rerun()
        except Exception as error:
            st.session_state.start_error = f"Không bắt đầu được lượt xử lý: {error}"
    elif upload is None and not busy and st.session_state.get("seen_upload_id") is not None:
        st.session_state.seen_upload_id = None
        st.session_state.pop("video_job", None)
        st.session_state.pop("start_error", None)
        job = None

    if st.session_state.get("start_error"):
        st.error(st.session_state.start_error)

    heading, action = st.columns([5, 1])
    with heading:
        st.subheader("Video nhận diện")
    with action:
        if st.button("Dừng", disabled=not busy or job.cancel.is_set(), width="stretch"):
            job.stop()
            st.rerun()

    # Single-element placeholders live outside the fragment: a no-op tick keeps
    # the image on screen, and replacing a frame never accumulates UI elements.
    metrics = [column.empty() for column in st.columns(4)]
    with st.container(key="live-stage"):
        image = st.empty()
    display = LiveDisplay(image, metrics, st.empty(), st.empty(), st.empty())
    display.seed(job.snapshot() if job is not None else None)

    @st.fragment(run_every=1 / 30 if busy else None)
    def monitor():
        state = job.snapshot() if job is not None else None
        alive = job is not None and job.thread.is_alive()
        display.render(state, alive=alive, cancelling=job is not None and job.cancel.is_set(),
                       start_error=st.session_state.get("start_error"))
        if busy and not alive:
            st.rerun()

    monitor()


if __name__ == "__main__":
    main()
