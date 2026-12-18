"""Run with: streamlit run demo.py -- --checkpoint outputs/demo/model/best.pt"""

import argparse
from pathlib import Path
from uuid import uuid4

import streamlit as st

from src.video_demo import VideoJob, VideoOptions, resolve_device
from src.demo_preview import render_preview
from src.demo_model import find_int8_bundle, inspect_int8_bundle, load_demo_model


BACKEND_LABELS = {"openvino": "OpenVINO FP32", "openvino_int8": "OpenVINO INT8", "pytorch": "PyTorch"}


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
.st-key-live-stage iframe { display: block; width: 100%; aspect-ratio: 16 / 9; height: auto !important; border: 0; }
.st-key-live-status { min-height: 70px; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
[data-testid="stMetricLabel"] { min-height: 1.5rem; }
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
    """Render status inside its own slower fragment, separate from the video."""

    def __init__(self, metrics, progress, caption, message):
        self.metrics = metrics
        self.progress = progress
        self.caption = caption
        self.message = message

    def render(self, state, *, alive, cancelling, start_error=None):
        self.metrics[0].metric("FPS video", f"{state['fps']:.1f}" if state else "—")
        self.metrics[1].metric("FPS nguồn", f"{state['source_fps']:.1f}" if state else "—")
        self.metrics[2].metric("Suy luận / frame", f"{state['inference_ms']:.0f} ms" if state else "—")
        displayed = state.get("displayed_frames", state.get("read_frames", 0)) if state else 0
        skipped = state.get("skipped_detections", max(0, displayed - state["processed_frames"])) if state else 0
        self.metrics[3].metric("Frame không detection", str(skipped) if state else "—")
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
        self.caption.caption(f"Đã phát: {displayed} frame · "
                             f"Đã detection: {state['processed_frames']} frame · "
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
    parser.add_argument("--backend", choices=tuple(BACKEND_LABELS), default="openvino")
    parser.add_argument("--int8-model", help="Completed INT8 export directory")
    args = parser.parse_args()
    st.set_page_config(page_title="Traffic Sign · Live Demo", page_icon="🚦", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown('<div class="demo-eyebrow">TRAFFIC SIGN DETECTION / LIVE DEMO</div>',
                unsafe_allow_html=True)
    st.title("Nhận diện biển báo giao thông")
    st.caption("Tải video lên để xem nhận diện trực tiếp. Bỏ detection để giảm tải, video vẫn phát mọi frame.")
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
        skip_enabled = st.checkbox("Bật skip detection", value=False, disabled=busy,
                                   key="skip_detection_enabled")
        configured_detect = st.slider("Số frame detect liên tiếp", 1, 30, 3, 1,
                                     disabled=busy or not skip_enabled, key="detect_block_frames")
        configured_skip = st.slider("Số frame bỏ detection liên tiếp", 1, 29, 3, 1,
                                   disabled=busy or not skip_enabled, key="skip_block_frames",
                                   help="Ví dụ detect 3 / skip 3: nhận diện frame 0, 1, 2; "
                                        "frame 3, 4, 5 vẫn phát nhưng không có box. Sau đó lặp lại.")
        detect_frames = configured_detect if skip_enabled else 1
        skip_frames = configured_skip if skip_enabled else 0
        st.caption("Không skip · Detection mọi frame." if skip_frames == 0 else
                   f"Detect {detect_frames} frame → Skip {skip_frames} frame → Lặp lại. "
                   "Frame skip không hiện box.")
        with st.expander("Cài đặt nâng cao"):
            backend = st.selectbox("Backend", list(BACKEND_LABELS), key="inference_backend",
                                   index=list(BACKEND_LABELS).index(args.backend), disabled=busy,
                                   format_func=BACKEND_LABELS.__getitem__)
            is_openvino = backend.startswith("openvino")
            int8_error, int8_manifest = None, None
            int8_model = args.int8_model
            if backend == "openvino_int8":
                try:
                    int8_model = int8_model or find_int8_bundle(checkpoint)
                    int8_manifest = inspect_int8_bundle(int8_model)
                except ValueError as error:
                    int8_error = error
            devices = (["CPU"] if is_openvino else
                       ["Auto", "CPU"] + (["CUDA"] if torch.cuda.is_available() else []))
            requested = st.selectbox("Thiết bị", devices, disabled=busy, key="inference_device")
            device = "cpu" if is_openvino else resolve_device(requested, torch.cuda.is_available())
            imgsz = st.selectbox("Kích thước inference", [320, 640, 960, 1280], index=3,
                                disabled=busy, key="inference_size")
            labels = st.checkbox("Hiện tên lớp", value=True, disabled=busy)
            show_confidence = st.checkbox("Hiện confidence trên box", value=True, disabled=busy)
            line_width = st.slider("Độ dày bounding box", 1, 5, 2, disabled=busy)

    key = (str(checkpoint), checkpoint.stat().st_mtime_ns, device, backend,
           imgsz if is_openvino else None)
    if backend == "openvino_int8":
        key += (str(int8_model), repr(int8_manifest))
    try:
        if int8_error:
            raise int8_error
        if st.session_state.get("model_key") != key:
            if busy:
                st.error("Chờ lượt xử lý hiện tại kết thúc trước khi đổi checkpoint.")
                return
            with st.spinner("Đang chuẩn bị OpenVINO FP32 (lần đầu cần chuyển đổi model)…"
                            if backend == "openvino" else "Đang tải model local…"):
                st.session_state.demo_model = load_demo_model(
                    checkpoint, backend, imgsz, **({"int8_model": int8_model} if backend == "openvino_int8" else {}))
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
                st.caption("Chưa chọn lớp nào: chỉ hiển thị video gốc, không chạy detection.")
        replay = st.button("Chạy lại từ đầu", type="primary", disabled=busy or upload is None,
                           width="stretch")
        st.divider()
        st.caption(f"{BACKEND_LABELS[backend]} · "
                   f"{'CUDA' if device == '0' else 'CPU'} · {imgsz} px")
        st.caption("FPS video đếm mọi frame preview đã xử lý, kể cả frame skip detection. "
                   "FPS nguồn là thông số của file. Video không có âm thanh.")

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
                                   skip_frames=skip_frames, detect_frames=detect_frames, backend=backend)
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

    # Both fragments own their elements. No timer writes into external
    # placeholders, and the video iframe keeps its canvas across reruns.
    @st.fragment(run_every=1 / 30 if busy else None)
    def video_frame():
        state = job.snapshot() if job is not None else None
        alive = job is not None and job.thread.is_alive()
        stream_id = str(getattr(job, "directory", id(job))) if job else "idle"
        with st.container(key="live-stage"):
            render_preview(state, stream_id)
        if busy and not alive:
            st.rerun()

    @st.fragment(run_every=0.25 if busy else None)
    def video_stats():
        state = job.snapshot() if job is not None else None
        alive = job is not None and job.thread.is_alive()
        metrics = [column.empty() for column in st.columns(4)]
        progress, caption = st.empty(), st.empty()
        with st.container(key="live-status"):
            message = st.empty()
        display = LiveDisplay(metrics, progress, caption, message)
        display.render(state, alive=alive, cancelling=job is not None and job.cancel.is_set(),
                       start_error=st.session_state.get("start_error"))

    video_frame()
    video_stats()


if __name__ == "__main__":
    main()
