"""Run with: streamlit run demo.py -- --checkpoint outputs/demo/model/best.pt"""

import argparse
from pathlib import Path
from uuid import uuid4

import streamlit as st

from src.video_demo import VideoJob, VideoOptions, require_ffmpeg, resolve_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/demo/model/best.pt")
    args = parser.parse_args()
    st.set_page_config(page_title="Traffic Sign Demo", page_icon="🚦", layout="wide")
    st.title("🚦 Nhận diện biển báo giao thông")
    st.caption("Upload video để xem dự đoán trong lúc xử lý. Tốc độ phụ thuộc máy; kết quả không có âm thanh.")
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        st.error(f"Không tìm thấy checkpoint: {checkpoint}. Hãy chạy download_demo_model.py trước.")
        return
    try:
        ffmpeg = require_ffmpeg()
        import torch
        from ultralytics import YOLO
    except (ImportError, RuntimeError) as error:
        st.error(str(error))
        return

    job = st.session_state.get("video_job")
    busy = job is not None and job.thread.is_alive()
    upload = st.file_uploader("Chọn video MP4 (tối đa 200 MB)", type=["mp4"], disabled=busy)
    confidence = st.slider("Confidence", 0.01, 0.99, 0.25, 0.01, disabled=busy)
    with st.expander("Cài đặt nâng cao"):
        devices = ["Auto", "CPU"] + (["CUDA"] if torch.cuda.is_available() else [])
        requested = st.selectbox("Thiết bị", devices, disabled=busy)
        device = resolve_device(requested, torch.cuda.is_available())
        imgsz = st.selectbox("Kích thước inference", [320, 640, 960, 1280], index=1, disabled=busy)
        stride = st.selectbox("Xử lý mỗi N frame", [1, 2, 3, 5], disabled=busy,
                              help="N lớn hơn giảm số frame cần xử lý. Video đầu ra giảm FPS tương ứng.")
        labels = st.checkbox("Hiện tên lớp", value=True, disabled=busy)
        show_confidence = st.checkbox("Hiện confidence trên box", value=True, disabled=busy)
        line_width = st.slider("Độ dày bounding box", 1, 5, 2, disabled=busy)

    key = (str(checkpoint), checkpoint.stat().st_mtime_ns, device)
    try:
        if st.session_state.get("model_key") != key:
            if busy:
                st.error("Chờ lượt xử lý hiện tại kết thúc trước khi đổi checkpoint.")
                return
            with st.spinner("Đang tải model local…"):
                st.session_state.demo_model = YOLO(str(checkpoint))
                st.session_state.model_key = key
        model = st.session_state.demo_model
        names = model.names
    except Exception as error:
        st.error(f"Không tải được model: {error}")
        return
    with st.expander("Lọc lớp biển báo"):
        selected = st.multiselect("Các lớp cần nhận diện", list(names), default=list(names),
                                  format_func=lambda value: f"{value}: {names[value]}", disabled=busy)
        if not selected:
            st.caption("Chưa chọn lớp nào: kết quả chỉ hiện khung hình gốc.")

    if st.button("Chạy", type="primary", disabled=busy or upload is None):
        if upload.size > 200 * 1024 * 1024:
            st.error("Video vượt quá giới hạn 200 MB.")
        else:
            directory = Path("outputs/demo/jobs") / uuid4().hex
            try:
                directory.mkdir(parents=True)
                source = directory / "input.mp4"
                source.write_bytes(upload.getbuffer())
                options = VideoOptions(confidence, imgsz, device, stride, tuple(selected),
                                       labels, show_confidence, line_width)
                job = VideoJob(model, source, directory, options, ffmpeg)
                st.session_state.video_job = job
                job.start()
                st.rerun()
            except Exception as error:
                st.error(f"Không bắt đầu được lượt xử lý: {error}")

    if job is not None:
        left, right = st.columns(2)
        with left:
            st.subheader("Video gốc")
            st.video(str(job.source))
    else:
        right = st.container()

    @st.fragment(run_every=0.1 if busy else None)
    def monitor():
        if job is None:
            if upload is not None:
                st.video(upload)
            return
        state = job.snapshot()
        alive = job.thread.is_alive()
        if st.button("Dừng", disabled=not alive or job.cancel.is_set()):
            job.stop()
        if job.cancel.is_set() and alive:
            st.info("Đang dừng… chờ lần dự đoán hiện tại kết thúc.")
        st.subheader("Video nhận diện")
        if state["status"] == "complete" and not alive:
            st.video(state["output"], autoplay=True, muted=True)
        elif state["preview"] is not None:
            st.image(state["preview"], use_container_width=True)
        else:
            st.info("Đang chờ frame đầu tiên…")
        total = state["total_frames"]
        progress = min(state["read_frames"] / total, 1.0) if total else 0.0
        st.progress(progress, text=f"{state['read_frames']} / {total or '?'} frame nguồn")
        st.caption(f"Đã dự đoán: {state['processed_frames']} frame · {state['fps']:.1f} FPS xử lý · {state['elapsed']:.1f} giây")
        if state["status"] == "encoding":
            st.info("Đang mã hóa video H.264…")
        elif state["status"] == "error":
            st.error(state["error"])
        elif state["status"] == "cancelled":
            st.warning("Đã dừng. Bạn có thể đổi thiết lập và chạy lại từ đầu.")
        elif state["status"] == "complete" and not alive:
            st.success("Đã hoàn tất — xem video trực tiếp phía trên.")
        if busy and not alive:
            st.rerun()

    with right:
        monitor()


if __name__ == "__main__":
    main()
