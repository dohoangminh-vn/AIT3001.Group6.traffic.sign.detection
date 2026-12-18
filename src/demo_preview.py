"""A stable canvas for live previews, without per-frame HTTP image requests."""

import base64
from functools import lru_cache
from pathlib import Path

import streamlit.components.v1 as components

from src.video_demo import idle_preview


_component = components.declare_component(
    "traffic_live_preview", path=str(Path(__file__).with_name("live_preview")))


@lru_cache(maxsize=2)
def _jpeg_base64(preview):
    return base64.b64encode(preview).decode("ascii")


def render_preview(state, stream_id="idle"):
    preview = state["preview"] if state and state["preview"] is not None else idle_preview()
    sequence = state["preview_seq"] if state and state["preview"] is not None else 0
    return _component(jpeg=_jpeg_base64(preview), sequence=sequence, stream_id=stream_id,
                      key="live-video-canvas", default=None, tab_index=-1)
