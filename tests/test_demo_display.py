"""Stable preview identity, fragment ownership and lifecycle states."""

import base64
import importlib.util
import json
import threading
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.video_demo import idle_preview


def snapshot(seq=1, status="running"):
    return dict(status=status, preview=idle_preview() if seq else None, preview_seq=seq,
                fps=3.0, source_fps=30.0, inference_ms=200.0, dropped_frames=0,
                displayed_frames=seq, skipped_detections=2,
                duration=2.0, position=0.5, elapsed=1.0, processed_frames=seq, error=None)


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit is optional")
class LiveDisplayTests(unittest.TestCase):
    def display(self):
        from demo import LiveDisplay
        return LiveDisplay([MagicMock() for _ in range(4)], MagicMock(), MagicMock(), MagicMock())

    def test_project_disables_forced_gc_and_production_cleanup_honors_it(self):
        from streamlit.runtime.scriptrunner.script_runner import ScriptRunner, ScriptRunnerEvent
        from streamlit.testing.v1.util import patch_config_options
        settings = tomllib.loads((Path(__file__).resolve().parents[1] /
                                 ".streamlit/config.toml").read_text(encoding="utf-8"))
        self.assertIs(settings["runner"]["postScriptGC"], False)
        runner = SimpleNamespace(_join_wake_lock=threading.Lock(), _join_wake_coordinator=None,
                                 _session_state=MagicMock(), on_event=MagicMock())
        context = MagicMock()
        for forced in (True, settings["runner"]["postScriptGC"]):
            with self.subTest(forced=forced), patch_config_options({"runner.postScriptGC": forced}), \
                 patch("streamlit.runtime.scriptrunner.script_runner.runtime.get_instance") as runtime, \
                 patch("streamlit.runtime.scriptrunner.script_runner.gc.collect") as collect:
                ScriptRunner._on_script_finished(runner, context, ScriptRunnerEvent.SCRIPT_STOPPED_WITH_SUCCESS, False)
                runtime.return_value.media_file_mgr.remove_orphaned_files.assert_called_once()
                self.assertEqual(collect.call_count, int(forced))

    def test_preview_key_is_stable_across_frames_and_uses_inline_jpeg(self):
        from src.demo_preview import render_preview
        with patch("src.demo_preview._component") as component:
            render_preview(snapshot(1), "job-a")
            render_preview(snapshot(2), "job-a")
            render_preview(snapshot(1), "job-b")
            calls = [call.kwargs for call in component.call_args_list]
            self.assertEqual({call["key"] for call in calls}, {"live-video-canvas"})
            self.assertEqual([call["stream_id"] for call in calls], ["job-a", "job-a", "job-b"])
            self.assertEqual([call["sequence"] for call in calls], [1, 2, 1])
            self.assertEqual(base64.b64decode(calls[0]["jpeg"]), idle_preview())

    def test_idle_and_waiting_previews_have_an_explicit_sequence(self):
        from src.demo_preview import render_preview
        with patch("src.demo_preview._component") as component:
            render_preview(None)
            self.assertEqual(component.call_args.kwargs["sequence"], 0)
            render_preview(snapshot(0), "new-job")
            self.assertEqual(component.call_args.kwargs["sequence"], 0)
            self.assertEqual(component.call_args.kwargs["stream_id"], "new-job")

    def test_status_updates_cover_idle_playing_cancel_and_terminal_states(self):
        display = self.display()
        display.render(None, alive=False, cancelling=False)
        display.message.info.assert_called_once()
        for status, method in (("running", "caption"), ("complete", "success"),
                               ("cancelled", "warning"), ("error", "error")):
            state = snapshot(2, status)
            state["error"] = "decode failed" if status == "error" else None
            display = self.display()
            display.render(state, alive=status == "running", cancelling=False)
            getattr(display.message, method).assert_called_once()
            display.metrics[0].metric.assert_called_once_with("FPS video", "3.0")
        display = self.display()
        display.render(snapshot(), alive=True, cancelling=True)
        self.assertIn("Đang dừng", display.message.info.call_args.args[0])

    def test_existing_session_without_new_counter_fields_still_renders(self):
        state = snapshot()
        del state["displayed_frames"], state["skipped_detections"]
        state["read_frames"] = 5
        display = self.display()
        display.render(state, alive=True, cancelling=False)
        self.assertIn("5 frame", display.caption.caption.call_args.args[0])

    def test_fragment_reruns_retain_one_canvas_and_one_set_of_stats(self):
        from streamlit.testing.v1 import AppTest
        def app_body():
            import streamlit as st
            from streamlit.runtime.scriptrunner import get_script_run_ctx
            from src.demo_preview import render_preview
            from tests.test_demo_display import snapshot
            from demo import LiveDisplay
            state = snapshot()
            @st.fragment
            def video():
                render_preview(state, "test-job")
            @st.fragment
            def stats():
                metrics = [column.empty() for column in st.columns(4)]
                LiveDisplay(metrics, st.empty(), st.empty(), st.empty()).render(
                    state, alive=state["status"] == "running", cancelling=False)
            video()
            stats()
            ctx = get_script_run_ctx()
            callbacks = [(identity, ctx.fragment_storage.lookup(identity)) for identity in ctx.new_fragment_ids.snapshot()]
            original_ids = ctx.fragment_ids_this_run
            try:
                for index in range(1, 30):
                    state.update(preview_seq=index, displayed_frames=index)
                    for identity, callback in callbacks:
                        # ScriptRunner resets widget registration for each real
                        # fragment run; emulate that when invoking callbacks.
                        ctx.widget_ids_this_run.clear()
                        ctx.widget_user_keys_this_run.clear()
                        ctx.fragment_ids_this_run = {identity}
                        callback()
                state.update(status="complete")
                for identity, callback in callbacks:
                    ctx.widget_ids_this_run.clear()
                    ctx.widget_user_keys_this_run.clear()
                    ctx.fragment_ids_this_run = {identity}
                    callback()
            finally:
                ctx.fragment_ids_this_run = original_ids
        app = AppTest.from_function(app_body).run()
        self.assertEqual([error.message for error in app.exception], [])
        self.assertEqual(len(app.get("component_instance")), 1)
        self.assertEqual(len(app.get("imgs")), 0)
        self.assertEqual(len(app.metric), 4)
        self.assertEqual(len(app.get("progress")), 1)
        self.assertEqual(len(app.success), 1)
        args = json.loads(app.get("component_instance")[0].proto.json_args)
        self.assertEqual(args["stream_id"], "test-job")
        self.assertEqual(args["sequence"], 29)


if __name__ == "__main__":
    unittest.main()
