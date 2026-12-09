"""Refresh decisions and placeholder updates without a browser or model."""

import importlib.util
import threading
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.video_demo import PreviewRefresh, idle_preview


def snapshot(seq=1, status="running"):
    return dict(status=status, preview=idle_preview() if seq else None, preview_seq=seq,
                fps=3.0, source_fps=30.0, inference_ms=200.0, dropped_frames=0,
                displayed_frames=seq, skipped_detections=2,
                duration=2.0, position=0.5, elapsed=1.0, processed_frames=seq, error=None)


class PreviewRefreshTests(unittest.TestCase):
    def test_same_frame_ticks_do_not_refresh_image_and_stats_are_limited_to_four_hz(self):
        refresh = PreviewRefresh()
        image_updates, stat_updates = [], []
        for tick in range(30):
            image, stats = refresh.changes(snapshot(), alive=True, cancelling=False, now=tick / 30)
            if image:
                image_updates.append(tick)
            if stats:
                stat_updates.append(tick)
        self.assertEqual(image_updates, [0])
        self.assertEqual(len(stat_updates), 4)
        self.assertTrue(all((b - a) / 30 >= 0.25 for a, b in zip(stat_updates, stat_updates[1:])))

    def test_each_new_sequence_updates_image_without_forcing_stats(self):
        refresh = PreviewRefresh()
        refresh.changes(snapshot(), alive=True, cancelling=False, now=0)
        self.assertEqual(refresh.changes(snapshot(2), alive=True, cancelling=False, now=0.05), (True, False))
        self.assertEqual(refresh.changes(snapshot(2), alive=True, cancelling=False, now=0.1), (False, False))

    def test_first_frame_and_terminal_transitions_flush_stats_immediately(self):
        for status in ("complete", "cancelled", "error"):
            with self.subTest(status=status):
                refresh = PreviewRefresh()
                refresh.changes(snapshot(0), alive=True, cancelling=False, now=0)
                self.assertEqual(refresh.changes(snapshot(1), alive=True, cancelling=False, now=0.01), (True, True))
                image, stats = refresh.changes(snapshot(2, status), alive=False, cancelling=False, now=0.02)
                self.assertTrue(image)
                self.assertTrue(stats)

    def test_cancel_request_flushes_stats_even_before_worker_stops(self):
        refresh = PreviewRefresh()
        refresh.changes(snapshot(), alive=True, cancelling=False, now=0)
        self.assertEqual(refresh.changes(snapshot(), alive=True, cancelling=True, now=0.01), (False, True))


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit is optional")
class LiveDisplayTests(unittest.TestCase):
    def test_project_disables_forced_gc_and_production_cleanup_honors_it(self):
        # AppTest's LocalScriptRunner overrides this production method and omits
        # its gc.collect(2) call, so exercise ScriptRunner directly as a regression.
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
                ScriptRunner._on_script_finished(
                    runner, context, ScriptRunnerEvent.SCRIPT_STOPPED_WITH_SUCCESS, False)
                runtime.return_value.media_file_mgr.remove_orphaned_files.assert_called_once()
                self.assertEqual(collect.call_count, int(forced))

    def display(self):
        from demo import LiveDisplay

        return LiveDisplay(MagicMock(), [MagicMock() for _ in range(4)], MagicMock(), MagicMock(), MagicMock())

    def test_seed_and_repeated_ticks_retain_image_without_rewriting_placeholder(self):
        display = self.display()
        state = snapshot()
        display.seed(state)
        for tick in range(30):
            with patch("demo.time.monotonic", return_value=tick / 30):
                display.render(state, alive=True, cancelling=False)
        display.image.image.assert_called_once_with(state["preview"], width="stretch", output_format="JPEG")
        for metric in display.metrics:
            self.assertEqual(metric.metric.call_count, 4)
        self.assertEqual(display.progress.progress.call_count, 4)
        display.image.empty.assert_not_called()

    def test_new_frame_and_completion_replace_same_placeholder_without_throttle_delay(self):
        display = self.display()
        display.seed(snapshot())
        with patch("demo.time.monotonic", return_value=0):
            display.render(snapshot(), alive=True, cancelling=False)
        state = snapshot(2, "complete")
        with patch("demo.time.monotonic", return_value=0.01):
            display.render(state, alive=False, cancelling=False)
        self.assertEqual(display.image.image.call_count, 2)
        self.assertEqual(display.metrics[0].metric.call_count, 2)
        display.message.success.assert_called_once()

    def test_full_rerun_reseeds_same_job_and_new_job_never_reuses_previous_image(self):
        for seq in (4, 4, 1):
            display = self.display()
            state = snapshot(seq)
            display.seed(state)
            with patch("demo.time.monotonic", return_value=0):
                display.render(state, alive=True, cancelling=False)
            display.image.image.assert_called_once()
        idle = self.display()
        idle.seed(None)
        idle.image.image.assert_called_once_with(idle_preview(), width="stretch", output_format="JPEG")
        self.assertEqual(idle.refresh.preview_seq, 0)

    def test_waiting_frame_and_error_replace_status_without_replacing_image(self):
        display = self.display()
        display.seed(snapshot(0))
        with patch("demo.time.monotonic", return_value=0):
            display.render(snapshot(0), alive=True, cancelling=False)
        display.message.info.assert_called_once()
        failed = snapshot(0, "error")
        failed["error"] = "decode failed"
        with patch("demo.time.monotonic", return_value=0.01):
            display.render(failed, alive=False, cancelling=False)
        display.message.error.assert_called_once_with("decode failed")
        display.image.image.assert_called_once()

    def test_streamlit_fragment_reruns_keep_one_image_and_replace_external_placeholders(self):
        from streamlit.testing.v1 import AppTest

        def app_body():
            import streamlit as st
            from unittest.mock import patch
            from streamlit.runtime.scriptrunner import get_script_run_ctx
            from demo import LiveDisplay
            from src.video_demo import idle_preview

            state = dict(status="running", preview=idle_preview(), preview_seq=1, fps=3.0,
                         source_fps=30.0, inference_ms=200.0, dropped_frames=0, duration=2.0,
                         displayed_frames=1, skipped_detections=0,
                         position=0.5, elapsed=1.0, processed_frames=1, error=None)
            metrics = [column.empty() for column in st.columns(4)]
            image = st.empty()
            display = LiveDisplay(image, metrics, st.empty(), st.empty(), st.empty())
            display.seed(state)

            @st.fragment
            def tick():
                display.render(state, alive=state["status"] == "running", cancelling=False)

            with patch("demo.time.monotonic", return_value=0):
                tick()
            ctx = get_script_run_ctx()
            fragment_id = next(iter(ctx.new_fragment_ids.snapshot()))
            callback = ctx.fragment_storage.lookup(fragment_id)
            original_ids = ctx.fragment_ids_this_run
            ctx.fragment_ids_this_run = {fragment_id}
            try:
                for index in range(1, 30):
                    if index == 15:
                        state.update(preview_seq=2, processed_frames=2, displayed_frames=2)
                    with patch("demo.time.monotonic", return_value=index / 30):
                        callback()
                state.update(status="complete", position=2.0)
                with patch("demo.time.monotonic", return_value=1.0):
                    callback()
            finally:
                ctx.fragment_ids_this_run = original_ids

        app = AppTest.from_function(app_body).run()
        self.assertEqual([error.message for error in app.exception], [])
        self.assertEqual(len(app.get("imgs")), 1)
        self.assertEqual(len(app.metric), 4)
        self.assertEqual(len(app.get("progress")), 1)
        self.assertEqual(len(app.success), 1)
        self.assertIn("2 frame", app.caption[0].value)


if __name__ == "__main__":
    unittest.main()
