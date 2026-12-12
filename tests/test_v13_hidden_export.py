import io
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from PyQt6.QtCore import QEvent, QPointF, QSettings, Qt
from PyQt6.QtGui import QFontDatabase, QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from core import i18n, themes
from ui.export_progress import ExportProgressDialog
from ui.main_window import CTDashcamStudio
from ui.v13_export_worker import V13ExportWorker, format_v13_log_line, parse_v13_progress_line


class V13HiddenExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyle("Fusion")
        if os.name == "nt":
            for font in ("malgun.ttf", "segoeui.ttf", "seguisym.ttf"):
                QFontDatabase.addApplicationFont("C:/Windows/Fonts/" + font)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.settings = QSettings(str(Path(self.temp.name) / "settings.ini"), QSettings.Format.IniFormat)
        self.theme_patch = patch("core.themes._SETTINGS", lambda: self.settings)
        self.theme_patch.start()
        self.old_lang = i18n.get_current_language()
        self.old_settings = i18n._manager._settings
        i18n._manager._settings = self.settings
        i18n.set_language("ko")
        themes.apply_theme("graphite", persist=False)
        with patch("ui.main_window.UpdateCheckWorker.start"):
            self.window = CTDashcamStudio()
        self.window.show()
        self.app.processEvents()

        clip_dir = Path(self.temp.name) / "TeslaCam/SavedClips/sample"
        clip_dir.mkdir(parents=True)
        prefix = datetime(2026, 12, 12, 10, 0, 0).strftime("%Y-%m-%d_%H-%M-%S")
        self.cams = {}
        for cam in ("front", "back", "left_repeater", "right_repeater"):
            p = clip_dir / f"{prefix}-{cam}.mp4"
            p.touch()
            self.cams[cam] = str(p)
        self.window.active_clip_list = [{"prefix": prefix, "cams": self.cams}]
        self.window.current_active_clip_idx = 0
        self.window.total_frames = 2160
        self.window.fps = 36.0
        self.window.clip_frame_offsets = [0, 2160]
        self.window.current_item = None
        self.window.base_time = datetime(2026, 12, 12, 10, 0, 0)

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        i18n._manager._current_lang = self.old_lang
        i18n._manager._settings = self.old_settings
        self.theme_patch.stop()
        themes.apply_theme("graphite", persist=False)
        self.temp.cleanup()

    def test_window_shortcut_with_child_focus_and_menu_visibility(self):
        w = self.window
        self.assertTrue(w.menuBar().isVisible())
        self.assertIn(w.v13_mode_action, w.scene_menu.actions())
        self.assertTrue(w.chk_v13_export.isHidden())
        self.assertFalse(w.chk_v13_export.isChecked())

        # Focus child widget (tree_explorer) and press Ctrl+Shift+5 via QTest
        w.tree_explorer.setFocus()
        self.app.processEvents()
        QTest.keyClick(
            w.tree_explorer,
            Qt.Key.Key_5,
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
        )
        self.app.processEvents()
        self.assertFalse(w.chk_v13_export.isHidden())
        self.assertTrue(w.chk_v13_export.isChecked())
        self.assertTrue(w.v13_mode_action.isChecked())
        self.assertTrue(w.btn_v13_hidden.isChecked())
        self.assertEqual(w.btn_export.text(), "v13 3D 추출 (사용구간)")

        # Focus combo_res and press Ctrl+Shift+% (Percent key on Windows)
        w.combo_res.setFocus()
        self.app.processEvents()
        QTest.keyClick(
            w.combo_res,
            Qt.Key.Key_Percent,
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
        )
        self.app.processEvents()
        self.assertFalse(w.chk_v13_export.isChecked())
        self.assertFalse(w.v13_mode_action.isChecked())
        self.assertEqual(w.btn_export.text(), i18n.tr("btn_export"))

        # Clicking subtle v13 button toggles it back ON
        w.btn_v13_hidden.click()
        self.assertTrue(w.chk_v13_export.isChecked())
        self.assertEqual(w.btn_export.text(), "v13 3D 추출 (사용구간)")

    def test_v13_export_uses_trim_interval_and_builds_v13_live_command(self):
        w = self.window
        w.start_point = {"item": None, "frame": 180, "dt": w.base_time + timedelta(seconds=5), "base_time": w.base_time}
        w.end_point = {"item": None, "frame": 539, "dt": w.base_time + timedelta(seconds=15), "base_time": w.base_time}
        w.toggle_hidden_v13_option()

        out_mp4 = str(Path(self.temp.name) / "trimmed-v13.mp4")

        class DummyWorker:
            def __init__(self, front_path, start_s, end_s, output_path, backend="directml", **kwargs):
                self.real = V13ExportWorker(
                    front_path,
                    start_s,
                    end_s,
                    output_path,
                    backend,
                    **kwargs,
                )
                self.started = False
                for sig in ("progress", "status_text", "finished", "error", "cancelled"):
                    setattr(self, sig, type("Sig", (), {"connect": lambda *a, **k: None})())

            def start(self):
                self.started = True

            def isRunning(self):
                return False

        created = []

        def fake_worker(*args, **kwargs):
            inst = DummyWorker(*args, **kwargs)
            created.append(inst)
            return inst

        with patch("ui.main_window.QFileDialog.getSaveFileName", return_value=(out_mp4, "MP4 (*.mp4)")), \
             patch("ui.main_window.V13ExportWorker", side_effect=fake_worker), \
             patch("ui.main_window.ExportWorker") as normal_worker:
            w.on_click_export_button()

        normal_worker.assert_not_called()
        self.assertEqual(len(created), 1)
        cmd = created[0].real.build_command(Path(r"G:\3d\CT-scene-rebuild"))
        self.assertIn("ct_scene.v13_live.export", cmd)
        self.assertNotIn("ct_scene.v15_live.export", cmd)
        self.assertIn("5.000", cmd)
        self.assertIn("15.000", cmd)
        self.assertIn(out_mp4, cmd)
        self.assertTrue(created[0].started)
        w.cleanup_export_ui()

        # Unchecked -> normal ExportWorker runs
        w.chk_v13_export.setChecked(False)
        with patch("ui.main_window.QFileDialog.getSaveFileName", return_value=(out_mp4, "MP4 (*.mp4)")), \
             patch("ui.main_window.V13ExportWorker") as v13_cls, \
             patch("ui.main_window.ExportWorker") as normal_worker, \
             patch.object(w, "build_target_clip_chain", return_value=[{"cams": self.cams, "start_f": 0, "end_f": 100, "base_time": w.base_time}]):
            w.on_click_export_button()
        v13_cls.assert_not_called()
        normal_worker.assert_called_once()
        w.cleanup_export_ui()

    def test_v13_worker_failure_reports_command_and_full_output(self):
        # Run a real failing subprocess through V13ExportWorker and ensure
        # command line + stdout/stderr reach stderr and QMessageBox without hiding.
        bad_front = str(Path(self.temp.name) / "missing-front.mp4")
        bad_out = str(Path(self.temp.name) / "out.mp4")
        worker = V13ExportWorker(bad_front, 5.0, 12.0, bad_out)
        errors = []
        worker.error.connect(errors.append)

        out_buf, err_buf = io.StringIO(), io.StringIO()
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            worker.run()

        self.assertEqual(len(errors), 1)
        msg = errors[0]
        self.assertIn("ct_scene.v13_live.export", msg)
        self.assertIn("exit code=", msg)
        self.assertIn("stdout/stderr", msg)
        self.assertIn("ct_scene.v13_live.export", err_buf.getvalue())

        with patch("ui.main_window.QMessageBox.critical") as crit_mock, redirect_stderr(io.StringIO()):
            self.window.on_export_error("v13 실패 테스트\n\n" + msg[:120])
        crit_mock.assert_called_once()
        stdout_text = out_buf.getvalue()
        self.assertRegex(stdout_text, r"\[v13_export\]\[\d{2}:\d{2}:\d{2} \+\d{3}\.\ds\] CMD:")
        self.assertNotIn("[v13_export] [v13_export]", stdout_text)

    def test_v13_log_timestamp_single_prefix_and_progress_parser(self):
        line1 = format_v13_log_line(
            "[v13_export] [v13_export][01:02:03 +001.0s] V13_PROGRESS 64 v13 3DGS 학습 (1500/5000)",
            t0=100.0,
            now_str="12:34:56",
            now_monotonic=104.2,
        )
        self.assertEqual(line1, "[v13_export][12:34:56 +004.2s] V13_PROGRESS 64 v13 3DGS 학습 (1500/5000)")
        self.assertEqual(line1.count("[v13_export]"), 1)

        self.assertEqual(
            parse_v13_progress_line("V13_PROGRESS 55 Dual-Layer SH0 초기화 완료"),
            (55, "Dual-Layer SH0 초기화 완료"),
        )
        self.assertEqual(
            parse_v13_progress_line(line1),
            (64, "v13 3DGS 학습 (1500/5000)"),
        )
        self.assertEqual(parse_v13_progress_line("V13_PROGRESS 140 overflow"), (100, "overflow"))
        self.assertIsNone(parse_v13_progress_line("normal debug log line"))

    def test_v13_progress_dialog_elides_long_text_and_tracks_elapsed_timer(self):
        dlg = ExportProgressDialog(self.window, show_elapsed=True)
        dlg.show()
        self.app.processEvents()
        self.assertTrue(dlg._elapsed_timer.isActive())

        long_msg = "v13 CUDA 배경 + 측면 정리 + 매우 긴 상태 메시지 테스트 (0.0..15.0s) 아주아주 긴 텍스트"
        dlg.set_status_text(long_msg)
        dlg.set_progress(64)
        self.app.processEvents()

        self.assertEqual(dlg.title_label.toolTip(), long_msg)
        self.assertLessEqual(dlg.title_label.text().__len__(), len(long_msg))
        self.assertRegex(dlg.percent_label.text(), r"^64% · 경과 \d{2}:\d{2}$")

        dlg.request_cancel()
        self.assertFalse(dlg._elapsed_timer.isActive())
        dlg.finish()
        self.assertFalse(dlg._elapsed_timer.isActive())
        dlg.deleteLater()

    def test_v13_quality_presets_custom_sync_tooltips_and_cli_args(self):
        w = self.window
        self.assertTrue(w.v13_options_box.isHidden())
        self.assertEqual(w.combo_v13_preset.currentData(), "standard")
        self.assertEqual(w.combo_v13_steps.currentData(), 3000)
        self.assertAlmostEqual(w.combo_v13_bev_res.currentData(), 0.03)
        self.assertAlmostEqual(w.combo_v13_chunk_s.currentData(), 10.0)
        self.assertTrue(w.chk_v13_near_bev.isChecked())
        self.assertTrue(w.chk_v13_road_enhance.isChecked())

        # All labels and controls must have descriptive hover tooltips
        for widget in (
            w.lbl_v13_preset,
            w.combo_v13_preset,
            w.lbl_v13_steps,
            w.combo_v13_steps,
            w.lbl_v13_bev_res,
            w.combo_v13_bev_res,
            w.lbl_v13_chunk_s,
            w.combo_v13_chunk_s,
            w.chk_v13_near_bev,
            w.chk_v13_road_enhance,
        ):
            self.assertTrue(bool(widget.toolTip().strip()), f"Missing tooltip for {widget}")

        w.toggle_hidden_v13_option()
        self.app.processEvents()
        self.assertFalse(w.v13_options_box.isHidden())

        # Preset: 빠름 (Draft)
        w._set_v13_combo_by_data(w.combo_v13_preset, "draft")
        self.assertEqual(w.combo_v13_steps.currentData(), 2000)
        self.assertAlmostEqual(w.combo_v13_bev_res.currentData(), 0.04)
        self.assertAlmostEqual(w.combo_v13_chunk_s.currentData(), 12.0)
        self.assertAlmostEqual(w._v13_overlap_s, 2.0)
        self.assertTrue(w.chk_v13_near_bev.isChecked())
        self.assertTrue(w.chk_v13_road_enhance.isChecked())

        # Preset: 고품질 (High)
        w._set_v13_combo_by_data(w.combo_v13_preset, "high")
        self.assertEqual(w.combo_v13_steps.currentData(), 4000)
        self.assertAlmostEqual(w.combo_v13_bev_res.currentData(), 0.025)
        self.assertAlmostEqual(w.combo_v13_chunk_s.currentData(), 8.0)
        self.assertAlmostEqual(w._v13_overlap_s, 1.5)
        self.assertTrue(w.chk_v13_near_bev.isChecked())
        self.assertTrue(w.chk_v13_road_enhance.isChecked())

        w.start_point = {"item": None, "frame": 180, "dt": w.base_time + timedelta(seconds=5), "base_time": w.base_time}
        w.end_point = {"item": None, "frame": 539, "dt": w.base_time + timedelta(seconds=15), "base_time": w.base_time}
        captured = []

        class StubWorker:
            def __init__(self, front_path, start_s, end_s, output_path, backend="directml", **kwargs):
                self.real = V13ExportWorker(
                    front_path, start_s, end_s, output_path, backend, **kwargs
                )
                for sig in ("progress", "status_text", "finished", "error", "cancelled"):
                    setattr(self, sig, type("Sig", (), {"connect": lambda *a, **k: None})())

            def start(self):
                pass

            def isRunning(self):
                return False

        out_mp4 = str(Path(self.temp.name) / "preset-v13.mp4")
        with patch("ui.main_window.QFileDialog.getSaveFileName", return_value=(out_mp4, "MP4 (*.mp4)")), \
             patch("ui.main_window.V13ExportWorker", side_effect=lambda *a, **k: captured.append(StubWorker(*a, **k)) or captured[-1]):
            w.on_click_export_button()

        self.assertEqual(len(captured), 1)
        cmd = captured[0].real.build_command(Path(r"G:\3d\CT-scene-rebuild"))
        self.assertEqual(cmd[cmd.index("--gs-steps") + 1], "4000")
        self.assertEqual(cmd[cmd.index("--bev-resolution") + 1], "0.025")
        self.assertEqual(cmd[cmd.index("--max-chunk-s") + 1], "8")
        self.assertEqual(cmd[cmd.index("--overlap-s") + 1], "1.5")
        self.assertIn("--near-weighted-bev", cmd)
        self.assertIn("--road-enhance", cmd)
        w.cleanup_export_ui()

        # Manual change switches preset to Custom
        w._set_v13_combo_by_data(w.combo_v13_preset, "standard")
        w._set_v13_combo_by_data(w.combo_v13_steps, 5000)
        self.assertEqual(w.combo_v13_preset.currentData(), "custom")

        w._set_v13_combo_by_data(w.combo_v13_preset, "standard")
        w.chk_v13_near_bev.setChecked(False)
        self.assertEqual(w.combo_v13_preset.currentData(), "custom")

        w.chk_v13_road_enhance.setChecked(False)
        with patch("ui.main_window.QFileDialog.getSaveFileName", return_value=(out_mp4, "MP4 (*.mp4)")), \
             patch("ui.main_window.V13ExportWorker", side_effect=lambda *a, **k: captured.append(StubWorker(*a, **k)) or captured[-1]):
            w.on_click_export_button()

        cmd2 = captured[-1].real.build_command(Path(r"G:\3d\CT-scene-rebuild"))
        self.assertEqual(cmd2[cmd2.index("--gs-steps") + 1], "3000")
        self.assertEqual(cmd2[cmd2.index("--bev-resolution") + 1], "0.03")
        self.assertEqual(cmd2[cmd2.index("--max-chunk-s") + 1], "10")
        self.assertEqual(cmd2[cmd2.index("--overlap-s") + 1], "2")
        self.assertIn("--no-near-weighted-bev", cmd2)
        self.assertIn("--no-road-enhance", cmd2)
        w.cleanup_export_ui()

        w.chk_v13_export.setChecked(False)
        self.app.processEvents()
        self.assertTrue(w.v13_options_box.isHidden())
