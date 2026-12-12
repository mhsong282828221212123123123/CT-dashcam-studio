import time

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFontMetrics
from PyQt6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton, QSizePolicy
from core.i18n import tr
from core.themes import set_theme_style


class ExportProgressDialog(QDialog):
    """Nonblocking window-modal progress; Escape/close request cancellation once."""
    cancel_requested = pyqtSignal()

    def __init__(self, parent=None, *, show_elapsed: bool = False):
        super().__init__(parent, Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setWindowTitle(tr("export_progress_title"))
        self.setMinimumWidth(460 if show_elapsed else 380)
        self._cancel_pending = False
        self._finished = False
        self._show_elapsed = bool(show_elapsed)
        self._current_percent = 0
        self._full_status_text = tr("export_progress_title")
        self._start_monotonic = time.monotonic() if self._show_elapsed else None
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._on_elapsed_tick)
        self.setObjectName("ExportProgressDialog")
        set_theme_style(self, """
            QDialog#ExportProgressDialog {
                background:@ct-dialog-bg; color:@ct-text-main;
                border:1px solid @ct-control-border; border-radius:10px;
            }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(18)
        self.title_label = QLabel(tr("export_progress_title"))
        set_theme_style(self.title_label, "color:@ct-text-main; font-size:@font-title; font-weight:600;")
        header = QHBoxLayout()
        header.setSpacing(12)
        if self._show_elapsed:
            self.title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.title_label.setMinimumWidth(180)
        header.addWidget(self.title_label, 1 if self._show_elapsed else 0)
        if not self._show_elapsed:
            header.addStretch()
        self.percent_label = QLabel("0%")
        set_theme_style(self.percent_label, "color:@ct-text-main; font-size:@font-body; font-weight:600;")
        if self._show_elapsed:
            self._configure_elapsed_layout()
        header.addWidget(self.percent_label)
        layout.addLayout(header)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(24)
        layout.addWidget(self.progress_bar)
        self.cancel_button = QPushButton(tr("btn_cancel"))
        self.cancel_button.setMinimumHeight(36)
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.request_cancel)
        layout.addWidget(self.cancel_button)
        if self._show_elapsed:
            self._update_percent_label()
            self._elapsed_timer.start()

    def _configure_elapsed_layout(self):
        fm = QFontMetrics(self.percent_label.font())
        right_w = max(136, fm.horizontalAdvance("100% · 경과 99:59") + 16)
        self.percent_label.setFixedWidth(right_w)
        self.percent_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def _elapsed_mm_ss(self) -> tuple[int, int]:
        if self._start_monotonic is None:
            return 0, 0
        secs = max(0, int(time.monotonic() - self._start_monotonic))
        return secs // 60, secs % 60

    def _update_percent_label(self):
        if self._show_elapsed:
            mm, ss = self._elapsed_mm_ss()
            self.percent_label.setText(f"{self._current_percent}% · 경과 {mm:02d}:{ss:02d}")
        else:
            self.percent_label.setText(f"{self._current_percent}%")

    def _on_elapsed_tick(self):
        if self._show_elapsed and not self._finished:
            self._update_percent_label()

    def enable_elapsed_timer(self):
        if not self._show_elapsed:
            self._show_elapsed = True
            self.setMinimumWidth(max(self.minimumWidth(), 460))
            self.title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.title_label.setMinimumWidth(180)
            self._configure_elapsed_layout()
        self._start_monotonic = time.monotonic()
        self._update_percent_label()
        if not self._finished:
            self._elapsed_timer.start()

    def stop_elapsed_timer(self):
        if self._elapsed_timer.isActive():
            self._elapsed_timer.stop()

    def _apply_elided_title(self):
        if not self._show_elapsed:
            return
        avail = self.title_label.width()
        if avail <= 20:
            avail = max(180, self.width() - 56 - self.percent_label.width() - 12)
        elided = QFontMetrics(self.title_label.font()).elidedText(
            self._full_status_text,
            Qt.TextElideMode.ElideRight,
            avail,
        )
        self.title_label.setText(elided)

    def set_status_text(self, text: str):
        self._full_status_text = str(text)
        self.title_label.setToolTip(self._full_status_text)
        if self._show_elapsed:
            self._apply_elided_title()
        else:
            self.title_label.setText(self._full_status_text)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_elided_title()

    def set_progress(self, percent):
        value = max(0, min(100, int(percent)))
        self._current_percent = value
        self.progress_bar.setValue(value)
        self._update_percent_label()

    def request_cancel(self):
        if self._finished or self._cancel_pending:
            return
        self._cancel_pending = True
        self.stop_elapsed_timer()
        self.cancel_button.setEnabled(False)
        self.cancel_button.setText(tr("btn_export_cancelling"))
        self.cancel_requested.emit()

    def reject(self):
        # Keep progress visible while the worker closes FFmpeg and releases files.
        self.request_cancel()

    def closeEvent(self, event):
        if self._finished:
            self.stop_elapsed_timer()
            event.accept()
        else:
            self.request_cancel()
            event.ignore()

    def finish(self):
        self._finished = True
        self.stop_elapsed_timer()
        self.done(QDialog.DialogCode.Accepted)

    def center_on_parent(self):
        parent = self.parentWidget()
        if parent is not None:
            self.adjustSize()
            self.move(parent.frameGeometry().center() - self.rect().center())
