from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)

from src.avatar_segmenter import AvatarCreationResult, create_avatar

logger = logging.getLogger(__name__)


class SegmentationThread(QThread):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(
        self,
        image_path: Path,
        output_dir: Path,
        avatar_name: str,
        sam_model_id: str = "facebook/sam-vit-huge",
    ) -> None:
        super().__init__()
        self._image_path = image_path
        self._output_dir = output_dir
        self._avatar_name = avatar_name
        self._sam_model_id = sam_model_id

    def run(self) -> None:
        try:
            result = create_avatar(
                image_path=self._image_path,
                avatar_name=self._avatar_name,
                avatars_root=self._output_dir,
                sam_model_id=self._sam_model_id,
                progress_callback=self._emit_progress,
            )
            payload: Dict[str, str] = {
                "model_name": result.model_name,
                "model_dir": str(result.model_dir),
            }
            self.finished.emit(payload)
        except Exception as exc:
            logger.exception("Avatar creation failed")
            self.error.emit(str(exc))

    def _emit_progress(self, value: int, message: str) -> None:
        self.progress.emit(value, message)


class AvatarCreateDialog(QDialog):
    avatar_created = pyqtSignal(dict)

    def __init__(self, avatars_output_root: Path, parent: Optional[QDialog] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Create AI Avatar")
        self.setMinimumWidth(520)

        self._avatars_output_root = avatars_output_root
        self._image_path: Optional[Path] = None
        self._worker: Optional[SegmentationThread] = None

        self._image_label = QLabel("No image selected")
        self._avatar_name = QLineEdit()
        self._avatar_name.setPlaceholderText("Avatar name")

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)

        self._log = QTextEdit()
        self._log.setReadOnly(True)

        self._choose_btn = QPushButton("Choose Image")
        self._start_btn = QPushButton("Create Avatar")
        self._start_btn.setEnabled(False)

        self._buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)

        controls = QHBoxLayout()
        controls.addWidget(self._choose_btn)
        controls.addWidget(self._start_btn)

        layout = QVBoxLayout()
        layout.addWidget(QLabel("Input image (PNG/JPG):"))
        layout.addWidget(self._image_label)
        layout.addWidget(QLabel("Avatar name:"))
        layout.addWidget(self._avatar_name)
        layout.addLayout(controls)
        layout.addWidget(self._progress)
        layout.addWidget(QLabel("Progress log:"))
        layout.addWidget(self._log)
        layout.addWidget(self._buttons)
        self.setLayout(layout)

        self._choose_btn.clicked.connect(self._choose_image)
        self._start_btn.clicked.connect(self._start_creation)
        self._buttons.rejected.connect(self.reject)
        self._avatar_name.textChanged.connect(self._refresh_state)

    def _choose_image(self) -> None:
        file_name, _ = QFileDialog.getOpenFileName(
            self,
            "Select avatar image",
            str(Path.home()),
            "Images (*.png *.jpg *.jpeg)",
        )
        if not file_name:
            return

        self._image_path = Path(file_name)
        self._image_label.setText(str(self._image_path))
        if not self._avatar_name.text().strip():
            self._avatar_name.setText(self._image_path.stem)
        self._append_log(f"Selected image: {self._image_path}")
        self._refresh_state()

    def _refresh_state(self) -> None:
        can_start = self._image_path is not None and bool(self._avatar_name.text().strip())
        self._start_btn.setEnabled(can_start and self._worker is None)

    def _start_creation(self) -> None:
        if self._image_path is None:
            QMessageBox.warning(self, "Missing image", "Please choose an input PNG/JPG image first.")
            return

        avatar_name = self._avatar_name.text().strip()
        if not avatar_name:
            QMessageBox.warning(self, "Missing name", "Please enter an avatar name.")
            return

        self._progress.setValue(0)
        self._log.clear()
        self._append_log("Starting AI avatar creation")

        self._worker = SegmentationThread(
            image_path=self._image_path,
            output_dir=self._avatars_output_root,
            avatar_name=avatar_name,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.finished.connect(self._cleanup_worker)
        self._worker.error.connect(self._cleanup_worker)
        self._worker.start()

        self._start_btn.setEnabled(False)
        self._choose_btn.setEnabled(False)

    def _on_progress(self, value: int, message: str) -> None:
        self._progress.setValue(value)
        self._append_log(message)

    def _on_finished(self, payload: Dict[str, str]) -> None:
        self._append_log("Avatar created successfully")
        self._progress.setValue(100)
        self.avatar_created.emit(payload)
        self.accept()

    def _on_error(self, message: str) -> None:
        self._append_log(f"Error: {message}")
        QMessageBox.critical(self, "Avatar creation failed", message)

    def _cleanup_worker(self, *_: object) -> None:
        self._worker = None
        self._start_btn.setEnabled(True)
        self._choose_btn.setEnabled(True)
        self._refresh_state()

    def _append_log(self, message: str) -> None:
        self._log.append(message)
