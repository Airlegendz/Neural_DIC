"""
Neural DIC GUI – train displacement/strain and run inference (PySide6).
Run from project root or from Neural_DIC:  python Neural_DIC/gui.py   or   python gui.py
"""

import os
import sys
import subprocess
import io
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Ensure we can import from Neural_DIC when run from repo root
_script_dir = Path(__file__).resolve().parent
if str(_script_dir) not in sys.path:
    sys.path.insert(0, str(_script_dir))
os.chdir(_script_dir)

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QTabWidget,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QDoubleSpinBox,
    QComboBox,
    QTextEdit,
    QFileDialog,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QFrame,
    QGridLayout,
)
from PySide6.QtCore import Qt, QProcess, QThread, Signal, QSize, QRect, QPoint
from PySide6.QtGui import QPixmap, QFont, QAction, QKeySequence, QPainter, QPen, QColor


class ROISelectorWidget(QLabel):
    """Displays an image and allows drag-to-select rectangle for ROI."""
    roi_changed = Signal(int, int, int, int)  # x1, y1, x2, y2

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #1e1e1e; border: 1px solid #444;")
        self._pixmap = None
        self._roi = None  # (x1, y1, x2, y2) in image coords
        self._drag_start = None
        self._drag_rect = None

    def load_image(self, path):
        """Load image from path and clear ROI."""
        p = Path(path)
        if not p.exists():
            self.setText("Image not found")
            self._pixmap = None
            self._roi = None
            self._drag_start = None
            self._drag_rect = None
            return
        self._pixmap = QPixmap(str(path))
        self._roi = None
        self._drag_start = None
        self._drag_rect = None
        self._update_display()
        self.roi_changed.emit(0, 0, 0, 0)  # Clear ROI

    def set_roi(self, x1, y1, x2, y2):
        """Set ROI programmatically (image coordinates)."""
        if self._pixmap is None:
            return
        w, h = self._pixmap.width(), self._pixmap.height()
        x1 = max(0, min(x1, w))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h))
        y2 = max(0, min(y2, h))
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        self._roi = (int(x1), int(y1), int(x2), int(y2))
        self._drag_start = None
        self._drag_rect = None
        self._update_display()
        self.roi_changed.emit(*self._roi)

    def get_roi(self):
        """Return (x1, y1, x2, y2) or None if no ROI."""
        return self._roi

    def clear_roi(self):
        self._roi = None
        self._drag_start = None
        self._drag_rect = None
        self._update_display()
        self.roi_changed.emit(0, 0, 0, 0)

    def _update_display(self):
        if self._pixmap is None:
            return
        scaled = self._pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_display()

    def _image_to_widget(self, x, y):
        """Convert image coords to widget coords for drawing."""
        if self._pixmap is None or self.pixmap() is None:
            return x, y
        px = self.pixmap().width()
        py = self.pixmap().height()
        if px == 0 or py == 0:
            return x, y
        w, h = self.width(), self.height()
        scale = min(w / px, h / py)
        ox = (w - px * scale) / 2
        oy = (h - py * scale) / 2
        return int(ox + x * scale), int(oy + y * scale)

    def _widget_to_image(self, x, y):
        """Convert widget coords to image coords."""
        if self._pixmap is None or self.pixmap() is None:
            return x, y
        px = self.pixmap().width()
        py = self.pixmap().height()
        if px == 0 or py == 0:
            return x, y
        w, h = self.width(), self.height()
        scale = min(w / px, h / py)
        ox = (w - px * scale) / 2
        oy = (h - py * scale) / 2
        ix = int((x - ox) / scale)
        iy = int((y - oy) / scale)
        return max(0, min(ix, px - 1)), max(0, min(iy, py - 1))

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._pixmap is None:
            return
        painter = QPainter(self)
        painter.setPen(QPen(QColor(0, 255, 0), 2, Qt.SolidLine))
        painter.setBrush(Qt.NoBrush)
        if self._roi:
            x1, y1, x2, y2 = self._roi
            wx1, wy1 = self._image_to_widget(x1, y1)
            wx2, wy2 = self._image_to_widget(x2, y2)
            painter.drawRect(min(wx1, wx2), min(wy1, wy2), abs(wx2 - wx1), abs(wy2 - wy1))
        if self._drag_rect:
            painter.drawRect(self._drag_rect)
        painter.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._pixmap:
            ix, iy = self._widget_to_image(event.position().x(), event.position().y())
            self._drag_start = QPoint(ix, iy)
            self._drag_rect = QRect(ix, iy, 0, 0)
            self.update()

    def mouseMoveEvent(self, event):
        if self._drag_start is not None and self._pixmap:
            ix, iy = self._widget_to_image(event.position().x(), event.position().y())
            x1, y1 = self._drag_start.x(), self._drag_start.y()
            wx1, wy1 = self._image_to_widget(x1, y1)
            wx2, wy2 = self._image_to_widget(ix, iy)
            self._drag_rect = QRect(min(wx1, wx2), min(wy1, wy2), abs(wx2 - wx1), abs(wy2 - wy1))
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._drag_start is not None and self._pixmap:
            ix, iy = self._widget_to_image(event.position().x(), event.position().y())
            x1, y1 = self._drag_start.x(), self._drag_start.y()
            x1, x2 = min(x1, ix), max(x1, ix)
            y1, y2 = min(y1, iy), max(y1, iy)
            if x2 - x1 >= 5 and y2 - y1 >= 5:
                self._roi = (x1, y1, x2, y2)
                self.roi_changed.emit(x1, y1, x2, y2)
            self._drag_start = None
            self._drag_rect = None
            self.update()


def _default_data_root():
    d = _script_dir / "Neural_DIC_Training_data"
    return str(d) if d.exists() else str(_script_dir)


def _default_save_dir():
    return str(_script_dir / "checkpoints" / "displacement")


def _default_strain_save_dir():
    return str(_script_dir / "checkpoints" / "strain")


def _default_output_dir():
    return str(_script_dir / "outputs")


class TrainingWorker(QProcess):
    """Runs a training script in a subprocess and streams stdout to the GUI."""
    log_line = Signal(str)

    def __init__(self, script_path, args_dict, parent=None):
        super().__init__(parent)
        self.script_path = script_path
        self.args_dict = args_dict
        self.setProcessChannelMode(QProcess.ForwardedChannels)
        self.readyReadStandardOutput.connect(self._on_stdout)
        self.readyReadStandardError.connect(self._on_stderr)

    def _on_stdout(self):
        text = self.readAllStandardOutput().data().decode("utf-8", errors="replace")
        for line in text.splitlines():
            self.log_line.emit(line)

    def _on_stderr(self):
        text = self.readAllStandardError().data().decode("utf-8", errors="replace")
        for line in text.splitlines():
            self.log_line.emit(line)

    def start_training(self):
        script = Path(self.script_path)
        if not script.exists():
            self.log_line.emit(f"Error: {script} not found.")
            return
        argv = [str(script)]
        for k, v in self.args_dict.items():
            if v is None or (isinstance(v, str) and v.strip() == ""):
                continue
            key = "--" + k
            if key in ("--train_series", "--val_series") and v:
                argv.append(key)
                argv.extend(v.split())
            else:
                argv.append(key)
                if not isinstance(v, bool):
                    argv.append(str(v))
        self.log_line.emit("Command: " + " ".join(argv))
        self.log_line.emit("")
        self.start(sys.executable, argv)


class InferenceWorker(QThread):
    """Runs inference in background and emits result image path. Supports single image or folder of frames."""
    finished_success = Signal(str)  # output_dir
    finished_error = Signal(str)

    def __init__(self, ref_path, def_path, disp_ckpt, strain_ckpt, output_dir, device, roi=None, infer_size=256, output_stride=1):
        super().__init__()
        self.ref_path = ref_path
        self.def_path = def_path
        self.disp_ckpt = disp_ckpt
        self.strain_ckpt = strain_ckpt
        self.output_dir = output_dir
        self.device = device
        self.roi = roi
        self.infer_size = infer_size
        self.output_stride = output_stride

    def run(self):
        try:
            from inference import run_inference
            _IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
            def_path = Path(self.def_path)

            if def_path.is_dir():
                images = sorted(
                    p for p in def_path.iterdir()
                    if p.suffix.lower() in _IMAGE_EXTS and p.is_file()
                    and not p.name.startswith("._")  # skip macOS resource forks
                )
                if not images:
                    self.finished_error.emit(f"No image files found in {def_path}")
                    return
                for def_img in images:
                    run_inference(
                        self.ref_path,
                        str(def_img),
                        displacement_checkpoint=self.disp_ckpt or None,
                        strain_checkpoint=self.strain_ckpt or None,
                        device=self.device,
                        output_dir=self.output_dir,
                        frame_id=def_img.stem,
                        roi=self.roi,
                        infer_size=self.infer_size,
                        output_stride=self.output_stride,
                    )
                # Write one CSV with average values per frame for the sequence
                csv_dir = Path(self.output_dir) / "csv"
                if csv_dir.exists():
                    value_cols = ["u", "v", "e1", "e2", "gamma", "sigma", "exx", "exxsh"]
                    rows = []
                    for def_img in images:
                        frame_id = def_img.stem
                        fp = csv_dir / f"{frame_id}.csv"
                        if not fp.exists():
                            continue
                        df = pd.read_csv(fp)
                        avail = [c for c in value_cols if c in df.columns]
                        if not avail:
                            continue
                        row = {"frame": frame_id}
                        for c in avail:
                            row[c] = df[c].mean()
                        rows.append(row)
                    if rows:
                        pd.DataFrame(rows).to_csv(csv_dir / "summary.csv", index=False)
                self.finished_success.emit(str(Path(self.output_dir)))
            else:
                run_inference(
                    self.ref_path,
                    self.def_path,
                    displacement_checkpoint=self.disp_ckpt or None,
                    strain_checkpoint=self.strain_ckpt or None,
                    device=self.device,
                    output_dir=self.output_dir,
                    frame_id=Path(self.def_path).stem,
                    roi=self.roi,
                    infer_size=self.infer_size,
                    output_stride=self.output_stride,
                )
                self.finished_success.emit(self.output_dir)
        except Exception as e:
            self.finished_error.emit(str(e))


class NeuralDICMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Neural DIC – Train & Inference")
        self.setMinimumSize(820, 680)
        self.resize(920, 720)

        self.training_process = None
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)

        tabs = QTabWidget()
        tabs.addTab(self._build_shiftia_tab(), "Shiftia (Displacement)")
        tabs.addTab(self._build_tensia_tab(), "Tensia (Strain)")
        tabs.addTab(self._build_inference_tab(), "Inference")
        tabs.addTab(self._build_visualize_tab(), "Visualize")
        layout.addWidget(tabs)

        scroll.setWidget(content)
        self.setCentralWidget(scroll)
        self._create_menu()

    def _create_menu(self):
        menu = self.menuBar().addMenu("Help")
        act = QAction("About", self)
        act.triggered.connect(self._about)
        menu.addAction(act)

    def _browse_ref_and_load_roi(self):
        """Browse for reference image and load it into ROI selector."""
        start = self.inf_ref.text().strip() or str(_script_dir)
        if start and Path(start).exists():
            start = str(Path(start).parent) if Path(start).is_file() else start
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose reference image", start,
            "Images (*.jpg *.jpeg *.png *.bmp)"
        )
        if path:
            self.inf_ref.setText(path)
            self.common_roi_image.setText(path)
            self.roi_selector.load_image(path)

    def _load_ref_for_roi(self):
        """Load reference image into ROI selector for drawing."""
        path = self.inf_ref.text().strip()
        if not path or not Path(path).exists():
            QMessageBox.warning(
                self, "ROI",
                "Please set a reference image first.",
            )
            return
        self.common_roi_image.setText(path)
        self.roi_selector.load_image(path)

    def _load_roi_image(self):
        start = self.common_roi_image.text().strip() or self.inf_ref.text().strip() or str(_default_data_root())
        if start and Path(start).is_file():
            start = str(Path(start).parent)
        path, _ = QFileDialog.getOpenFileName(
            self, "Select image for ROI", start,
            "Images (*.jpg *.jpeg *.png *.bmp)"
        )
        if path:
            self.common_roi_image.setText(path)
            self.roi_selector.load_image(path)

    def _on_roi_changed(self, x1, y1, x2, y2):
        if x1 == 0 and y1 == 0 and x2 == 0 and y2 == 0:
            self.common_use_roi.setChecked(False)
        elif self.roi_selector.get_roi():
            self.common_use_roi.setChecked(True)

    def _clear_roi(self):
        self.roi_selector.clear_roi()
        self.common_use_roi.setChecked(False)

    def _about(self):
        QMessageBox.about(
            self,
            "About Neural DIC GUI",
            "Neural DIC – Train displacement (Shiftia), strain (Tensia), run inference, and visualize.\n\n"
            "Shiftia: displacement network. Tensia: strain network.\n"
            "Inference: pick reference and deformed images and a checkpoint, then Run Inference.\n"
            "Visualize: load image sequence + output CSVs to overlay contour maps.",
        )

    def _build_shiftia_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        # Paths
        paths = QGroupBox("Shiftia paths")
        paths_layout = QGridLayout()
        self.train_data_root = QLineEdit()
        self.train_data_root.setPlaceholderText("Directory containing series folders (e.g. Neural_DIC_Training_data)")
        self.train_data_root.setText(_default_data_root())
        paths_layout.addWidget(QLabel("Data root:"), 0, 0)
        paths_layout.addWidget(self.train_data_root, 0, 1)
        paths_layout.addWidget(self._browse_btn(self.train_data_root, is_dir=True), 0, 2)
        self.train_save_dir = QLineEdit()
        self.train_save_dir.setPlaceholderText("Where to save checkpoints")
        self.train_save_dir.setText(_default_save_dir())
        self.train_resume = QLineEdit()
        self.train_resume.setPlaceholderText("Optional: path to checkpoint to resume")
        self.train_resume.setToolTip("Continue training from a saved checkpoint (e.g. best_model.pth)")
        paths_layout.addWidget(QLabel("Save checkpoints to:"), 1, 0)
        paths_layout.addWidget(self.train_save_dir, 1, 1)
        paths_layout.addWidget(self._browse_btn(self.train_save_dir, is_dir=True), 1, 2)
        paths_layout.addWidget(QLabel("Resume from:"), 2, 0)
        paths_layout.addWidget(self.train_resume, 2, 1)
        paths_layout.addWidget(self._browse_btn(self.train_resume, is_dir=False, filter="Checkpoints (*.pth)"), 2, 2)
        paths.setLayout(paths_layout)
        layout.addWidget(paths)

        # Hyperparameters
        params = QGroupBox("Training options")
        params_layout = QGridLayout()
        self.train_device = QComboBox()
        self.train_device.addItems(["auto", "cpu", "cuda", "mps"])
        self.train_batch = QSpinBox()
        self.train_batch.setRange(1, 64)
        self.train_batch.setValue(2)
        self.train_epochs = QSpinBox()
        self.train_epochs.setRange(1, 10000)
        self.train_epochs.setValue(10)
        self.train_iters = QSpinBox()
        self.train_iters.setRange(1, 12)
        self.train_iters.setValue(2)
        self.train_size = QSpinBox()
        self.train_size.setRange(0, 1024)
        self.train_size.setValue(256)
        self.train_size.setSpecialValueText("Full res")
        self.train_workers = QSpinBox()
        self.train_workers.setRange(0, 16)
        self.train_workers.setValue(0)
        self.train_lr = QDoubleSpinBox()
        self.train_lr.setDecimals(6)
        self.train_lr.setRange(1e-6, 1.0)
        self.train_lr.setValue(1e-4)
        self.train_lr.setSingleStep(1e-5)
        params_layout.addWidget(QLabel("Device:"), 0, 0)
        params_layout.addWidget(self.train_device, 0, 1)
        params_layout.addWidget(QLabel("Batch size:"), 0, 2)
        params_layout.addWidget(self.train_batch, 0, 3)
        params_layout.addWidget(QLabel("Epochs:"), 1, 0)
        params_layout.addWidget(self.train_epochs, 1, 1)
        params_layout.addWidget(QLabel("RAFT iters:"), 1, 2)
        params_layout.addWidget(self.train_iters, 1, 3)
        params_layout.addWidget(QLabel("Train size (0=full):"), 2, 0)
        params_layout.addWidget(self.train_size, 2, 1)
        params_layout.addWidget(QLabel("Num workers:"), 2, 2)
        params_layout.addWidget(self.train_workers, 2, 3)
        params_layout.addWidget(QLabel("Learning rate:"), 3, 0)
        params_layout.addWidget(self.train_lr, 3, 1)
        params.setLayout(params_layout)
        layout.addWidget(params)

        # Buttons and log
        btn_layout = QHBoxLayout()
        self.train_start_btn = QPushButton("Start training")
        self.train_stop_btn = QPushButton("Stop")
        self.train_stop_btn.setEnabled(False)
        self.train_start_btn.clicked.connect(self._start_training)
        self.train_stop_btn.clicked.connect(self._stop_training)
        btn_layout.addWidget(self.train_start_btn)
        btn_layout.addWidget(self.train_stop_btn)
        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        self.train_log = QTextEdit()
        self.train_log.setReadOnly(True)
        self.train_log.setFont(QFont("Menlo", 9))
        layout.addWidget(QLabel("Log:"))
        layout.addWidget(self.train_log)

        return w

    def _build_tensia_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        # Paths
        paths = QGroupBox("Tensia paths")
        paths_layout = QGridLayout()
        self.tensia_data_root = QLineEdit()
        self.tensia_data_root.setPlaceholderText("Directory containing series folders (e.g. Neural_DIC_Training_data)")
        self.tensia_data_root.setText(_default_data_root())
        paths_layout.addWidget(QLabel("Data root:"), 0, 0)
        paths_layout.addWidget(self.tensia_data_root, 0, 1)
        paths_layout.addWidget(self._browse_btn(self.tensia_data_root, is_dir=True), 0, 2)
        self.tensia_save_dir = QLineEdit()
        self.tensia_save_dir.setPlaceholderText("Where to save checkpoints")
        self.tensia_save_dir.setText(_default_strain_save_dir())
        self.tensia_resume = QLineEdit()
        self.tensia_resume.setPlaceholderText("Optional: path to checkpoint to resume")
        paths_layout.addWidget(QLabel("Save checkpoints to:"), 1, 0)
        paths_layout.addWidget(self.tensia_save_dir, 1, 1)
        paths_layout.addWidget(self._browse_btn(self.tensia_save_dir, is_dir=True), 1, 2)
        paths_layout.addWidget(QLabel("Resume from:"), 2, 0)
        paths_layout.addWidget(self.tensia_resume, 2, 1)
        paths_layout.addWidget(self._browse_btn(self.tensia_resume, is_dir=False, filter="Checkpoints (*.pth)"), 2, 2)
        paths.setLayout(paths_layout)
        layout.addWidget(paths)

        params = QGroupBox("Training options")
        params_layout = QGridLayout()
        self.tensia_device = QComboBox()
        self.tensia_device.addItems(["auto", "cpu", "cuda", "mps"])
        self.tensia_batch = QSpinBox()
        self.tensia_batch.setRange(1, 64)
        self.tensia_batch.setValue(2)
        self.tensia_epochs = QSpinBox()
        self.tensia_epochs.setRange(1, 10000)
        self.tensia_epochs.setValue(10)
        self.tensia_workers = QSpinBox()
        self.tensia_workers.setRange(0, 16)
        self.tensia_workers.setValue(0)
        self.tensia_lr = QDoubleSpinBox()
        self.tensia_lr.setDecimals(6)
        self.tensia_lr.setRange(1e-6, 1.0)
        self.tensia_lr.setValue(1e-4)
        self.tensia_lr.setSingleStep(1e-5)
        params_layout.addWidget(QLabel("Device:"), 0, 0)
        params_layout.addWidget(self.tensia_device, 0, 1)
        params_layout.addWidget(QLabel("Batch size:"), 0, 2)
        params_layout.addWidget(self.tensia_batch, 0, 3)
        params_layout.addWidget(QLabel("Epochs:"), 1, 0)
        params_layout.addWidget(self.tensia_epochs, 1, 1)
        params_layout.addWidget(QLabel("Train size (0=full):"), 1, 2)
        self.tensia_train_size = QSpinBox()
        self.tensia_train_size.setRange(0, 1024)
        self.tensia_train_size.setValue(256)
        self.tensia_train_size.setSpecialValueText("Full res")
        params_layout.addWidget(self.tensia_train_size, 1, 3)
        params_layout.addWidget(QLabel("Num workers:"), 2, 0)
        params_layout.addWidget(self.tensia_workers, 2, 1)
        params_layout.addWidget(QLabel("Learning rate:"), 2, 2)
        params_layout.addWidget(self.tensia_lr, 2, 3)
        params.setLayout(params_layout)
        layout.addWidget(params)

        btn_layout = QHBoxLayout()
        self.tensia_start_btn = QPushButton("Start training")
        self.tensia_stop_btn = QPushButton("Stop")
        self.tensia_stop_btn.setEnabled(False)
        self.tensia_start_btn.clicked.connect(self._start_tensia_training)
        self.tensia_stop_btn.clicked.connect(self._stop_training)
        btn_layout.addWidget(self.tensia_start_btn)
        btn_layout.addWidget(self.tensia_stop_btn)
        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        self.tensia_log = QTextEdit()
        self.tensia_log.setReadOnly(True)
        self.tensia_log.setFont(QFont("Menlo", 9))
        layout.addWidget(QLabel("Log:"))
        layout.addWidget(self.tensia_log)

        return w

    def _build_inference_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        # Images: reference, ROI, deformed
        images = QGroupBox("Images")
        images_layout = QVBoxLayout()

        # Reference image (auto-loads into ROI selector when browsed)
        ref_row = QHBoxLayout()
        ref_row.addWidget(QLabel("Reference image:"))
        self.inf_ref = QLineEdit()
        self.inf_ref.setPlaceholderText("Reference image")
        ref_row.addWidget(self.inf_ref, 1)
        ref_browse = self._browse_btn(self.inf_ref, is_dir=False, filter="Images (*.jpg *.jpeg *.png *.bmp)")
        ref_browse.clicked.disconnect()  # disconnect default
        ref_browse.clicked.connect(self._browse_ref_and_load_roi)
        ref_row.addWidget(ref_browse)
        images_layout.addLayout(ref_row)

        # ROI selection
        roi_row = QHBoxLayout()
        roi_row.addWidget(QLabel("ROI (optional):"))
        self.common_roi_image = QLineEdit()
        self.common_roi_image.setPlaceholderText("Image to draw ROI on (e.g. reference image)")
        roi_row.addWidget(self.common_roi_image, 1)
        use_ref_btn = QPushButton("Use reference")
        use_ref_btn.setToolTip("Load reference image for ROI selection")
        use_ref_btn.clicked.connect(self._load_ref_for_roi)
        roi_row.addWidget(use_ref_btn)
        roi_browse_btn = QPushButton("Load…")
        roi_browse_btn.clicked.connect(self._load_roi_image)
        roi_row.addWidget(roi_browse_btn)
        self.common_use_roi = QPushButton("Use ROI")
        self.common_use_roi.setCheckable(True)
        self.common_use_roi.setChecked(False)
        roi_row.addWidget(self.common_use_roi)
        clear_roi_btn = QPushButton("Clear ROI")
        clear_roi_btn.clicked.connect(self._clear_roi)
        roi_row.addWidget(clear_roi_btn)
        images_layout.addLayout(roi_row)
        self.roi_selector = ROISelectorWidget()
        self.roi_selector.setMaximumHeight(220)
        self.roi_selector.roi_changed.connect(self._on_roi_changed)
        images_layout.addWidget(QLabel("Drag rectangle on image to select ROI:"))
        images_layout.addWidget(self.roi_selector)

        # Deformed image(s)
        def_row = QHBoxLayout()
        def_row.addWidget(QLabel("Deformed image:"))
        self.inf_def = QLineEdit()
        self.inf_def.setPlaceholderText("Deformed image or folder with multiple frames")
        def_row.addWidget(self.inf_def, 1)
        def_browse_btn = self._browse_btn(self.inf_def, is_dir=False, filter="Images (*.jpg *.jpeg *.png *.bmp)")
        def_browse_btn.setText("File…")
        def_row.addWidget(def_browse_btn)
        def_folder_btn = QPushButton("Folder…")
        def_folder_btn.setToolTip("Select a folder with multiple frame images")
        def_folder_btn.clicked.connect(self._browse_deformed_folder)
        def_row.addWidget(def_folder_btn)
        load_series_btn = QPushButton("Load from series…")
        load_series_btn.setToolTip("Pick a series folder to set ref=001.jpg and deformed image")
        load_series_btn.clicked.connect(self._load_inference_from_series)
        def_row.addWidget(load_series_btn)
        images_layout.addLayout(def_row)

        images.setLayout(images_layout)
        layout.addWidget(images)

        # Models & output
        options = QGroupBox("Models & output")
        options_layout = QGridLayout()
        self.inf_disp_ckpt = QLineEdit()
        self.inf_disp_ckpt.setPlaceholderText("Displacement model checkpoint (best_model.pth)")
        self.inf_strain_ckpt = QLineEdit()
        self.inf_strain_ckpt.setPlaceholderText("Optional: strain model checkpoint")
        self.inf_output = QLineEdit()
        self.inf_output.setPlaceholderText("Output directory")
        self.inf_output.setText(_default_output_dir())
        self.inf_device = QComboBox()
        self.inf_device.addItems(["auto", "cpu", "cuda", "mps"])
        options_layout.addWidget(QLabel("Displacement model:"), 0, 0)
        options_layout.addWidget(self.inf_disp_ckpt, 0, 1)
        options_layout.addWidget(self._browse_btn(self.inf_disp_ckpt, is_dir=False, filter="Checkpoints (*.pth)"), 0, 2)
        options_layout.addWidget(QLabel("Strain model (optional):"), 1, 0)
        options_layout.addWidget(self.inf_strain_ckpt, 1, 1)
        options_layout.addWidget(self._browse_btn(self.inf_strain_ckpt, is_dir=False, filter="Checkpoints (*.pth)"), 1, 2)
        options_layout.addWidget(QLabel("Output directory:"), 2, 0)
        options_layout.addWidget(self.inf_output, 2, 1)
        options_layout.addWidget(self._browse_btn(self.inf_output, is_dir=True), 2, 2)
        options_layout.addWidget(QLabel("Device:"), 3, 0)
        options_layout.addWidget(self.inf_device, 3, 1)
        self.inf_infer_size = QSpinBox()
        self.inf_infer_size.setRange(0, 1024)
        self.inf_infer_size.setValue(256)
        self.inf_infer_size.setSpecialValueText("Full res")
        self.inf_infer_size.setToolTip("Resize to this before inference (smaller = faster)")
        self.inf_output_stride = QSpinBox()
        self.inf_output_stride.setRange(1, 16)
        self.inf_output_stride.setValue(1)
        self.inf_output_stride.setToolTip("Subsample output (1=all points, 2=every 2nd, etc.)")
        options_layout.addWidget(QLabel("Infer size (0=full):"), 4, 0)
        options_layout.addWidget(self.inf_infer_size, 4, 1)
        options_layout.addWidget(QLabel("Output stride:"), 4, 2)
        options_layout.addWidget(self.inf_output_stride, 4, 3)
        options.setLayout(options_layout)
        layout.addWidget(options)

        # Run and result
        self.inf_run_btn = QPushButton("Run inference")
        self.inf_run_btn.clicked.connect(self._run_inference)
        layout.addWidget(self.inf_run_btn)

        result_label = QLabel("Result (displacement field):")
        layout.addWidget(result_label)
        self.inf_result_label = QLabel()
        self.inf_result_label.setMinimumSize(400, 300)
        self.inf_result_label.setAlignment(Qt.AlignCenter)
        self.inf_result_label.setStyleSheet("background-color: #2d2d2d; color: #888;")
        self.inf_result_label.setText("Run inference to see displacement.png here.")
        scroll = QScrollArea()
        scroll.setWidget(self.inf_result_label)
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll)

        return w

    def _build_visualize_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        inputs = QGroupBox("Inputs")
        inputs_layout = QGridLayout()
        self.viz_img_folder = QLineEdit()
        self.viz_img_folder.setPlaceholderText("Folder with image sequence (001.jpg, 002.jpg, ...)")
        self.viz_img_folder.setText(_default_data_root())
        self.viz_output_folder = QLineEdit()
        self.viz_output_folder.setPlaceholderText("Output folder with csv/ and npy/ subdirs (001.csv, 002.csv, ...)")
        self.viz_output_folder.setText(_default_output_dir())
        inputs_layout.addWidget(QLabel("Image folder:"), 0, 0)
        inputs_layout.addWidget(self.viz_img_folder, 0, 1)
        inputs_layout.addWidget(self._browse_btn(self.viz_img_folder, is_dir=True), 0, 2)
        inputs_layout.addWidget(QLabel("Output folder:"), 1, 0)
        inputs_layout.addWidget(self.viz_output_folder, 1, 1)
        inputs_layout.addWidget(self._browse_btn(self.viz_output_folder, is_dir=True), 1, 2)
        inputs.setLayout(inputs_layout)
        layout.addWidget(inputs)

        controls = QHBoxLayout()
        self.viz_frame_combo = QComboBox()
        self.viz_frame_combo.setMinimumWidth(120)
        self.viz_frame_combo.currentIndexChanged.connect(self._update_visualize_display)
        controls.addWidget(QLabel("Frame:"))
        controls.addWidget(self.viz_frame_combo)
        self.viz_field_combo = QComboBox()
        self.viz_field_combo.addItems(["u", "v", "e1", "e2", "gamma", "sigma", "exx", "exxsh"])
        self.viz_field_combo.currentIndexChanged.connect(self._update_visualize_display)
        controls.addWidget(QLabel("Field:"))
        controls.addWidget(self.viz_field_combo)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._refresh_visualize_frames)
        controls.addWidget(refresh_btn)
        controls.addStretch()
        layout.addLayout(controls)

        self.viz_result_label = QLabel()
        self.viz_result_label.setMinimumSize(500, 400)
        self.viz_result_label.setAlignment(Qt.AlignCenter)
        self.viz_result_label.setStyleSheet("background-color: #2d2d2d; color: #888;")
        self.viz_result_label.setText("Set Image folder and Output folder, then Refresh to load frames.")
        scroll = QScrollArea()
        scroll.setWidget(self.viz_result_label)
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll)

        return w

    def _refresh_visualize_frames(self):
        """Scan output/csv/ for numbered CSVs and populate frame combo."""
        out_dir = Path(self.viz_output_folder.text().strip())
        img_dir = Path(self.viz_img_folder.text().strip())
        if not out_dir.exists() or not img_dir.exists():
            QMessageBox.warning(
                self, "Visualize",
                "Image folder and Output folder must exist."
            )
            return
        csv_dir = out_dir / "csv"
        frames = []
        if csv_dir.exists():
            for p in sorted(csv_dir.glob("*.csv")):
                stem = p.stem
                img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
                if any((img_dir / f"{stem}{ext}").exists() for ext in img_exts):
                    frames.append(stem)
        self.viz_frame_combo.clear()
        self.viz_frame_combo.addItems(frames)
        if frames:
            self._update_visualize_display()

    def _update_visualize_display(self):
        """Load image + CSV and draw contour overlay."""
        frame = self.viz_frame_combo.currentText()
        if not frame:
            return
        field = self.viz_field_combo.currentText()
        out_dir = Path(self.viz_output_folder.text().strip())
        img_dir = Path(self.viz_img_folder.text().strip())
        csv_path = out_dir / "csv" / f"{frame}.csv"
        img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        img_path = None
        for ext in img_exts:
            cand = img_dir / f"{frame}{ext}"
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            self.viz_result_label.setText(f"No image found for frame {frame}")
            return
        if not csv_path.exists():
            self.viz_result_label.setText(f"No CSV for frame {frame}")
            return
        try:
            from PIL import Image
            from scipy.interpolate import griddata
            img = Image.open(img_path).convert("RGB")
            img_arr = np.array(img)
            img_h, img_w = img_arr.shape[:2]
            df = pd.read_csv(csv_path)
            if field not in df.columns:
                self.viz_result_label.setText(f"Column '{field}' not in CSV")
                return
            x = df["x_c"].values
            y = df["y_c"].values
            z = df[field].values
            xi = np.arange(img_w, dtype=float)
            yi = np.arange(img_h, dtype=float)
            Xi, Yi = np.meshgrid(xi, yi)
            # Dense grid (results.csv from inference): pivot is fast and exact
            if len(df) == img_h * img_w and len(np.unique(x)) == img_w and len(np.unique(y)) == img_h:
                pivoted = df.pivot(index="y_c", columns="x_c", values=field)
                Z = pivoted.reindex(index=np.arange(img_h), columns=np.arange(img_w)).values
                if np.any(np.isnan(Z)):
                    Z = griddata((x, y), z, (Xi, Yi), method="linear", fill_value=np.nanmean(z))
                    Z = np.nan_to_num(Z, nan=np.nanmean(z))
            else:
                # Sparse grid or size mismatch: interpolate onto image grid
                Z = griddata((x, y), z, (Xi, Yi), method="linear", fill_value=np.nanmean(z))
                Z = np.nan_to_num(Z, nan=np.nanmean(z))
            if not np.isfinite(Z).any():
                self.viz_result_label.setText(f"No valid data for field '{field}'")
                return
            # Resize Z if CSV grid differs from image size
            if Z.shape[0] != img_h or Z.shape[1] != img_w:
                Z_min, Z_max = Z.min(), Z.max()
                Z_img = Image.fromarray(
                    ((Z - Z_min) / (Z_max - Z_min + 1e-8) * 255).astype(np.uint8)
                )
                Z_img = Z_img.resize((img_w, img_h), Image.Resampling.BILINEAR)
                Z = np.array(Z_img).astype(float) / 255.0 * (Z_max - Z_min) + Z_min
            fig, ax = plt.subplots(figsize=(10, 8), dpi=100)
            ax.imshow(img_arr)
            Y = np.arange(img_h)
            X = np.arange(img_w)
            contour = ax.contourf(X, Y, Z, levels=12, alpha=0.6, cmap="jet")
            plt.colorbar(contour, ax=ax, label=field)
            ax.set_title(f"{field} - Frame {frame}")
            ax.set_xlim(0, img_w)
            ax.set_ylim(img_h, 0)
            buf = io.BytesIO()
            plt.savefig(buf, format="png", bbox_inches="tight", dpi=100)
            plt.close(fig)
            buf.seek(0)
            pix = QPixmap()
            pix.loadFromData(buf.getvalue())
            if not pix.isNull():
                self.viz_result_label.setPixmap(
                    pix.scaled(700, 550, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
        except Exception as e:
            self.viz_result_label.setText(f"Error: {e}")

    def _browse_btn(self, line_edit, is_dir=True, filter=None):
        btn = QPushButton("Browse…")
        def choose():
            start = line_edit.text().strip() or str(_script_dir)
            if not is_dir and start:
                start = str(Path(start).parent) if Path(start).exists() else start
            if is_dir:
                path = QFileDialog.getExistingDirectory(self, "Choose directory", start)
            else:
                path, _ = QFileDialog.getOpenFileName(self, "Choose file", start, filter or "All files (*)")
            if path:
                line_edit.setText(path)
        btn.clicked.connect(choose)
        return btn

    def _browse_deformed_folder(self):
        """Select a folder containing multiple frame images."""
        start = self.inf_def.text().strip() or str(_default_data_root())
        if start and Path(start).is_file():
            start = str(Path(start).parent)
        folder = QFileDialog.getExistingDirectory(
            self, "Select folder with deformed frames (002.jpg, 003.jpg, ...)", start
        )
        if folder:
            self.inf_def.setText(folder)

    def _load_inference_from_series(self):
        """Pick a series folder and set ref=001.jpg, then pick deformed image."""
        start = str(_default_data_root())
        folder = QFileDialog.getExistingDirectory(
            self, "Select series folder (e.g. contains 001.jpg, 002.jpg...)", start
        )
        if not folder:
            return
        folder = Path(folder)
        ref_path = folder / "001.jpg"
        if not ref_path.exists():
            QMessageBox.warning(
                self, "Load from series",
                f"001.jpg not found in {folder.name}. Expected reference image 001.jpg in the series folder."
            )
            return
        self.inf_ref.setText(str(ref_path))
        deformed_path, _ = QFileDialog.getOpenFileName(
            self, "Select deformed image (002.jpg, 003.jpg, etc.)",
            str(folder), "Images (*.jpg *.jpeg *.png *.bmp)"
        )
        if deformed_path:
            self.inf_def.setText(deformed_path)

    def _start_training(self):
        resume = self.train_resume.text().strip() or None
        args = {
            "data_root": self.train_data_root.text().strip(),
            "save_dir": self.train_save_dir.text().strip(),
            "device": self.train_device.currentText(),
            "batch_size": self.train_batch.value(),
            "epochs": self.train_epochs.value(),
            "iters": self.train_iters.value(),
            "num_workers": self.train_workers.value(),
            "lr": self.train_lr.value(),
            "train_size": self.train_size.value(),  # 0 = full res
        }
        if resume:
            args["resume"] = resume
        self.train_log.clear()
        self._training_tab = "shiftia"
        self.training_process = TrainingWorker(
            str(_script_dir / "train_displacement.py"), args
        )
        self.training_process.log_line.connect(self._append_train_log)
        self.training_process.finished.connect(self._training_finished)
        self.training_process.start_training()
        self.train_start_btn.setEnabled(False)
        self.train_stop_btn.setEnabled(True)

    def _start_tensia_training(self):
        resume = self.tensia_resume.text().strip() or None
        train_size = self.tensia_train_size.value()
        args = {
            "data_root": self.tensia_data_root.text().strip(),
            "save_dir": self.tensia_save_dir.text().strip(),
            "device": self.tensia_device.currentText(),
            "batch_size": self.tensia_batch.value(),
            "epochs": self.tensia_epochs.value(),
            "num_workers": self.tensia_workers.value(),
            "lr": self.tensia_lr.value(),
            "train_size": train_size if train_size > 0 else None,
        }
        if resume:
            args["resume"] = resume
        self.tensia_log.clear()
        self._training_tab = "tensia"
        self.training_process = TrainingWorker(
            str(_script_dir / "train_strain.py"), args
        )
        self.training_process.log_line.connect(self._append_tensia_log)
        self.training_process.finished.connect(self._tensia_training_finished)
        self.training_process.start_training()
        self.tensia_start_btn.setEnabled(False)
        self.tensia_stop_btn.setEnabled(True)

    def _append_train_log(self, line):
        self.train_log.append(line)
        self.train_log.verticalScrollBar().setValue(self.train_log.verticalScrollBar().maximum())

    def _append_tensia_log(self, line):
        self.tensia_log.append(line)
        self.tensia_log.verticalScrollBar().setValue(self.tensia_log.verticalScrollBar().maximum())

    def _stop_training(self):
        if self.training_process and self.training_process.state() == QProcess.Running:
            self.training_process.terminate()
            self.training_process.waitForFinished(3000)

    def _training_finished(self):
        self.train_start_btn.setEnabled(True)
        self.train_stop_btn.setEnabled(False)
        if self.training_process:
            try:
                self.training_process.log_line.disconnect()
                self.training_process.finished.disconnect()
            except Exception:
                pass
        self.training_process = None
        self._append_train_log("\n[Training process ended.]")

    def _tensia_training_finished(self):
        self.tensia_start_btn.setEnabled(True)
        self.tensia_stop_btn.setEnabled(False)
        if self.training_process:
            try:
                self.training_process.log_line.disconnect()
                self.training_process.finished.disconnect()
            except Exception:
                pass
        self.training_process = None
        self._append_tensia_log("\n[Training process ended.]")

    def _run_inference(self):
        ref = self.inf_ref.text().strip()
        def_ = self.inf_def.text().strip()
        disp = self.inf_disp_ckpt.text().strip()
        out = self.inf_output.text().strip()
        if not ref or not def_:
            QMessageBox.warning(self, "Inference", "Please set Reference image and Deformed image.")
            return
        if not disp and not self.inf_strain_ckpt.text().strip():
            QMessageBox.warning(self, "Inference", "Please set at least Displacement model or Strain model.")
            return
        if not out:
            out = _default_output_dir()
            self.inf_output.setText(out)
        os.makedirs(out, exist_ok=True)
        self.inf_run_btn.setEnabled(False)
        self.inf_result_label.setText("Running inference…")
        roi = self.roi_selector.get_roi() if self.common_use_roi.isChecked() else None
        infer_size = self.inf_infer_size.value() or 0
        output_stride = self.inf_output_stride.value()
        self._inference_worker = InferenceWorker(
            ref, def_,
            disp or None,
            self.inf_strain_ckpt.text().strip() or None,
            out,
            self.inf_device.currentText(),
            roi=roi,
            infer_size=infer_size if infer_size > 0 else 0,
            output_stride=output_stride,
        )
        self._inference_worker.finished_success.connect(self._inference_done)
        self._inference_worker.finished_error.connect(self._inference_error)
        self._inference_worker.start()

    def _inference_done(self, output_dir):
        self.inf_run_btn.setEnabled(True)
        csv_dir = os.path.join(output_dir, "csv")
        npy_dir = os.path.join(output_dir, "npy")
        if os.path.isdir(csv_dir):
            files = sorted(f for f in os.listdir(csv_dir) if f.endswith(".csv"))
            self.inf_result_label.setText(f"Inference finished. Results: {len(files)} CSV(s) in csv/, NPY in npy/")
        else:
            self.inf_result_label.setText("Inference finished.")

    def _inference_error(self, err):
        self.inf_run_btn.setEnabled(True)
        self.inf_result_label.setText("Error: " + err)
        QMessageBox.critical(self, "Inference error", err)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Neural DIC")
    win = NeuralDICMainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
