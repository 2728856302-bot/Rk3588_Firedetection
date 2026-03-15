import os
import shutil
import subprocess
import sys
import time

import cv2
import yaml
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGridLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from func import myFunc
from rknnpool import rknnPoolExecutor


def load_config(config_path="config.yaml"):
    defaults = {
        "model_path": "./model/best_yolo11n.rknn",
        "thread_count": 3,
        "frame_width": 640,
        "frame_height": 480,
        "camera_source": "/dev/video11",
        "camera_candidates": ["/dev/video11"],
        "camera_backend": "auto",
        "camera_auto_detect": True,
        "camera_prefer_kind": "auto",
        "camera_format": "NV12",
        "camera_fps": 30,
        "camera_pipeline": "",
    }

    try:
        with open(config_path, "r", encoding="utf-8") as file:
            loaded = yaml.safe_load(file) or {}
        if isinstance(loaded, dict):
            defaults.update(loaded)
    except Exception:
        pass

    return defaults


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()

        self.config = load_config()
        self.screen_rect = QApplication.primaryScreen().availableGeometry()
        self.scale_factor = self.calculate_scale_factor(
            self.screen_rect.width(), self.screen_rect.height()
        )
        self.compact_mode = None
        self.current_frame = None

        self.setWindowTitle("智能火灾检测平台")
        self.resize_for_screen()

        self.cap = None
        self.pool = None
        self.camera_probe_cache = {}
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.frame_count = 0
        self.last_time = time.time()

        self.build_ui()
        self.bind_signals()
        self.apply_styles()
        self.update_responsive_layout(force=True)

    def calculate_scale_factor(self, screen_width, screen_height):
        base_width = 1280
        base_height = 800
        factor = min(screen_width / base_width, screen_height / base_height)
        return max(0.65, min(factor, 1.15))

    def scale_px(self, value, minimum=0):
        return max(minimum, int(value * self.scale_factor))

    def is_small_screen(self):
        return self.screen_rect.width() <= 1024 or self.screen_rect.height() <= 600

    def resize_for_screen(self):
        target_width = max(640, int(self.screen_rect.width() * 0.96))
        target_height = max(420, int(self.screen_rect.height() * 0.96))
        self.resize(target_width, target_height)
        self.move(self.screen_rect.topLeft())
        self.setMinimumSize(640, 420)

    def video_min_height(self):
        height_by_screen = int(self.screen_rect.height() * 0.38)
        return max(170, height_by_screen)

    def set_status_message(self, message):
        self.current_frame = None
        self.video_label.clear()
        self.video_label.setText(message)

    def normalize_camera_source(self, source):
        if isinstance(source, str):
            stripped = source.strip()
            if stripped.isdigit():
                return int(stripped)
            return stripped
        return source

    def is_gstreamer_pipeline(self, source):
        return isinstance(source, str) and "!" in source

    def device_path_from_source(self, source):
        if isinstance(source, int):
            return f"/dev/video{source}"
        if isinstance(source, str) and source.startswith("/dev/video"):
            return source
        return None

    def build_gstreamer_pipeline(self, source):
        custom_pipeline = str(self.config.get("camera_pipeline", "")).strip()
        if custom_pipeline:
            return custom_pipeline

        if self.is_gstreamer_pipeline(source):
            return source

        device_path = self.device_path_from_source(source)
        if device_path is None:
            return None

        width = int(self.config.get("frame_width", 640))
        height = int(self.config.get("frame_height", 480))
        fps = int(self.config.get("camera_fps", 30))
        pixel_format = str(self.config.get("camera_format", "NV12"))

        return (
            f"v4l2src device={device_path} ! "
            f"video/x-raw,format={pixel_format},width={width},height={height},"
            f"framerate={fps}/1 ! "
            "videoconvert ! video/x-raw,format=BGR ! "
            "appsink drop=true max-buffers=1 sync=false"
        )

    def video_device_sort_key(self, device_path):
        name = os.path.basename(str(device_path))
        digits = "".join(ch for ch in name if ch.isdigit())
        return int(digits) if digits else 9999

    def get_sysfs_device_name(self, device_path):
        name = os.path.basename(str(device_path))
        sysfs_path = os.path.join("/sys/class/video4linux", name, "name")
        try:
            with open(sysfs_path, "r", encoding="utf-8") as file:
                return file.read().strip()
        except Exception:
            return ""

    def get_v4l2_capabilities(self, device_path):
        if device_path in self.camera_probe_cache:
            return self.camera_probe_cache[device_path]

        text = ""
        if os.name == "posix" and shutil.which("v4l2-ctl"):
            try:
                result = subprocess.run(
                    ["v4l2-ctl", "-D", "-d", str(device_path)],
                    capture_output=True,
                    text=True,
                    timeout=2,
                    check=False,
                )
                text = "\n".join(
                    part.strip() for part in [result.stdout, result.stderr] if part.strip()
                )
            except Exception:
                text = ""

        self.camera_probe_cache[device_path] = text
        return text

    def is_capture_device(self, device_path):
        caps = self.get_v4l2_capabilities(device_path).lower()
        if not caps:
            return True
        if "not a video capture device" in caps:
            return False
        return "video capture" in caps

    def parse_v4l2_device_groups(self):
        if os.name != "posix" or not shutil.which("v4l2-ctl"):
            return []

        try:
            result = subprocess.run(
                ["v4l2-ctl", "--list-devices"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
        except Exception:
            return []

        text = "\n".join(
            part.strip("\n") for part in [result.stdout, result.stderr] if part.strip()
        )
        groups = []
        current = None

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue

            if stripped.endswith(":") and not stripped.startswith("/dev/"):
                current = {"label": stripped[:-1], "nodes": []}
                groups.append(current)
                continue

            if stripped.startswith("/dev/") and current is not None:
                current["nodes"].append(stripped)

        return groups

    def classify_camera_kind(self, label, device_path):
        sysfs_name = self.get_sysfs_device_name(device_path)
        text = f"{label} {sysfs_name} {device_path}".lower()

        if any(keyword in text for keyword in ["hdmirx", "statistics", "statistic", "metadata"]):
            return None, -1

        if "ov13855" in text or "rkisp_mainpath" in text or "mainpath" in text:
            return "ov13855", 120
        if "uvc" in text or "usb" in text:
            return "uvc", 90
        if "rkisp" in text:
            return "rkisp", 80
        if "camera" in text:
            return "camera", 70
        if "rkcif" in text:
            return "rkcif", 50
        return "generic", 40

    def detect_camera_candidates(self):
        candidates = []
        preferred_source = self.normalize_camera_source(
            self.config.get("camera_source", "/dev/video11")
        )
        preferred_kind = str(self.config.get("camera_prefer_kind", "auto")).strip().lower()

        for group in self.parse_v4l2_device_groups():
            label = group.get("label", "")
            for node in group.get("nodes", []):
                if not node.startswith("/dev/video"):
                    continue
                if not self.is_capture_device(node):
                    continue

                kind, priority = self.classify_camera_kind(label, node)
                if kind is None:
                    continue

                if preferred_kind != "auto" and preferred_kind == kind:
                    priority += 20
                if preferred_source == node:
                    priority += 15

                candidates.append(
                    {
                        "device_path": node,
                        "label": label,
                        "kind": kind,
                        "priority": priority,
                    }
                )

        candidates.sort(
            key=lambda item: (-item["priority"], self.video_device_sort_key(item["device_path"]))
        )
        return candidates

    def add_attempt_if_needed(self, attempts, label, source, backend):
        for item in attempts:
            if item["label"] == label and item["backend"] == backend:
                return
        attempts.append({"label": label, "source": source, "backend": backend})

    def append_attempts_for_source(self, attempts, source, backend_mode, preferred_kind="generic"):
        pipeline = self.build_gstreamer_pipeline(source)
        device_path = self.device_path_from_source(source)
        open_source = device_path if device_path is not None else source

        if backend_mode == "gstreamer":
            if pipeline is not None:
                self.add_attempt_if_needed(
                    attempts, f"GST:{device_path or source}", pipeline, cv2.CAP_GSTREAMER
                )
            return

        if backend_mode == "v4l2":
            self.add_attempt_if_needed(attempts, str(open_source), open_source, cv2.CAP_V4L2)
            return

        if backend_mode == "opencv":
            self.add_attempt_if_needed(attempts, str(open_source), open_source, cv2.CAP_ANY)
            return

        if preferred_kind in ("ov13855", "rkisp", "rkcif"):
            if pipeline is not None:
                self.add_attempt_if_needed(
                    attempts, f"GST:{device_path or source}", pipeline, cv2.CAP_GSTREAMER
                )
            self.add_attempt_if_needed(attempts, str(open_source), open_source, cv2.CAP_V4L2)
            return

        self.add_attempt_if_needed(attempts, str(open_source), open_source, cv2.CAP_V4L2)
        if pipeline is not None:
            self.add_attempt_if_needed(
                attempts, f"GST:{device_path or source}", pipeline, cv2.CAP_GSTREAMER
            )

    def get_camera_attempts(self):
        attempts = []
        backend_mode = str(self.config.get("camera_backend", "auto")).strip().lower()

        if self.config.get("camera_auto_detect", True):
            for candidate in self.detect_camera_candidates():
                self.append_attempts_for_source(
                    attempts,
                    candidate["device_path"],
                    backend_mode,
                    preferred_kind=candidate["kind"],
                )
            if attempts:
                return attempts

        raw_candidates = [self.config.get("camera_source", "/dev/video11")]
        extra_candidates = self.config.get("camera_candidates", [])
        if not isinstance(extra_candidates, list):
            extra_candidates = [extra_candidates]
        raw_candidates.extend(extra_candidates)

        candidates = []
        for source in raw_candidates:
            normalized = self.normalize_camera_source(source)
            if normalized not in candidates:
                candidates.append(normalized)

        for source in candidates:
            self.append_attempts_for_source(attempts, source, backend_mode)

        return attempts

    def try_open_capture(self, attempt):
        source = attempt["source"]
        backend = attempt["backend"]

        if backend == cv2.CAP_ANY:
            cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source, backend)

        if not cap.isOpened():
            cap.release()
            return None

        if backend != cv2.CAP_GSTREAMER:
            device_path = self.device_path_from_source(source)
            if device_path is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.config["frame_width"]))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.config["frame_height"]))

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            return None

        return cap, frame

    def open_camera_capture(self):
        last_label = None
        for attempt in self.get_camera_attempts():
            last_label = attempt["label"]
            result = self.try_open_capture(attempt)
            if result is not None:
                cap, first_frame = result
                return attempt["label"], cap, first_frame
        return last_label, None, None

    def build_ui(self):
        self.title_label = QLabel("基于深度学习的火灾智能检测平台")
        self.title_label.setObjectName("titleLabel")
        self.title_label.setWordWrap(True)

        self.subtitle_label = QLabel("图像 / 文件夹 / 视频 / 摄像头 实时推理")
        self.subtitle_label.setObjectName("subtitleLabel")
        self.subtitle_label.setWordWrap(True)

        self.video_label = QLabel("Display Area")
        self.video_label.setObjectName("videoLabel")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumHeight(self.video_min_height())
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.mode_label = QLabel("None")
        self.mode_label.setObjectName("statusValue")
        self.fps_label = QLabel("0.0")
        self.fps_label.setObjectName("statusValue")

        self.btn_image = QPushButton("图片检测")
        self.btn_folder = QPushButton("文件夹检测")
        self.btn_video = QPushButton("视频检测")
        self.btn_camera = QPushButton("摄像头检测")
        self.btn_exit = QPushButton("退出")
        self.btn_exit.setObjectName("dangerButton")
        self.buttons = [
            self.btn_image,
            self.btn_folder,
            self.btn_video,
            self.btn_camera,
            self.btn_exit,
        ]

        button_height = max(32, int(self.screen_rect.height() * 0.06))
        button_width = self.scale_px(120, 82)
        for button in self.buttons:
            button.setCursor(Qt.PointingHandCursor)
            button.setMinimumHeight(button_height)
            button.setMinimumWidth(button_width)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(1, 100)
        self.conf_slider.setValue(50)

        self.iou_slider = QSlider(Qt.Horizontal)
        self.iou_slider.setRange(1, 100)
        self.iou_slider.setValue(50)

        self.conf_label = QLabel("Confidence: 0.50")
        self.iou_label = QLabel("IOU: 0.50")

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(
            self.scale_px(18, 8),
            self.scale_px(18, 8),
            self.scale_px(18, 8),
            self.scale_px(18, 8),
        )
        self.main_layout.setSpacing(self.scale_px(14, 8))

        self.header_card = QFrame()
        self.header_card.setObjectName("panel")
        self.header_layout = QVBoxLayout(self.header_card)
        self.header_layout.setContentsMargins(
            self.scale_px(16, 10),
            self.scale_px(12, 8),
            self.scale_px(16, 10),
            self.scale_px(12, 8),
        )
        self.header_layout.setSpacing(self.scale_px(4, 2))
        self.header_layout.addWidget(self.title_label)
        self.header_layout.addWidget(self.subtitle_label)

        self.control_card = QFrame()
        self.control_card.setObjectName("panel")
        self.control_layout = QGridLayout(self.control_card)
        self.control_layout.setContentsMargins(
            self.scale_px(12, 8),
            self.scale_px(10, 8),
            self.scale_px(12, 8),
            self.scale_px(10, 8),
        )
        self.control_layout.setHorizontalSpacing(self.scale_px(10, 6))
        self.control_layout.setVerticalSpacing(self.scale_px(10, 6))

        self.video_card = QFrame()
        self.video_card.setObjectName("panel")
        self.video_layout = QVBoxLayout(self.video_card)
        self.video_layout.setContentsMargins(
            self.scale_px(12, 8),
            self.scale_px(12, 8),
            self.scale_px(12, 8),
            self.scale_px(12, 8),
        )
        self.video_layout.addWidget(self.video_label)

        self.params_card = QFrame()
        self.params_card.setObjectName("panel")
        self.params_layout = QGridLayout(self.params_card)
        self.params_layout.setContentsMargins(
            self.scale_px(12, 8),
            self.scale_px(10, 8),
            self.scale_px(12, 8),
            self.scale_px(10, 8),
        )
        self.params_layout.setHorizontalSpacing(self.scale_px(12, 6))
        self.params_layout.setVerticalSpacing(self.scale_px(10, 6))

        self.status_card = QFrame()
        self.status_card.setObjectName("panel")
        self.status_layout = QGridLayout(self.status_card)
        self.status_layout.setContentsMargins(
            self.scale_px(12, 8),
            self.scale_px(10, 8),
            self.scale_px(12, 8),
            self.scale_px(10, 8),
        )
        self.status_layout.setHorizontalSpacing(self.scale_px(8, 6))

        self.mode_text_label = QLabel("Mode:")
        self.fps_text_label = QLabel("FPS:")
        self.status_layout.addWidget(self.mode_text_label, 0, 0)
        self.status_layout.addWidget(self.mode_label, 0, 1)
        self.status_layout.addWidget(self.fps_text_label, 0, 2)
        self.status_layout.addWidget(self.fps_label, 0, 3)
        self.status_layout.setColumnStretch(1, 1)
        self.status_layout.setColumnStretch(3, 1)

        self.main_layout.addWidget(self.header_card)
        self.main_layout.addWidget(self.control_card)
        self.main_layout.addWidget(self.video_card, 1)
        self.main_layout.addWidget(self.params_card)
        self.main_layout.addWidget(self.status_card)

    def bind_signals(self):
        self.btn_image.clicked.connect(self.image_detect)
        self.btn_folder.clicked.connect(self.folder_detect)
        self.btn_video.clicked.connect(self.video_detect)
        self.btn_camera.clicked.connect(self.camera_detect)
        self.btn_exit.clicked.connect(self.close)

        self.conf_slider.valueChanged.connect(
            lambda value: self.conf_label.setText(f"Confidence: {value / 100:.2f}")
        )
        self.iou_slider.valueChanged.connect(
            lambda value: self.iou_label.setText(f"IOU: {value / 100:.2f}")
        )

    def arrange_control_layout(self, mode):
        while self.control_layout.count():
            self.control_layout.takeAt(0)
        for index in range(5):
            self.control_layout.setColumnStretch(index, 0)

        if mode == "narrow":
            self.control_layout.addWidget(self.btn_image, 0, 0)
            self.control_layout.addWidget(self.btn_folder, 0, 1)
            self.control_layout.addWidget(self.btn_video, 1, 0)
            self.control_layout.addWidget(self.btn_camera, 1, 1)
            self.control_layout.addWidget(self.btn_exit, 2, 0, 1, 2)
            self.control_layout.setColumnStretch(0, 1)
            self.control_layout.setColumnStretch(1, 1)
            return

        if mode == "compact":
            self.control_layout.addWidget(self.btn_image, 0, 0)
            self.control_layout.addWidget(self.btn_folder, 0, 1)
            self.control_layout.addWidget(self.btn_video, 0, 2)
            self.control_layout.addWidget(self.btn_camera, 1, 0)
            self.control_layout.addWidget(self.btn_exit, 1, 1, 1, 2)
            for index in range(3):
                self.control_layout.setColumnStretch(index, 1)
            return

        for index, button in enumerate(self.buttons):
            self.control_layout.addWidget(button, 0, index)
            self.control_layout.setColumnStretch(index, 1)

    def arrange_params_layout(self, compact):
        while self.params_layout.count():
            self.params_layout.takeAt(0)
        for index in range(4):
            self.params_layout.setColumnStretch(index, 0)

        if compact:
            self.params_layout.addWidget(self.conf_label, 0, 0)
            self.params_layout.addWidget(self.conf_slider, 0, 1)
            self.params_layout.addWidget(self.iou_label, 1, 0)
            self.params_layout.addWidget(self.iou_slider, 1, 1)
            self.params_layout.setColumnStretch(1, 1)
            return

        self.params_layout.addWidget(self.conf_label, 0, 0)
        self.params_layout.addWidget(self.conf_slider, 0, 1)
        self.params_layout.addWidget(self.iou_label, 0, 2)
        self.params_layout.addWidget(self.iou_slider, 0, 3)
        self.params_layout.setColumnStretch(1, 1)
        self.params_layout.setColumnStretch(3, 1)

    def update_responsive_layout(self, force=False):
        window_width = self.width() if self.width() > 0 else self.screen_rect.width()
        if window_width < 760:
            mode = "narrow"
        elif window_width < 1150 or self.is_small_screen():
            mode = "compact"
        else:
            mode = "wide"

        if not force and mode == self.compact_mode:
            return

        self.compact_mode = mode
        self.arrange_control_layout(mode)
        self.arrange_params_layout(mode != "wide")

    def apply_styles(self):
        base_font = self.scale_px(14, 11)
        title_font = self.scale_px(25, 18)
        subtitle_font = self.scale_px(13, 10)
        video_font = self.scale_px(18, 13)
        status_font = self.scale_px(15, 11)
        panel_radius = self.scale_px(14, 10)
        button_radius = self.scale_px(10, 8)
        button_padding_v = self.scale_px(9, 6)
        button_padding_h = self.scale_px(16, 10)
        groove_height = self.scale_px(6, 4)
        handle_size = self.scale_px(16, 12)
        handle_margin = -self.scale_px(5, 3)

        self.setStyleSheet(
            f"""
            QWidget {{
                background: #0f172a;
                color: #e2e8f0;
                font-family: "Microsoft YaHei UI";
                font-size: {base_font}px;
            }}
            QFrame#panel {{
                background: #111827;
                border: 1px solid #334155;
                border-radius: {panel_radius}px;
            }}
            QLabel#titleLabel {{
                font-size: {title_font}px;
                font-weight: 700;
                color: #f8fafc;
            }}
            QLabel#subtitleLabel {{
                font-size: {subtitle_font}px;
                color: #94a3b8;
            }}
            QLabel#videoLabel {{
                background: #020617;
                border: 2px dashed #334155;
                border-radius: {self.scale_px(12, 8)}px;
                color: #64748b;
                font-size: {video_font}px;
            }}
            QLabel#statusValue {{
                color: #38bdf8;
                font-weight: 700;
                font-size: {status_font}px;
            }}
            QPushButton {{
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: {button_radius}px;
                padding: {button_padding_v}px {button_padding_h}px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background: #334155;
            }}
            QPushButton:pressed {{
                background: #475569;
            }}
            QPushButton#dangerButton {{
                background: #7f1d1d;
                border: 1px solid #b91c1c;
            }}
            QPushButton#dangerButton:hover {{
                background: #991b1b;
            }}
            QSlider::groove:horizontal {{
                height: {groove_height}px;
                background: #334155;
                border-radius: {max(2, groove_height // 2)}px;
            }}
            QSlider::sub-page:horizontal {{
                background: #22c55e;
                border-radius: {max(2, groove_height // 2)}px;
            }}
            QSlider::handle:horizontal {{
                background: #f8fafc;
                border: 1px solid #94a3b8;
                width: {handle_size}px;
                height: {handle_size}px;
                margin: {handle_margin}px 0;
                border-radius: {handle_size // 2}px;
            }}
            """
        )

    def init_pool(self):
        if self.pool:
            self.pool.release()

        self.pool = rknnPoolExecutor(
            rknnModel=self.config["model_path"],
            TPEs=self.config["thread_count"],
            func=myFunc,
        )

    def image_detect(self):
        self.stop()
        img_path, _ = QFileDialog.getOpenFileName(self, "选择图片")
        if not img_path:
            return

        self.init_pool()
        img = cv2.imread(img_path)
        if img is None:
            self.set_status_message("图片加载失败")
            return

        self.pool.put(img)
        result, _ = self.pool.get()
        self.show_frame(result)
        self.mode_label.setText("Image")

    def folder_detect(self):
        self.stop()
        folder = QFileDialog.getExistingDirectory(self, "选择文件夹")
        if not folder:
            return

        self.init_pool()
        for name in os.listdir(folder):
            path = os.path.join(folder, name)
            img = cv2.imread(path)
            if img is None:
                continue
            self.pool.put(img)
            result, _ = self.pool.get()
            self.show_frame(result)
            QApplication.processEvents()

        self.mode_label.setText("Folder")

    def video_detect(self):
        self.stop()
        path, _ = QFileDialog.getOpenFileName(self, "选择视频")
        if not path:
            return

        self.cap = cv2.VideoCapture(path)
        self.start_stream("Video")

    def camera_detect(self):
        self.stop()
        source_label, cap, first_frame = self.open_camera_capture()
        if cap is None:
            self.mode_label.setText("Camera Error")
            self.fps_label.setText("0.00")
            self.set_status_message(
                "摄像头打开失败\n"
                f"已尝试: {source_label}\n"
                "ELF2 + OV13855 请优先确认 /dev/video11 是否可预览"
            )
            return

        self.cap = cap
        self.start_stream(f"Camera ({source_label})", first_frame=first_frame)

    def start_stream(self, mode_name, first_frame=None):
        if self.cap is None or not self.cap.isOpened():
            self.mode_label.setText(f"{mode_name} Error")
            self.fps_label.setText("0.00")
            self.set_status_message(f"{mode_name} 打开失败")
            self.stop()
            return

        self.init_pool()

        preload_frames = []
        if first_frame is not None:
            preload_frames.append(first_frame)

        while len(preload_frames) < self.config["thread_count"] + 1:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                break
            preload_frames.append(frame)

        if not preload_frames:
            self.mode_label.setText(f"{mode_name} Error")
            self.fps_label.setText("0.00")
            self.set_status_message(f"{mode_name} 无法读取视频帧")
            self.stop()
            return

        for frame in preload_frames:
            self.pool.put(frame)

        self.frame_count = 0
        self.last_time = time.time()
        self.timer.start(1)
        self.mode_label.setText(mode_name)

    def stop(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None
        if self.pool:
            self.pool.release()
            self.pool = None

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.stop()
            self.mode_label.setText("Stopped")
            self.fps_label.setText("0.00")
            self.set_status_message("视频流中断或摄像头无数据")
            return

        self.pool.put(frame)
        result, _ = self.pool.get()

        self.frame_count += 1
        if self.frame_count % 30 == 0:
            now = time.time()
            fps = 30 / max(now - self.last_time, 1e-6)
            self.fps_label.setText(f"{fps:.2f}")
            self.last_time = now

        self.show_frame(result)

    def show_frame(self, frame):
        if frame is None:
            return

        self.current_frame = frame.copy()
        rgb = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
        height, width, _ = rgb.shape
        image = QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.video_label.setPixmap(pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_responsive_layout()
        if self.current_frame is not None:
            self.show_frame(self.current_frame)

    def closeEvent(self, event):
        self.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.showMaximized()
    sys.exit(app.exec())
