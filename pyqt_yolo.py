"""
多协议视频拉流 + YOLO 智能分析融合界面

功能:
    - 多协议拉流 (RTSP/RTMP/HTTP/本地文件/摄像头)
    - 智能分析开关: 关闭时仅拉流显示, 开启时叠加分析结果
    - 算法选择: 目标检测 (YOLO11n) / 姿态估计 (YOLO11n-Pose) / 语义分割 (YOLO11n-Seg)
    - 低延迟渲染: 共享帧缓冲 + QTimer 轮询, 网络流自动跳帧

依赖: PySide6, opencv-python, numpy, ultralytics
"""

import os
import sys
import time
from urllib.parse import urlparse, urlunparse

import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QFileDialog, QMessageBox,
    QCheckBox,
)
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtCore import QThread, QMutex, QTimer, Qt, QObject, Signal
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
PROTOCOL_PRESETS = {
    "RTSP": "rtsp://",
    "RTMP": "rtmp://",
    "HTTP": "http://",
    "本地文件": "",
    "摄像头": "0",
}

AUTH_PROTOCOLS = {"RTSP", "RTMP", "HTTP"}

TRANSPORT_HINTS = {
    "RTSP": [cv2.CAP_FFMPEG],
    "RTMP": [cv2.CAP_FFMPEG],
    "HTTP": [cv2.CAP_FFMPEG],
    "本地文件": [cv2.CAP_ANY],
    "摄像头": [cv2.CAP_DSHOW, cv2.CAP_V4L2, cv2.CAP_ANY],
}

FFMPEG_LOW_LATENCY_OPTS = {
    "rtsp_transport": "tcp",
    "fflags": "nobuffer",
    "flags": "low_delay",
    "max_delay": "0",
    "analyzeduration": "500000",
    "probesize": "32768",
}

RENDER_INTERVAL_MS = 16
MAX_SKIP_GRAB = 5

# 算法配置: 名称 → (模型文件, 推理时需要的任务类型)
ALGORITHM_CONFIG = {
    "目标检测 (n)": ("yolo11n.pt", "detect"),
    "目标检测 (s)": ("yolo11s.pt", "detect"),
    "姿态估计 (n)": ("yolo11n-pose.pt", "pose"),
    "姿态估计 (s)": ("yolo11s-pose.pt", "pose"),
    "图像分类 (s)": ("yolo11s-cls.pt", "classify"),
}

# COCO17 人体骨骼连线
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (12, 14), (13, 15), (14, 16),
]

# 骨骼绘制颜色
KP_COLOR = (0, 255, 0)
LINE_COLOR = (255, 0, 0)


# ---------------------------------------------------------------------------
# URL 鉴权
# ---------------------------------------------------------------------------
def build_auth_url(raw_url: str, username: str, password: str) -> str:
    if not username:
        return raw_url
    parsed = urlparse(raw_url)
    userinfo = f"{username}:{password}" if password else username
    authed = parsed._replace(netloc=f"{userinfo}@{parsed.hostname}"
                             + (f":{parsed.port}" if parsed.port else ""))
    return urlunparse(authed)


# ---------------------------------------------------------------------------
# YOLO 分析引擎
# ---------------------------------------------------------------------------
class AnalyzeEngine:
    """YOLO 推理引擎, 支持检测/姿态/分割三种算法"""

    def __init__(self):
        self._models: dict[str, YOLO] = {}
        self._current_algo: str = ""

    def get_model(self, algo_name: str) -> YOLO:
        """获取/加载模型 (懒加载, 首次调用时加载)"""
        if algo_name not in ALGORITHM_CONFIG:
            raise ValueError(f"未知算法: {algo_name}")
        if algo_name not in self._models:
            model_file, _ = ALGORITHM_CONFIG[algo_name]
            self._models[algo_name] = YOLO(model_file)
        self._current_algo = algo_name
        return self._models[algo_name]

    @property
    def current_algo(self) -> str:
        return self._current_algo

    def run(self, frame_bgr: np.ndarray, algo_name: str, conf: float = 0.4) -> np.ndarray:
        """对 BGR 帧执行推理, 返回绘制了分析结果的 BGR 帧"""
        model = self.get_model(algo_name)
        _, task = ALGORITHM_CONFIG[algo_name]

        results = model(frame_bgr, conf=conf, verbose=False)

        if task == "pose":
            return self._draw_pose(frame_bgr, results)
        elif task == "segment":
            return self._draw_segment(frame_bgr, results)
        elif task == "classify":
            return self._draw_classify(frame_bgr, results)
        elif task == "obb":
            return self._draw_obb(frame_bgr, results)
        else:
            return self._draw_detect(frame_bgr, results)

    # ----- 绘制方法 -----
    @staticmethod
    def _draw_detect(frame: np.ndarray, results) -> np.ndarray:
        """目标检测: 绘制边界框 + 类名 + 置信度"""
        annotated = frame.copy()
        for res in results:
            boxes = res.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls[0])
                conf_val = float(box.conf[0])
                label = f"{res.names[cls_id]} {conf_val:.1%}"
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), (0, 255, 0), -1)
                cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        return annotated

    @staticmethod
    def _draw_pose(frame: np.ndarray, results) -> np.ndarray:
        """姿态估计: 绘制关键点 + 骨骼连线"""
        annotated = frame.copy()
        for res in results:
            if res.keypoints is None:
                continue
            keypoints = res.keypoints.xy.cpu().numpy()
            for person in keypoints:
                for x, y in person:
                    if x > 0 and y > 0:
                        cv2.circle(annotated, (int(x), int(y)), 4, KP_COLOR, -1)
                for p1, p2 in SKELETON:
                    x1, y1 = person[p1]
                    x2, y2 = person[p2]
                    if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                        cv2.line(annotated, (int(x1), int(y1)), (int(x2), int(y2)),
                                 LINE_COLOR, 2)
        return annotated

    @staticmethod
    def _draw_segment(frame: np.ndarray, results) -> np.ndarray:
        """语义分割: 绘制掩码叠加"""
        annotated = frame.copy()
        overlay = annotated.copy()
        for res in results:
            if res.masks is None:
                continue
            masks = res.masks.data.cpu().numpy()
            for i, mask in enumerate(masks):
                # 缩放掩码到帧尺寸
                mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
                color = ((i * 67) % 200 + 55, (i * 123) % 200 + 55, (i * 31) % 200 + 55)
                overlay[mask_resized > 0.5] = color
            # 绘制边界框和标签
            if res.boxes is not None:
                for box in res.boxes:
                    AnalyzeEngine._draw_box_label(annotated, box, res.names)
        cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, annotated)
        return annotated

    @staticmethod
    def _draw_classify(frame: np.ndarray, results) -> np.ndarray:
        """图像分类: 在画面左上角绘制 Top5 分类结果"""
        annotated = frame.copy()
        for res in results:
            probs = res.probs
            if probs is None:
                continue
            top5_idx = probs.top5
            top5_conf = probs.top5conf.cpu().numpy()
            names = res.names
            y_offset = 30
            for rank, (idx, conf_val) in enumerate(zip(top5_idx, top5_conf)):
                label = f"{rank + 1}. {names[idx]} {conf_val:.1%}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(annotated, (8, y_offset - th - 4), (12 + tw + 4, y_offset + 4),
                              (0, 0, 0), -1)
                cv2.putText(annotated, label, (12, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                y_offset += th + 14
        return annotated

    @staticmethod
    def _draw_obb(frame: np.ndarray, results) -> np.ndarray:
        """旋转目标检测: 绘制旋转边界框 + 类名 + 置信度"""
        annotated = frame.copy()
        for res in results:
            obb = res.obb
            if obb is None:
                continue
            for i in range(len(obb)):
                # 旋转框四个顶点
                pts = obb[i].xyxyxyxy[0].cpu().numpy().astype(int).reshape(4, 2)
                cv2.polylines(annotated, [pts], True, (0, 255, 0), 2)
                cls_id = int(obb[i].cls[0])
                conf_val = float(obb[i].conf[0])
                label = f"{res.names[cls_id]} {conf_val:.1%}"
                x_min = pts[:, 0].min()
                y_min = pts[:, 1].min()
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(annotated, (x_min, y_min - th - 8),
                              (x_min + tw + 4, y_min), (0, 255, 0), -1)
                cv2.putText(annotated, label, (x_min + 2, y_min - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        return annotated


# ---------------------------------------------------------------------------
# 拉流线程 (低延迟优化, 复用 test_video.py 架构)
# ---------------------------------------------------------------------------
class VideoPullThread(QThread):
    """后台拉流线程, 共享帧缓冲"""

    def __init__(self, source, api_preference: int = cv2.CAP_ANY):
        super().__init__()
        self.source = source
        self.api_preference = api_preference
        self.run_flag = True
        self.cap = None
        self._rotation_code = -1  # OpenCV rotate code, -1 表示无需旋转

        self._mutex = QMutex()
        self._latest_frame: np.ndarray | None = None
        self._frame_id = 0

        self._info_signal_obj = None
        self._error_signal_obj = None

    def get_latest_frame(self) -> tuple[np.ndarray | None, int]:
        self._mutex.lock()
        frame = self._latest_frame
        fid = self._frame_id
        self._mutex.unlock()
        return frame, fid

    def _set_frame(self, frame: np.ndarray):
        self._mutex.lock()
        self._latest_frame = frame
        self._frame_id += 1
        self._mutex.unlock()

    def run(self):
        if self._is_network_stream():
            self._set_ffmpeg_env()

        self.cap = cv2.VideoCapture(self.source, self.api_preference)
        if self._is_network_stream():
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            self._emit_error(f"无法打开视频源: {self._safe_source()}")
            return

        # 读取旋转元数据并转换为 OpenCV rotate code
        self._detect_rotation()

        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        rot_info = f" (旋转 {self._rotation_angle()}°)" if self._rotation_code >= 0 else ""
        self._emit_info(f"已连接: {w}x{h} @ {fps:.1f}fps{rot_info}")

        if self._is_network_stream():
            self._run_network(fps)
        else:
            self._run_local(fps)

    def _run_network(self, fps: float):
        while self.run_flag:
            grabbed = 0
            ret = self.cap.grab()
            if not ret:
                self._emit_info("流中断, 3s 后重连...")
                if self._reconnect():
                    continue
                else:
                    self._emit_error("重连失败, 已停止")
                    return
            while grabbed < MAX_SKIP_GRAB:
                ok = self.cap.grab()
                if ok:
                    grabbed += 1
                else:
                    break
            ret, frame = self.cap.retrieve()
            if not ret or frame is None:
                continue
            # 存储 BGR 帧 (供分析引擎使用)
            self._set_frame(self._rotate(frame))

    def _run_local(self, fps: float):
        frame_interval = 1.0 / fps if fps > 0 else 1.0 / 25.0
        next_time = time.monotonic()
        while self.run_flag:
            ret, frame = self.cap.read()
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                next_time = time.monotonic()
                continue
            self._set_frame(self._rotate(frame))
            next_time += frame_interval
            now = time.monotonic()
            sleep_s = next_time - now
            if sleep_s > 0:
                time.sleep(sleep_s)
            elif sleep_s < -1.0:
                next_time = now

    def _set_ffmpeg_env(self):
        opts_str = " ".join(f"{k}={v}" for k, v in FFMPEG_LOW_LATENCY_OPTS.items())
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = opts_str

    def _detect_rotation(self):
        """从视频元数据检测旋转角度, 转换为 OpenCV rotate code"""
        # 方法1: OpenCV 元数据属性 (部分版本支持)
        meta_angle = self.cap.get(cv2.CAP_PROP_ORIENTATION_META)
        if meta_angle > 0:
            self._rotation_code = self._angle_to_rotate_code(int(meta_angle))
            return

        # 方法2: 对本地文件用 FFmpeg 命令读取 rotation 元数据
        if isinstance(self.source, str) and os.path.isfile(self.source):
            angle = self._read_rotation_ffprobe(self.source)
            if angle > 0:
                self._rotation_code = self._angle_to_rotate_code(angle)
                return

        self._rotation_code = -1

    @staticmethod
    def _angle_to_rotate_code(angle: int) -> int:
        """角度 → OpenCV rotate code"""
        angle = angle % 360
        if angle == 90:
            return cv2.ROTATE_90_COUNTERCLOCKWISE
        elif angle == 180:
            return cv2.ROTATE_180
        elif angle == 270:
            return cv2.ROTATE_90_CLOCKWISE
        return -1

    @staticmethod
    def _read_rotation_ffprobe(filepath: str) -> int:
        """用 ffprobe 读取视频 rotation 元数据 (手机拍摄视频常见)"""
        try:
            import subprocess
            import json
            result = subprocess.run(
                ["ffprobe", "-v", "quiet", "-print_format", "json",
                 "-show_streams", "-select_streams", "v:0", filepath],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode != 0:
                return 0
            info = json.loads(result.stdout)
            streams = info.get("streams", [])
            if not streams:
                return 0
            stream = streams[0]
            # 优先读 side_data_list 中的 rotation
            for sd in stream.get("side_data_list", []):
                if "rotation" in sd:
                    rot = int(sd["rotation"])
                    return rot if rot > 0 else (360 + rot)
            # 其次读 tags 中的 rotate
            tags = stream.get("tags", {})
            if "rotate" in tags:
                return abs(int(tags["rotate"]))
            return 0
        except Exception:
            return 0

    def _rotation_angle(self) -> int:
        """当前旋转角度 (用于显示)"""
        if self._rotation_code < 0:
            return 0
        mapping = {
            cv2.ROTATE_90_COUNTERCLOCKWISE: 90,
            cv2.ROTATE_180: 180,
            cv2.ROTATE_90_CLOCKWISE: 270,
        }
        return mapping.get(self._rotation_code, 0)

    def _rotate(self, frame: np.ndarray) -> np.ndarray:
        """根据元数据旋转帧"""
        if self._rotation_code < 0:
            return frame
        return cv2.rotate(frame, self._rotation_code)

    def _emit_info(self, msg: str):
        try:
            if self._info_signal_obj is not None:
                self._info_signal_obj.emit(msg)
        except RuntimeError:
            pass

    def _emit_error(self, msg: str):
        try:
            if self._error_signal_obj is not None:
                self._error_signal_obj.emit(msg)
        except RuntimeError:
            pass

    def _safe_source(self) -> str:
        if isinstance(self.source, str) and "@" in self.source:
            parsed = urlparse(self.source)
            if parsed.username:
                netloc = f"{parsed.username}:***@"
                netloc += parsed.hostname or ""
                if parsed.port:
                    netloc += f":{parsed.port}"
                return urlunparse(parsed._replace(netloc=netloc))
        return str(self.source)

    def _is_network_stream(self) -> bool:
        return isinstance(self.source, str) and self.source.startswith(
            ("rtsp://", "rtmp://", "http://", "https://")
        )

    def _reconnect(self, max_retries: int = 3, delay_s: float = 3.0) -> bool:
        for i in range(max_retries):
            if not self.run_flag:
                return False
            time.sleep(delay_s)
            self._emit_info(f"重连中... ({i + 1}/{max_retries})")
            self.cap.release()
            if self._is_network_stream():
                self._set_ffmpeg_env()
            self.cap = cv2.VideoCapture(self.source, self.api_preference)
            if self._is_network_stream():
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if self.cap.isOpened():
                self._emit_info("重连成功")
                return True
        return False

    def stop(self):
        self.run_flag = False
        self.wait(5000)
        if self.cap is not None:
            self.cap.release()
            self.cap = None


# ---------------------------------------------------------------------------
# 信号辅助
# ---------------------------------------------------------------------------
class _SignalHelper(QObject):
    info_signal = Signal(str)
    error_signal = Signal(str)


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("视频拉流 + 智能分析")
        self.resize(1100, 750)

        self.thread: VideoPullThread | None = None
        self._sig_helper: _SignalHelper | None = None
        self._last_rendered_id = -1
        self.engine = AnalyzeEngine()

        self._init_ui()
        self._connect_signals()

        self._render_timer = QTimer(self)
        self._render_timer.timeout.connect(self._render_frame)

    # ----- UI -----
    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # --- 第一行: 协议 + 地址 + 浏览 + 播放/停止 ---
        row1 = QHBoxLayout()

        row1.addWidget(QLabel("协议:"))
        self.combo_proto = QComboBox()
        self.combo_proto.addItems(PROTOCOL_PRESETS.keys())
        self.combo_proto.setFixedWidth(85)
        row1.addWidget(self.combo_proto)

        row1.addWidget(QLabel("地址:"))
        self.edit_url = QLineEdit()
        self.edit_url.setPlaceholderText("输入视频源地址或选择本地文件/摄像头")
        row1.addWidget(self.edit_url, stretch=1)

        self.btn_browse = QPushButton("浏览...")
        self.btn_browse.setFixedWidth(65)
        row1.addWidget(self.btn_browse)

        self.btn_play = QPushButton("播放")
        self.btn_play.setFixedWidth(65)
        row1.addWidget(self.btn_play)

        self.btn_stop = QPushButton("停止")
        self.btn_stop.setFixedWidth(65)
        self.btn_stop.setEnabled(False)
        row1.addWidget(self.btn_stop)

        root.addLayout(row1)

        # --- 第二行: 用户名 + 密码 ---
        row2 = QHBoxLayout()

        self.lbl_user = QLabel("用户名:")
        row2.addWidget(self.lbl_user)
        self.edit_user = QLineEdit()
        self.edit_user.setPlaceholderText("鉴权用户名 (可选)")
        self.edit_user.setFixedWidth(160)
        row2.addWidget(self.edit_user)

        self.lbl_pass = QLabel("密码:")
        row2.addWidget(self.lbl_pass)
        self.edit_pass = QLineEdit()
        self.edit_pass.setPlaceholderText("鉴权密码 (可选)")
        self.edit_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_pass.setFixedWidth(160)
        row2.addWidget(self.edit_pass)

        row2.addStretch()
        root.addLayout(row2)

        # --- 第三行: 智能分析开关 + 算法选择 ---
        row3 = QHBoxLayout()

        self.chk_analyze = QCheckBox("智能分析")
        self.chk_analyze.setChecked(False)
        self.chk_analyze.setStyleSheet("font-weight: bold;")
        row3.addWidget(self.chk_analyze)

        row3.addWidget(QLabel("算法:"))
        self.combo_algo = QComboBox()
        self.combo_algo.addItems(ALGORITHM_CONFIG.keys())
        self.combo_algo.setFixedWidth(120)
        self.combo_algo.setEnabled(False)
        row3.addWidget(self.combo_algo)

        row3.addWidget(QLabel("置信度:"))
        self.edit_conf = QLineEdit("0.4")
        self.edit_conf.setFixedWidth(50)
        self.edit_conf.setEnabled(False)
        row3.addWidget(self.edit_conf)

        row3.addStretch()

        # 分析状态标签
        self.lbl_analyze_status = QLabel("")
        self.lbl_analyze_status.setStyleSheet("color: #2196F3; font-weight: bold;")
        row3.addWidget(self.lbl_analyze_status)

        root.addLayout(row3)

        # --- 视频显示区 ---
        self.label_video = QLabel("等待视频源...")
        self.label_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_video.setStyleSheet("background-color: #1a1a1a; color: #888;")
        self.label_video.setMinimumSize(640, 360)
        root.addWidget(self.label_video, stretch=1)

        # --- 状态栏 ---
        self.statusBar().showMessage("就绪")

    def _connect_signals(self):
        self.combo_proto.currentTextChanged.connect(self._on_proto_changed)
        self.btn_browse.clicked.connect(self._on_browse)
        self.btn_play.clicked.connect(self._on_play)
        self.btn_stop.clicked.connect(self._on_stop)
        self.chk_analyze.toggled.connect(self._on_analyze_toggled)

    # ----- 渲染 -----
    def _render_frame(self):
        """QTimer 回调: 从共享缓冲取最新帧, 按需叠加分析结果后渲染"""
        if self.thread is None:
            return

        frame_bgr, fid = self.thread.get_latest_frame()
        if frame_bgr is None or fid == self._last_rendered_id:
            return

        self._last_rendered_id = fid

        # 智能分析: 在 BGR 帧上叠加结果
        if self.chk_analyze.isChecked():
            algo = self.combo_algo.currentText()
            try:
                conf = float(self.edit_conf.text())
            except ValueError:
                conf = 0.4
            try:
                frame_bgr = self.engine.run(frame_bgr, algo, conf)
            except Exception as e:
                self.lbl_analyze_status.setText(f"推理异常: {e}")
                self.chk_analyze.setChecked(False)
                return

        # BGR → RGB → QImage
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, c = rgb.shape
        qimg = QImage(rgb.data, w, h, w * c, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.label_video.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.label_video.setPixmap(pixmap)

    # ----- 槽函数 -----
    def _on_proto_changed(self, proto: str):
        prefix = PROTOCOL_PRESETS.get(proto, "")
        self.edit_url.setPlaceholderText(
            {
                "RTSP": "rtsp://192.168.1.100:554/stream1",
                "RTMP": "rtmp://live.example.com/app/stream_key",
                "HTTP": "http://192.168.40.169:1234/video",
                "本地文件": "选择本地视频文件 (MP4/AVI/MKV...)",
                "摄像头": "摄像头序号 (0, 1, 2...)",
            }.get(proto, "")
        )
        auth_visible = proto in AUTH_PROTOCOLS
        self.edit_user.setVisible(auth_visible)
        self.edit_pass.setVisible(auth_visible)
        self.lbl_user.setVisible(auth_visible)
        self.lbl_pass.setVisible(auth_visible)

        if proto in ("本地文件", "摄像头"):
            self.btn_browse.setEnabled(proto == "本地文件")
        else:
            self.btn_browse.setEnabled(False)
            self.edit_url.setText(prefix)

    def _on_browse(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "",
            "视频文件 (*.mp4 *.avi *.mkv *.mov *.flv *.wmv);;所有文件 (*)",
        )
        if path:
            self.edit_url.setText(path)

    def _on_play(self):
        source = self.edit_url.text().strip()
        if not source:
            QMessageBox.warning(self, "提示", "请输入视频源地址")
            return

        proto = self.combo_proto.currentText()
        api_list = TRANSPORT_HINTS.get(proto, [cv2.CAP_ANY])
        api_pref = api_list[0]

        if proto == "摄像头":
            try:
                source = int(source)
            except ValueError:
                QMessageBox.warning(self, "提示", "摄像头序号必须为整数 (如 0, 1, 2)")
                return

        if proto in AUTH_PROTOCOLS:
            username = self.edit_user.text().strip()
            password = self.edit_pass.text()
            source = build_auth_url(source, username, password)

        self._stop_thread()

        self.thread = VideoPullThread(source, api_pref)
        self._sig_helper = _SignalHelper()
        self._sig_helper.info_signal.connect(self._on_info)
        self._sig_helper.error_signal.connect(self._on_error)
        self.thread._info_signal_obj = self._sig_helper.info_signal
        self.thread._error_signal_obj = self._sig_helper.error_signal

        self._last_rendered_id = -1
        self.thread.start()
        self._render_timer.start(RENDER_INTERVAL_MS)

        self.btn_play.setEnabled(False)
        self.btn_stop.setEnabled(True)
        safe = self.thread._safe_source()
        self.statusBar().showMessage(f"连接中: {safe}")

    def _on_stop(self):
        self._stop_thread()
        self.label_video.setText("已停止")
        self.btn_play.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def _on_analyze_toggled(self, checked: bool):
        """智能分析开关"""
        self.combo_algo.setEnabled(checked)
        self.edit_conf.setEnabled(checked)

        if checked:
            algo = self.combo_algo.currentText()
            model_file, _ = ALGORITHM_CONFIG[algo]
            self.lbl_analyze_status.setText(f"加载模型 {model_file} ...")
            # 懒加载模型 (首次可能需要下载)
            try:
                self.engine.get_model(algo)
                self.lbl_analyze_status.setText(f"分析中: {algo}")
            except Exception as e:
                self.lbl_analyze_status.setText(f"模型加载失败: {e}")
                self.chk_analyze.setChecked(False)
        else:
            self.lbl_analyze_status.setText("")

    def _on_info(self, msg: str):
        self.statusBar().showMessage(msg)

    def _on_error(self, msg: str):
        self.statusBar().showMessage(f"错误: {msg}")
        QMessageBox.critical(self, "拉流错误", msg)
        self.btn_play.setEnabled(True)
        self.btn_stop.setEnabled(False)

    # ----- 辅助 -----
    def _stop_thread(self):
        self._render_timer.stop()
        if self.thread is not None:
            self.thread.stop()
            self.thread = None
        if self._sig_helper is not None:
            self._sig_helper.info_signal.disconnect(self._on_info)
            self._sig_helper.error_signal.disconnect(self._on_error)
            self._sig_helper = None

    def closeEvent(self, event):
        self._stop_thread()
        event.accept()


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
