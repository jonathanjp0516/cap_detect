import cv2
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtMultimedia import QCameraInfo


class CameraWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.current_frame = None  # 乾淨原始圖
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.cap = None

        self.setup_ui()
        self.refresh_cameras()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)  # 讓邊界貼齊

        # 頂部工具列
        top_layout = QHBoxLayout()
        top_layout.addWidget(QLabel("攝影機:"))

        self.camera_combo = QComboBox()
        self.camera_combo.currentIndexChanged.connect(self.change_camera)
        top_layout.addWidget(self.camera_combo)

        self.btn_refresh = QPushButton("重新整理")
        self.btn_refresh.clicked.connect(self.refresh_cameras)
        top_layout.addWidget(self.btn_refresh)

        self.chk_grid = QCheckBox("顯示對齊輔助線")
        self.chk_grid.setChecked(True)
        self.chk_grid.setStyleSheet("font-weight: bold; color: blue;")
        top_layout.addWidget(self.chk_grid)

        layout.addLayout(top_layout)

        # 影像顯示區
        self.image_label = QLabel("請選擇攝影機或開啟圖片...")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image_label.setStyleSheet("background-color: #222; border: 2px solid #444;")
        layout.addWidget(self.image_label)

    # --- 相機控制 API ---
    def refresh_cameras(self):
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        cameras = QCameraInfo.availableCameras()

        if not cameras:
            self.image_label.setText("未偵測到攝影機")
            self.camera_combo.addItem("無可用裝置")
        else:
            for i, cam_info in enumerate(cameras):
                self.camera_combo.addItem(cam_info.description(), i)

        self.camera_combo.blockSignals(False)
        if self.camera_combo.count() > 0:
            self.camera_combo.setCurrentIndex(0)
            self.change_camera(0)

    def change_camera(self, index):
        cam_id = self.camera_combo.itemData(index)
        if cam_id is None: return

        self.stop()
        self.cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(cam_id)

        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.resume()
        else:
            self.image_label.setText(f"無法開啟相機 {cam_id}")

    # --- 狀態控制 API ---
    def pause(self):
        """暫停相機預覽 (鎖定畫面)"""
        if self.timer.isActive():
            self.timer.stop()

    def resume(self):
        """恢復相機預覽"""
        if self.cap is not None and self.cap.isOpened():
            self.timer.start(30)

    def stop(self):
        """完全停止相機並釋放資源"""
        self.pause()
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()

    def get_current_frame(self):
        """取得當前乾淨的相機畫面供 AI 使用"""
        return self.current_frame

    # --- 影像繪製邏輯 ---
    def update_frame(self):
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self.current_frame = frame
                display_frame = frame.copy()
                if self.chk_grid.isChecked():
                    self.draw_grid(display_frame)
                self.display_image(display_frame)

    def draw_grid(self, img):
        h, w = img.shape[:2]
        cx, cy = w // 2, h // 2
        cv2.line(img, (cx, 0), (cx, h), (0, 0, 255), 2)
        cv2.line(img, (0, cy), (w, cy), (0, 0, 255), 2)
        step_x, step_y = w // 3, h // 3
        cv2.line(img, (step_x, 0), (step_x, h), (200, 200, 200), 1)
        cv2.line(img, (step_x * 2, 0), (step_x * 2, h), (200, 200, 200), 1)
        cv2.line(img, (0, step_y), (w, step_y), (200, 200, 200), 1)
        cv2.line(img, (0, step_y * 2), (w, step_y * 2), (200, 200, 200), 1)

    def display_image(self, cv_img):
        """提供給外部呼叫，強制顯示某張圖片 (例如 AI 結果圖或開啟的檔案)"""
        rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        qt_img = QImage(rgb_img.data, w, h, ch * w, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qt_img).scaled(
            self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))