import cv2
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtMultimedia import QCameraInfo


class CameraWindow(QDialog):
    image_captured = pyqtSignal(np.ndarray)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("相機預覽")
        self.setGeometry(100, 100, 900, 700)

        self.current_frame = None  # 這是「乾淨」的原始圖
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.cap = None

        # Layout
        layout = QVBoxLayout()

        # 1. 頂部工具列 (攝影機選擇 + 格線開關)
        top_layout = QHBoxLayout()

        top_layout.addWidget(QLabel("攝影機:"))
        self.camera_combo = QComboBox()
        self.camera_combo.currentIndexChanged.connect(self.change_camera)
        top_layout.addWidget(self.camera_combo)

        self.btn_refresh = QPushButton("重新整理")
        self.btn_refresh.setFixedWidth(100)
        self.btn_refresh.clicked.connect(self.refresh_cameras)
        top_layout.addWidget(self.btn_refresh)

        #格線開關
        self.chk_grid = QCheckBox("顯示對齊輔助線")
        self.chk_grid.setChecked(True)  # 預設開啟
        self.chk_grid.setStyleSheet("font-weight: bold; font-size: 14px; color: blue;")
        top_layout.addWidget(self.chk_grid)

        layout.addLayout(top_layout)

        # 2. 顯示影像的標籤
        self.video_label = QLabel("請選擇攝影機...")
        self.video_label.setAlignment(Qt.AlignCenter)
        # 關鍵：防止視窗被撐大
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video_label.setStyleSheet("background-color: #222; border: 2px solid #444;")
        layout.addWidget(self.video_label)

        # 3. 拍照按鈕
        self.btn_capture = QPushButton("鎖定並辨識")
        self.btn_capture.setMinimumHeight(60)
        self.btn_capture.setStyleSheet("font-size: 18px; font-weight: bold; background-color: #d9534f; color: white;")
        self.btn_capture.clicked.connect(self.take_photo)
        layout.addWidget(self.btn_capture)

        self.setLayout(layout)

        # 初始化
        self.refresh_cameras()

    def refresh_cameras(self):
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        cameras = QCameraInfo.availableCameras()
        if not cameras:
            self.video_label.setText("未偵測到攝影機")
            self.camera_combo.addItem("無可用裝置")
            self.btn_capture.setEnabled(False)
        else:
            for i, cam_info in enumerate(cameras):
                self.camera_combo.addItem(cam_info.description(), i)
            self.btn_capture.setEnabled(True)
        self.camera_combo.blockSignals(False)
        if self.camera_combo.count() > 0:
            self.camera_combo.setCurrentIndex(0)
            self.change_camera(0)

    def change_camera(self, index):
        cam_id = self.camera_combo.itemData(index)
        if cam_id is None: return

        self.timer.stop()
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()

        self.cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(cam_id)

        if self.cap.isOpened():
            # 設定高解析度以便看清細節
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.timer.start(30)
        else:
            self.video_label.setText(f"無法開啟相機 {cam_id}")

    def draw_grid_on_image(self, img):
        h, w = img.shape[:2]
        color_cross = (0, 0, 255)  # 紅色 (中心線)
        color_grid = (200, 200, 200)  # 淺灰色 (九宮格)
        thickness = 1

        # 1.Center Cross
        cx, cy = w // 2, h // 2
        cv2.line(img, (cx, 0), (cx, h), color_cross, 2)  # 垂直中線
        cv2.line(img, (0, cy), (w, cy), color_cross, 2)  # 水平中線

        # 2.Rule of Thirds Grid
        step_x = w // 3
        step_y = h // 3

        # 兩條垂直線
        cv2.line(img, (step_x, 0), (step_x, h), color_grid, thickness)
        cv2.line(img, (step_x * 2, 0), (step_x * 2, h), color_grid, thickness)
        # 兩條水平線
        cv2.line(img, (0, step_y), (w, step_y), color_grid, thickness)
        cv2.line(img, (0, step_y * 2), (w, step_y * 2), color_grid, thickness)

    def update_frame(self):
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # 【重要】保存乾淨的原始圖，這張是要傳給 AI 的
                self.current_frame = frame

                # 建立一個「顯示專用」的副本
                display_frame = frame.copy()

                # 如果有勾選輔助線，就畫在副本上
                if self.chk_grid.isChecked():
                    self.draw_grid_on_image(display_frame)

                # 轉成 Qt 格式顯示
                rgb_img = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_img.shape
                bytes_per_line = ch * w
                qt_img = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format_RGB888)

                self.video_label.setPixmap(QPixmap.fromImage(qt_img).scaled(
                    self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def take_photo(self):
        if self.current_frame is not None:
            self.timer.stop()
            self.cap.release()
            # 傳出去的是沒有格線的乾淨原圖 (self.current_frame)
            self.image_captured.emit(self.current_frame)
            self.accept()
        else:
            QMessageBox.warning(self, "錯誤", "目前沒有畫面")

    def closeEvent(self, event):
        self.timer.stop()
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        super().closeEvent(event)