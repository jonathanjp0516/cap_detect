import cv2
import numpy as np
import sys
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from worker_threads import YoloWorker
from camera_window import CameraWindow

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLOv11 Defect Detector")
        self.setGeometry(100, 100, 1200, 700)

        # --- 初始化 AI Worker ---
        self.ai_worker = YoloWorker('yolo11n.pt')  # 換成你的權重
        self.ai_worker.result_ready.connect(self.update_result)  # 接線：當 AI 跑完，執行 update_result
        self.ai_worker.start()  # 啟動背景執行緒

        # --- UI 佈局 (簡化版) ---
        main_widget = QWidget()
        layout = QHBoxLayout()

        # L
        self.image_label = QLabel("請選擇圖片")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(640, 480)
        self.image_label.setStyleSheet("border: 2px dashed gray;")

        # R
        btn_layout = QVBoxLayout()

        self.btn_open = QPushButton("開啟圖片")
        self.btn_open.clicked.connect(self.open_image)

        self.btn_camera = QPushButton("開啟相機")
        self.btn_camera.clicked.connect(self.open_camera)

        self.btn_detect = QPushButton("開始偵測")
        self.btn_detect.clicked.connect(self.trigger_detect)
        self.btn_detect.setEnabled(False)  # 沒圖不能按

        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)

        btn_layout.addWidget(self.btn_open)
        btn_layout.addWidget(self.btn_camera)
        btn_layout.addWidget(self.btn_detect)
        btn_layout.addWidget(self.status_text)
        btn_layout.addStretch()

        layout.addWidget(self.image_label, 3)
        layout.addLayout(btn_layout, 1)
        main_widget.setLayout(layout)
        self.setCentralWidget(main_widget)

        # 暫存變數
        self.current_image = None  # 原始 OpenCV 圖片

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "選擇圖片")
        if path:
            self.current_image = cv2.imread(path)
            self.show_image(self.current_image)
            self.btn_detect.setEnabled(True)
            self.status_text.append(f"已載入: {path}")

    def open_camera(self):
        """ 開啟相機視窗 """
        self.cam_win = CameraWindow(self)
        # 接線：當收到 'image_captured' 訊號時，執行 self.process_captured_image
        self.cam_win.image_captured.connect(self.process_captured_image)
        self.cam_win.exec_()  # 顯示對話框 (Modal 模式)

    def trigger_detect(self):
        if self.current_image is not None:
            self.status_text.append("偵測中...")
            # 把圖片丟給後台，介面不會卡住
            self.ai_worker.detect(self.current_image)

    def process_captured_image(self, cv_img):
        """ 接收照片 -> 顯示 -> 自動辨識 """
        print("收到照片，開始自動流程...")

        # 1. 存入暫存變數
        self.current_image = cv_img

        # 2. 顯示在主畫面上
        self.show_image(self.current_image)
        self.status_text.append("✅ 已拍攝照片")
        self.btn_detect.setEnabled(True)

        self.trigger_detect()

    def update_result(self, result_img, boxes):
        """
        這是 AI 跑完後會自動呼叫的函式
        result_img: 畫好框的圖
        boxes: 座標數據 [x1, y1, x2, y2, conf, cls]
        """
        # 顯示結果圖
        self.show_image(result_img)

        # 顯示統計數據
        count = len(boxes)
        self.status_text.append(f"✅ 偵測完成，找到 {count} 個物件")

        # === 這裡可以加入你的 Golden Sample 比對邏輯 ===
        # 因為 boxes 直接就是 list，不用再讀檔解析了
        # compare_golden_sample(boxes, self.golden_boxes)

    def show_image(self, cv_img):
        # OpenCV (BGR) -> Qt (RGB)
        rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        qt_img = QImage(rgb_img.data, w, h, ch * w, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qt_img).scaled(
            self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def closeEvent(self, event):
        self.ai_worker.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())