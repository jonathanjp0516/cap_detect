import cv2
import sys
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from worker_threads import YoloWorker
from camera_widget import CameraWidget  # 引入我們封裝好的組件


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLOv11 Defect Detector")
        self.setGeometry(100, 100, 1200, 700)

        # --- 初始化 AI Worker ---
        self.ai_worker_obj = YoloWorker('module/runs/detect/runs/train/DSP_Cap4/weights/best.pt')
        self.ai_worker_obj.result_ready.connect(self.update_result)
        self.ai_worker_obj.start()

        self.ai_worker_crop = YoloWorker('cut/socket_cropper/run133/weights/best.pt')
        self.ai_worker_crop.result_ready.connect(self.update_result)
        self.ai_worker_crop.start()

        # 暫存變數 (給手動開啟圖片用)
        self.loaded_image = None

        # --- UI 佈局 ---
        main_widget = QWidget()
        layout = QHBoxLayout()

        # 載入獨立的相機模組 (左側)
        self.camera_widget = CameraWidget()

        # ---------------- 右側：操作按鈕 ----------------
        btn_layout = QVBoxLayout()

        self.btn_open = QPushButton("開啟圖片")
        self.btn_open.clicked.connect(self.open_image)

        self.btn_resume = QPushButton("恢復相機預覽")
        self.btn_resume.clicked.connect(self.resume_camera)
        self.btn_resume.setEnabled(False)

        self.btn_detect = QPushButton("鎖定畫面並偵測")
        self.btn_detect.setStyleSheet("font-weight: bold; background-color: #d9534f; color: white;")
        self.btn_detect.clicked.connect(self.trigger_detect)

        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)

        btn_layout.addWidget(self.btn_open)
        btn_layout.addWidget(self.btn_resume)
        btn_layout.addWidget(self.btn_detect)
        btn_layout.addWidget(self.status_text)
        btn_layout.addStretch()

        # 組合左右佈局 (比例 3:1)
        layout.addWidget(self.camera_widget, 3)
        layout.addLayout(btn_layout, 1)
        main_widget.setLayout(layout)
        self.setCentralWidget(main_widget)

    # ================= 流程控制 =================
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "選擇圖片")
        if path:
            # 暫停相機，改為顯示手動載入的圖片
            self.camera_widget.pause()
            self.btn_resume.setEnabled(True)

            self.loaded_image = cv2.imread(path)
            self.camera_widget.display_image(self.loaded_image)  # 借用相機模組的螢幕來顯示
            self.status_text.append(f"已載入圖片: {path}")

    def trigger_detect(self):
        self.status_text.append("偵測中...")
        self.btn_detect.setEnabled(False)

        # 判斷要推論的圖片來源
        if self.camera_widget.timer.isActive():
            # 情境 A: 正在預覽相機 -> 抓取當前畫面、暫停預覽、傳給 AI
            self.camera_widget.pause()
            self.btn_resume.setEnabled(True)
            img_to_detect = self.camera_widget.get_current_frame()
            self.status_text.append("已鎖定相機畫面")
        else:
            # 情境 B: 相機已暫停 (可能是看著之前的結果，或是開了圖檔)
            img_to_detect = self.loaded_image if self.loaded_image is not None else self.camera_widget.get_current_frame()

        if img_to_detect is not None:

            self.ai_worker_obj.detect(img_to_detect)
        else:
            self.status_text.append("錯誤：沒有影像可以偵測")
            self.btn_detect.setEnabled(True)

    def update_result(self, result_img, boxes):
        """ AI 跑完後自動呼叫 """
        # 直接把結果圖推給 camera_widget 顯示
        self.camera_widget.display_image(result_img)
        self.status_text.append(f"偵測完成，找到 {len(boxes)} 個物件")
        self.btn_detect.setEnabled(True)

    def resume_camera(self):
        self.camera_widget.resume()
        self.loaded_image = None  # 清除手動載入的圖片暫存
        self.btn_resume.setEnabled(False)
        self.status_text.append("🔄 已恢復相機預覽")

    # ================= 視窗關閉處理 =================
    def closeEvent(self, event):
        self.camera_widget.stop()  # 確保相機資源釋放
        self.ai_worker_obj.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())