import cv2
import sys
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from worker_threads import YoloWorker
from camera_widget import CameraWidget  # 引入我們封裝好的組件
from worker_threads import SingleCutWorker


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLOv11 Defect Detector")
        self.setGeometry(100, 100, 1200, 700)

        self.modules_loaded_count = 0;

        # --- 初始化 AI Worker ---
        # 1. 瑕疵辨識 Worker (第二階段)
        self.ai_worker_obj = YoloWorker('module/runs/detect/runs/train/DSP_Cap4/weights/best.pt')
        self.ai_worker_obj.result_ready.connect(self.update_result)
        self.ai_worker_obj.module_ready.connect(self.on_module_ready)
        self.ai_worker_obj.start()

        # 2. 裁切 Worker (第一階段)
        self.ai_worker_crop = SingleCutWorker('cut/socket_cropper/run133/weights/best.pt')
        # 修改這裡：將裁切成功的訊號接到專屬的處理函式
        self.ai_worker_crop.crop_ready.connect(self.handle_crop_result)
        # 接收裁切失敗的訊號，避免流程卡死
        self.ai_worker_crop.error_occurred.connect(self.handle_crop_error)
        self.ai_worker_crop.module_ready.connect(self.on_module_ready)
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
    def on_module_ready(self):
        self.modules_loaded_count += 1
        if self.modules_loaded_count == 2:
            print("preload complete")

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
        self.status_text.append("📸 擷取畫面中...")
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
            # 修改這裡：第一步先將圖片送給裁切 Worker
            self.status_text.append("✂️ 步驟一：正在尋找並裁切目標區塊...")
            self.ai_worker_crop.process_image(img_to_detect)
        else:
            self.status_text.append("❌ 錯誤：沒有影像可以偵測")
            self.btn_detect.setEnabled(True)

    def handle_crop_result(self, cropped_img):
        """ 第一階段完成：成功裁切後自動呼叫此函式 """
        self.status_text.append("✅ 裁切完成！\n🔍 步驟二：正在進行瑕疵辨識...")

        # 可選：如果你希望在畫面上先看到被裁切出來的圖，可以取消下面這行的註解
        # self.camera_widget.display_image(cropped_img)

        # 第二步：將裁切好的圖片直接送進瑕疵辨識 Worker
        self.ai_worker_obj.detect(cropped_img)

    def handle_crop_error(self, error_msg):
        """ 第一階段失敗：若找不到 Socket 或裁切出錯時呼叫 """
        self.status_text.append(f"⚠️ {error_msg}")
        self.btn_detect.setEnabled(True)  # 恢復按鈕，讓使用者可以重試

    def update_result(self, result_img, boxes):
        """ 第二階段完成：AI 跑完瑕疵辨識後自動呼叫 """
        # 直接把結果圖推給 camera_widget 顯示
        self.camera_widget.display_image(result_img)
        self.status_text.append(f"✅ 辨識完成！找到 {len(boxes)} 個物件")
        self.btn_detect.setEnabled(True)

    def resume_camera(self):
        self.camera_widget.resume()
        self.loaded_image = None  # 清除手動載入的圖片暫存
        self.btn_resume.setEnabled(False)
        self.status_text.append("🔄 已恢復相機預覽")

    # ================= 視窗關閉處理 =================
    def closeEvent(self, event):
        self.camera_widget.stop()  # 確保相機資源釋放
        self.ai_worker_crop.stop()  # 確保裁切執行緒關閉
        self.ai_worker_obj.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())