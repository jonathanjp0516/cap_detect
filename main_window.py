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

        self.modules_loaded_count = 0
        # --- Golden Sample 變數 ---
        self.golden_boxes = []  # 用來儲存標準樣本的特徵資料
        self.tolerance = 30  # 容許像素誤差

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

        self.chk_golden = QCheckBox("use golden sample")
        self.chk_golden.setEnabled(False)

        self.btn_open = QPushButton("開啟圖片")
        self.btn_open.clicked.connect(self.open_image)

        self.btn_set_golden = QPushButton("Set Golden Sample")
        self.btn_set_golden.setStyleSheet("background-color: #f0ad4e; color: white;")
        self.btn_set_golden.setEnabled(False)  # 剛開始先鎖定，有辨識結果才能按
        self.btn_set_golden.clicked.connect(self.set_golden_sample)

        self.btn_resume = QPushButton("恢復相機預覽")
        self.btn_resume.clicked.connect(self.resume_camera)
        self.btn_resume.setEnabled(False)

        self.btn_detect = QPushButton("鎖定畫面並偵測")
        self.btn_detect.setStyleSheet("font-weight: bold; background-color: #d9534f; color: white;")
        self.btn_detect.clicked.connect(self.trigger_detect)

        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)

        btn_layout.addWidget(self.chk_golden)
        btn_layout.addWidget(self.btn_open)
        btn_layout.addWidget(self.btn_resume)
        btn_layout.addWidget(self.btn_set_golden)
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
        self.status_text.append("擷取畫面中...")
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
            self.status_text.append("步驟一：正在尋找並裁切目標區塊...")
            self.ai_worker_crop.process_image(img_to_detect)
        else:
            self.status_text.append("錯誤：沒有影像可以偵測")
            self.btn_detect.setEnabled(True)

    def handle_crop_result(self, cropped_img):
        self.status_text.append(" 裁切完成！\n正在進行瑕疵辨識...")

        # 可選：如果你希望在畫面上先看到被裁切出來的圖，可以取消下面這行的註解
        # self.camera_widget.display_image(cropped_img)

        # 第二步：將裁切好的圖片直接送進瑕疵辨識 Worker
        self.ai_worker_obj.detect(cropped_img)

    def handle_crop_error(self, error_msg):
        self.status_text.append(f"{error_msg}")
        self.btn_detect.setEnabled(True)  # 恢復按鈕，讓使用者可以重試

    def update_result(self, result_img, boxes):
        self.camera_widget.display_image(result_img)
        self.btn_detect.setEnabled(True)

        # 開放設定 Golden Sample 的按鈕 (因為我們現在有最新的一組 boxes 了)
        self.btn_set_golden.setEnabled(True)
        self.latest_boxes = boxes  # 暫存起來，給 btn_set_golden 用

        # 如果已經有設定過 Golden Sample，就自動進行比對
        if self.chk_golden.isChecked() and len(self.golden_boxes) > 0:
            match_result_text = self.compare_with_golden(boxes)
            self.status_text.append(match_result_text)
        else:
            self.status_text.append(
                f"辨識完成！找到 {len(boxes)} 個物件。\n(提示：尚未設定 Golden Sample，目前僅顯示偵測結果)")

    def resume_camera(self):
        self.camera_widget.resume()
        self.loaded_image = None  # 清除手動載入的圖片暫存
        self.btn_resume.setEnabled(False)
        self.status_text.append("已恢復相機預覽")

    def set_golden_sample(self):
        self.golden_boxes = self.latest_boxes
        self.status_text.append(f"\n已成功設定 Golden Sample！(共記錄 {len(self.golden_boxes)} 個標準特徵)\n接下來的偵測都會以此為基準進行比對。")
        self.chk_golden.setEnabled(True)

    def compare_with_golden(self, detected_boxes):
        if not self.golden_boxes:
            return ""

        # 1. 將當前偵測結果轉換為中心點格式
        detected_items = []
        for box in detected_boxes:
            x1, y1, x2, y2, conf, cls = box
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            detected_items.append({"class_id": int(cls), "cx": cx, "cy": cy, "matched": False})

        missing_count = 0

        # 2. 比對邏輯：逐一檢查 Golden Sample 中的每一個零件，是否在容許誤差內有被偵測到
        for gold_box in self.golden_boxes:
            gx1, gy1, gx2, gy2, g_conf, g_cls = gold_box
            gcx, gcy = (gx1 + gx2) / 2, (gy1 + gy2) / 2

            found_match = False
            for det in detected_items:
                # 如果類別相同，且還沒被配對過
                if not det["matched"] and det["class_id"] == int(g_cls):
                    # 計算歐幾里得距離 (直線距離)
                    dist = ((gcx - det["cx"]) ** 2 + (gcy - det["cy"]) ** 2) ** 0.5
                    if dist <= self.tolerance:
                        det["matched"] = True  # 標記為已配對
                        found_match = True
                        break

            # 如果在畫面上找不到對應位置的零件，就是缺件
            if not found_match:
                missing_count += 1

        # 3. 檢查是否有「多出來的」零件 (偵測到，但不在 Golden Sample 的預期清單內)
        extra_count = sum(1 for det in detected_items if not det["matched"])

        # 4. 產出最終判定報告
        result_msg = "-" * 30 + "\n"
        if missing_count == 0 and extra_count == 0:
            # 確保使用醒目的顏色標示通過
            result_msg += "判定結果：PASS完全吻合標準樣本！"
        else:
            result_msg += f"判定結果：FAIL\n   • 缺件數量: {missing_count}\n   • 多件/錯位/異常: {extra_count}"
        result_msg += "\n" + "-" * 30

        return result_msg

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