import cv2
import sys

from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from worker_threads import YoloWorker
from camera_widget import CameraWidget  # 引入我們封裝好的組件
from worker_threads import SingleCutWorker
from belt_thread import Belt_Serial


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLOv11 Defect Detector")
        self.setGeometry(100, 100, 1200, 700)

        self.modules_loaded_count = 0
        # --- Golden Sample 變數 ---
        self.golden_boxes = []  # 用來儲存標準樣本的特徵資料
        self.tolerance = 0.3  # 容許像素誤差
        self.recon_state = False

        # --- 初始化 AI Worker ---
        # 1. 瑕疵辨識 Worker (第二階段)
        self.ai_worker_obj = YoloWorker('module/cap_detect_mod.pt')
        self.ai_worker_obj.result_ready.connect(self.update_result)
        self.ai_worker_obj.module_ready.connect(self.on_module_ready)
        self.ai_worker_obj.start()

        # 2. 裁切 Worker (第一階段)
        self.ai_worker_crop = SingleCutWorker('module/cap_crop_mod.pt')
        # 修改這裡：將裁切成功的訊號接到專屬的處理函式
        self.ai_worker_crop.crop_ready.connect(self.handle_crop_result)
        # 接收裁切失敗的訊號，避免流程卡死
        self.ai_worker_crop.error_occurred.connect(self.handle_crop_error)
        self.ai_worker_crop.module_ready.connect(self.on_module_ready)
        self.ai_worker_crop.start()

        belt_com_port = 'COM6'
        belt_baudrate = 9600
        self.belt_serial = Belt_Serial(belt_com_port,belt_baudrate)
        self.belt_serial.status_signal.connect(self.update_status)
        self.belt_serial.data_received_signal.connect(self.handle_arduino_event)
        self.belt_serial.start()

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

        self.btn_start_auto = QPushButton("AUTO")
        self.btn_start_auto.clicked.connect(self.start_auto)

        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)

        self.status_label = QLabel("尚未檢測")
        self.status_label.setStyleSheet("color: black; font-weight: bold;")
        status_label_font = QFont()
        status_label_font.setPointSize(60)  # 設定字體大小為 60pt
        self.status_label.setFont(status_label_font)

        btn_layout.addWidget(self.chk_golden)
        btn_layout.addWidget(self.btn_open)
        btn_layout.addWidget(self.btn_resume)
        btn_layout.addWidget(self.btn_set_golden)
        btn_layout.addWidget(self.btn_detect)
        btn_layout.addWidget(self.btn_start_auto)
        btn_layout.addWidget(self.status_text)
        btn_layout.addWidget(self.status_label)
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

    def start_auto(self):
        self.resume_camera()
        self.belt_on()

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

    def update_result(self, result_img,clean_img, boxes):
        self.btn_detect.setEnabled(True)

        display_img = result_img

        # 開放設定 Golden Sample 的按鈕 (因為我們現在有最新的一組 boxes 了)
        self.btn_set_golden.setEnabled(True)
        self.latest_boxes = boxes  # 暫存起來，給 btn_set_golden 用

        # 如果已經有設定過 Golden Sample，就自動進行比對
        if self.chk_golden.isChecked() and len(self.golden_boxes) > 0:
            display_img,match_result_text = self.compare_and_draw(clean_img, boxes)
            self.status_text.append(match_result_text)
        else:
            self.status_text.append(
                f"辨識完成！找到 {len(boxes)} 個物件。\n(提示：尚未設定 Golden Sample，目前僅顯示偵測結果)")
        self.camera_widget.display_image(display_img)

    def resume_camera(self):
        self.camera_widget.resume()
        self.loaded_image = None  # 清除手動載入的圖片暫存
        self.btn_resume.setEnabled(False)
        self.status_text.append("已恢復相機預覽")

    def set_golden_sample(self):
        self.golden_boxes = self.latest_boxes
        self.status_text.append(f"\n已成功設定 Golden Sample！(共記錄 {len(self.golden_boxes)} 個標準特徵)\n接下來的偵測都會以此為基準進行比對。")
        self.chk_golden.setEnabled(True)

    def calculate_overlap_metrics(self, boxA, boxB):
        """計算 Bounding Box 的 IoU 與 IoMin"""
        ix1 = max(boxA[0], boxB[0])
        iy1 = max(boxA[1], boxB[1])
        ix2 = min(boxA[2], boxB[2])
        iy2 = min(boxA[3], boxB[3])

        # 計算交集面積
        inter_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)

        boxA_area = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxB_area = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        union_area = boxA_area + boxB_area - inter_area
        min_area = min(boxA_area, boxB_area)

        # 標準 IoU
        iou = inter_area / float(union_area) if union_area > 0 else 0.0

        # IoMin: 交集佔「兩個框中較小者」的比例 (解決遮擋面積縮小的問題)
        iomin = inter_area / float(min_area) if min_area > 0 else 0.0

        return iou, iomin

    def compare_and_draw(self, clean_img, detected_boxes):
        if not self.golden_boxes:
            return clean_img, ""

        # 複製一張乾淨的圖來作畫
        draw_img = clean_img.copy()

        # 1. 建立 detected_items 列表 (移除原本的 cx, cy，現在只看 box)
        detected_items = []
        for box in detected_boxes:
            x1, y1, x2, y2, conf, cls = box
            detected_items.append({
                "box": (int(x1), int(y1), int(x2), int(y2)),
                "class_id": int(cls),
                "matched": False
            })

        # 建立 golden_items 列表
        golden_items = []
        for box in self.golden_boxes:
            gx1, gy1, gx2, gy2, g_conf, g_cls = box
            golden_items.append({
                "box": (int(gx1), int(gy1), int(gx2), int(gy2)),
                "class_id": int(g_cls),
                "matched": False
            })

        missing_count = 0
        extra_count = 0

        # 2. 雙向配對邏輯：使用 IoU 尋找最佳配對
        for g_item in golden_items:
            best_score = 0.0
            best_det_idx = -1

            for i, det in enumerate(detected_items):
                if not det["matched"] and det["class_id"] == g_item["class_id"]:
                    # 改用新的計算函數
                    iou, iomin = self.calculate_overlap_metrics(g_item["box"], det["box"])

                    # 綜合判定分數：如果 IoU 夠高，或者雖然被遮擋但 IoMin 很高，都算是好的匹配
                    # 你可以依據需求調整權重，這裡取兩者的最大值作為匹配分數
                    match_score = max(iou, iomin)

                    if match_score > best_score:
                        best_score = match_score
                        best_det_idx = i

            # 這裡的 tolerance 可以保持 0.5，但因為加入了 iomin，遮擋的框也能輕鬆過關
            if best_score >= self.tolerance:
                detected_items[best_det_idx]["matched"] = True
                g_item["matched"] = True
            else:
                missing_count += 1
                gx1, gy1, gx2, gy2 = g_item["box"]
                cv2.rectangle(draw_img, (gx1, gy1), (gx2, gy2), (0, 0, 255), 2)
                cv2.putText(draw_img, "Missing", (gx1, gy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 1)

            # 3. 檢查是否有「多出來的」零件
        #for det in detected_items:
        #    if not det["matched"]:
        #        extra_count += 1
        #        dx1, dy1, dx2, dy2 = det["box"]
        #        # 這裡建議把 Extra 換個顏色 (例如橘色或紫色)，才不會跟 Missing 搞混
        #        cv2.rectangle(draw_img, (dx1, dy1), (dx2, dy2), (0, 165, 255), 2)
        #        cv2.putText(draw_img, "Extra", (dx1, dy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 1)

        # 4. 產出最終判定報告
        result_msg = "-" * 30 + "\n"
        if missing_count == 0 and extra_count == 0:
            result_msg += "判定結果：PASS 完全吻合標準樣本！"
            status_text = "✅ PASS"
            status_color = "color: green; font-weight: bold;"
            self.recon_state = True
            self.resume_camera()
            self.belt_on()
        else:
            result_msg += f"判定結果：FAIL\n   • 缺件數量: {missing_count}\n   • 多件/錯位/異常: {extra_count}"
            status_text = "❌ NG"
            status_color = "color: red; font-weight: bold;"

        result_msg += "\n" + "-" * 30
        self.status_label.setText(status_text)
        self.status_label.setStyleSheet(status_color)

        return draw_img, result_msg

    def belt_on(self):
        # 呼叫執行緒的方法，把 '1' 丟進佇列
        self.belt_serial.send_command('1')

    def belt_off(self):
        # 呼叫執行緒的方法，把 '0' 丟進佇列
        self.belt_serial.send_command('0')

    def update_status(self, msg):
        """接收背景訊號並更新畫面"""
        print(f"狀態: {msg}")

    def handle_arduino_event(self, data):
        """處理 Arduino 主動送來的狀態改變"""
        # 這裡可以根據收到的內容做不同的判斷
        if "STOP" in data:
            if data == "STOP":
                self.trigger_detect()

    # ================= 視窗關閉處理 =================
    def closeEvent(self, event):
        self.camera_widget.stop()  # 確保相機資源釋放
        self.ai_worker_crop.stop()  # 確保裁切執行緒關閉
        self.ai_worker_obj.stop()
        self.belt_serial.stop()
        self.belt_serial.wait()
        event.accept()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())