import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *


# 這是你的新引擎，專門在背景跑，不會卡住介面
class YoloWorker(QThread):
    # 定義訊號：偵測做完後，會發送 (結果圖, 偵測數據) 給 GUI
    result_ready = pyqtSignal(np.ndarray,np.ndarray, list)
    module_ready = pyqtSignal()

    def __init__(self, model_path):
        super().__init__()
        self.model_path = model_path
        self.image_to_process = None
        self.is_running = True
        self.model = None

    def load_model(self):
        if self.model is None:
            from ultralytics import YOLO
            print("loading cap_detect model...\n")
            self.model = YOLO(self.model_path)
            # 預熱
            self.model(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)
            self.module_ready.emit()
            print("success\n")

    def run(self):
        self.load_model()  # 第一次執行時載入
        while self.is_running:
            if self.image_to_process is not None:
                # === 這裡就是原本 detect.py 做的事 ===
                # 1. 推論
                clean_frame = self.image_to_process.copy()

                results = self.model(self.image_to_process, verbose=False)[0]

                # 2. 畫圖 (YOLOv11 內建畫圖，超穩，不會亂跳)
                annotated_frame = results.plot(labels=False)

                # 3. 取得數據 (給 Golden Sample 比對用)
                # 格式: [x1, y1, x2, y2, conf, cls]
                boxes_data = results.boxes.data.cpu().numpy().tolist()

                # 4. 發送結果回 GUI
                self.result_ready.emit(annotated_frame, clean_frame, boxes_data)

                self.image_to_process = None  # 清空，等待下一張

            self.msleep(10)  # 休息一下避免吃滿 CPU

    def detect(self, image):
        self.image_to_process = image

    def stop(self):
        self.is_running = False


class SingleCutWorker(QThread):
    # 定義訊號：
    # 成功裁切後，發送裁切出來的圖片 (numpy array) 給下一個步驟
    crop_ready = pyqtSignal(np.ndarray)
    # 若發生錯誤 (例如沒偵測到東西)，發送錯誤訊息
    error_occurred = pyqtSignal(str)

    module_ready = pyqtSignal()

    def __init__(self, model_path, conf_threshold=0.5):
        super().__init__()
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.image_to_process = None
        self.is_running = True
        self.model = None

    def load_model(self):
        if self.model is None:
            from ultralytics import YOLO
            print(f"loading socket_crop model...\n")
            self.model = YOLO(self.model_path)
            # 預熱模型 (暖機)
            self.model(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)
            self.module_ready.emit()
            print("success\n")

    def run(self):
        self.load_model()

        while self.is_running:
            if self.image_to_process is not None:
                # 取出圖片並清空緩衝，準備迎接下一張
                original_img = self.image_to_process
                self.image_to_process = None

                h_img, w_img, _ = original_img.shape

                # 1. 進行推論
                results = self.model(original_img, conf=self.conf_threshold, verbose=False)

                # 2. 檢查是否有偵測到目標
                if len(results[0].boxes) > 0:
                    # 抓取信心度最高的第一個框
                    best_box = results[0].boxes[0]
                    x1, y1, x2, y2 = best_box.xyxy[0].cpu().numpy().astype(int)

                    # --- 安全邊界檢查 ---
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(w_img, x2)
                    y2 = min(h_img, y2)

                    # 3. 進行裁切 (直接切下陣列，不存檔)
                    crop_img = original_img[y1:y2, x1:x2]

                    if crop_img.size > 0:
                        # 成功！將裁切後的圖片陣列直接發送出去
                        self.crop_ready.emit(crop_img)
                    else:
                        self.error_occurred.emit("裁切失敗：裁切區域無效")
                else:
                    self.error_occurred.emit("未偵測到目標物 (Socket)")

            # 稍微休息，避免吃滿 CPU
            self.msleep(10)

    def process_image(self, image):
        """讓外部呼叫，把要裁切的圖片塞進來"""
        self.image_to_process = image

    def stop(self):
        self.is_running = False