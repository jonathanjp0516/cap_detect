import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from ultralytics import YOLO


class YoloWorker(QThread):
    # 訊號：(畫好框的圖, 辨識數據, 裁切下來的乾淨原圖)
    # 注意：這裡的「畫好框的圖」將會是「已經裁切並畫好辨識結果的小圖」
    result_ready = pyqtSignal(np.ndarray, list, object)

    def __init__(self, detect_model_path, crop_model_path, conf_threshold=0.5):
        super().__init__()
        self.detect_model_path = detect_model_path
        self.crop_model_path = crop_model_path
        self.conf_threshold = conf_threshold

        self.image_to_process = None
        self.is_running = True

        self.detect_model = None
        self.crop_model = None

    def load_model(self):
        if self.detect_model is None or self.crop_model is None:
            print("正在載入雙模型 (裁切 & 辨識)...")
            self.crop_model = YOLO(self.crop_model_path)
            self.detect_model = YOLO(self.detect_model_path)

            # 雙模型預熱
            dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
            self.crop_model(dummy_img, verbose=False)
            self.detect_model(dummy_img, verbose=False)
            print("雙模型載入完成！")

    def run(self):
        self.load_model()
        while self.is_running:
            if self.image_to_process is not None:
                current_image = self.image_to_process.copy()

                # 設定預設回傳值（萬一第一關裁切就沒找到東西）
                annotated_frame = current_image
                boxes_data = []
                cropped_img = None

                # ==========================================
                # 步驟一：先用裁切模型找出 Socket 並切下
                # ==========================================
                results_crop = self.crop_model(current_image, conf=self.conf_threshold, verbose=False)[0]

                if len(results_crop.boxes) > 0:
                    best_box = results_crop.boxes[0]
                    x1, y1, x2, y2 = best_box.xyxy[0].cpu().numpy().astype(int)

                    # 安全邊界檢查
                    h_img, w_img, _ = current_image.shape
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w_img, x2), min(h_img, y2)

                    # 取得裁切後的圖 (未畫框的乾淨影像)
                    temp_crop = current_image[y1:y2, x1:x2]

                    if temp_crop.size > 0:
                        cropped_img = temp_crop

                        # ==========================================
                        # 步驟二：把裁切下來的小圖丟給「辨識模型」
                        # ==========================================
                        results_detect = self.detect_model(cropped_img, verbose=False)[0]

                        # 畫圖 (此時畫的是在裁切圖上的辨識結果)
                        annotated_frame = results_detect.plot()

                        # 取得辨識數據
                        boxes_data = results_detect.boxes.data.cpu().numpy().tolist()

                # ==========================================
                # 發送結果回 GUI
                # ==========================================
                self.result_ready.emit(annotated_frame, boxes_data, cropped_img)

                self.image_to_process = None  # 清空，等待下一張

            self.msleep(10)  # 休息一下避免吃滿 CPU

    def detect(self, image):
        self.image_to_process = image

    def stop(self):
        self.is_running = False