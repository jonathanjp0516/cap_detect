import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from ultralytics import YOLO


# 這是你的新引擎，專門在背景跑，不會卡住介面
class YoloWorker(QThread):
    # 定義訊號：偵測做完後，會發送 (結果圖, 偵測數據) 給 GUI
    result_ready = pyqtSignal(np.ndarray, list)

    def __init__(self, model_path='yolo11n.pt'):
        super().__init__()
        self.model_path = model_path
        self.image_to_process = None
        self.is_running = True
        self.model = None

    def load_model(self):
        if self.model is None:
            print("正在載入模型...")
            self.model = YOLO(self.model_path)
            # 預熱
            self.model(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)
            print("模型載入完成")

    def run(self):
        self.load_model()  # 第一次執行時載入
        while self.is_running:
            if self.image_to_process is not None:
                # === 這裡就是原本 detect.py 做的事 ===
                # 1. 推論
                results = self.model(self.image_to_process, verbose=False)[0]

                # 2. 畫圖 (YOLOv11 內建畫圖，超穩，不會亂跳)
                annotated_frame = results.plot()

                # 3. 取得數據 (給 Golden Sample 比對用)
                # 格式: [x1, y1, x2, y2, conf, cls]
                boxes_data = results.boxes.data.cpu().numpy().tolist()

                # 4. 發送結果回 GUI
                self.result_ready.emit(annotated_frame, boxes_data)

                self.image_to_process = None  # 清空，等待下一張

            self.msleep(10)  # 休息一下避免吃滿 CPU

    def detect(self, image):
        self.image_to_process = image

    def stop(self):
        self.is_running = False