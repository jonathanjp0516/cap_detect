# ai_engine.py
from ultralytics import YOLO
import torch
import numpy as np


class ModelHandler:
    def __init__(self, model_path='yolo11n.pt'):
        # 1. 預載入模型
        print(f"Loading YOLOv11 model: {model_path}...")
        self.model = YOLO(model_path)

        # 2. 預熱 (Warmup)
        # 隨便丟一張黑畫面進去跑一次，讓 GPU 醒來
        self.model(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)
        print("Model Loaded. Warming up...")

    def predict(self, image_source):
        """
        輸入: 圖片路徑 str 或 cv2 image (numpy array)
        輸出: 符合舊程式 match_with_iou 格式的列表
             [ [x1, y1, x2, y2, conf, cls], ... ]
        """
        # YOLOv11 推論
        results = self.model(image_source, verbose=False)[0]

        # 轉換格式以適配你的舊邏輯
        # result.boxes.data 包含了 [x1, y1, x2, y2, conf, cls]
        detections = results.boxes.data.cpu().numpy().tolist()

        return detections, results.plot()  # 回傳數據列表 和 畫好框的圖(備用)