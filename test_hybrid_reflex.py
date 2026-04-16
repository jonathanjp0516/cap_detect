import cv2
import time
import psutil
import os
import numpy as np
from ultralytics import YOLO


class DualModelValidator:
    def __init__(self, crop_model_path, detect_model_path, conf_threshold=0.5):
        self.conf_threshold = conf_threshold

        print("開始載入模型...")
        # 載入 第一階段：裁切模型
        self.crop_model = YOLO(crop_model_path)
        # 載入 第二階段：瑕疵偵測模型
        self.detect_model = YOLO(detect_model_path)

        # 預熱模型 (Warm-up)，避免第一次推論時間失準
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        self.crop_model(dummy_img, verbose=False)
        self.detect_model(dummy_img, verbose=False)
        print("模型載入與預熱完成！\n")

    def run_validation(self, image_path, output_path="output_result.jpg"):
        # 1. 初始化資源監控
        process = psutil.Process(os.getpid())
        cpu_start = process.cpu_percent(interval=None)
        mem_start = process.memory_info().rss / (1024 * 1024)  # 轉為 MB

        # 讀取影像
        img = cv2.imread(image_path)
        if img is None:
            print(f"錯誤：無法讀取影像 {image_path}")
            return

        original_img = img.copy()
        h_img, w_img = img.shape[:2]

        results_data = []

        # --- 效能計時開始 ---
        start_total_time = time.time()

        # ==========================================
        # 階段一：尋找並裁切目標區塊 (Socket)
        # ==========================================
        start_crop_time = time.time()
        crop_results = self.crop_model(img, conf=self.conf_threshold, verbose=False)
        crop_time = time.time() - start_crop_time

        if len(crop_results[0].boxes) == 0:
            print("階段一失敗：未偵測到裁切目標物")
            return

        # 抓取信心度最高的第一個框作為 ROI
        best_box = crop_results[0].boxes[0]
        x1, y1, x2, y2 = best_box.xyxy[0].cpu().numpy().astype(int)

        # 安全邊界檢查
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)

        # 進行裁切
        crop_img = img[y1:y2, x1:x2]
        if crop_img.size == 0:
            print("階段一失敗：裁切區域無效")
            return

        # ==========================================
        # 階段二：針對裁切區域進行瑕疵辨識
        # ==========================================
        start_detect_time = time.time()
        detect_results = self.detect_model(crop_img, verbose=False)[0]
        detect_time = time.time() - start_detect_time

        # 取得數據 [x1, y1, x2, y2, conf, cls]
        boxes_data = detect_results.boxes.data.cpu().numpy().tolist()

        # ==========================================
        # 視覺化與座標轉換 (繪製回原圖)
        # ==========================================
        # 畫出 ROI 裁切框 (藍色)
        cv2.rectangle(original_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(original_img, "ROI", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        # 將瑕疵座標加上 ROI 的偏移量 (x1, y1)，並畫在原圖上
        for box in boxes_data:
            bx1, by1, bx2, by2, conf, cls_id = box

            # 座標映射回原圖
            abs_x1, abs_y1 = int(bx1) + x1, int(by1) + y1
            abs_x2, abs_y2 = int(bx2) + x1, int(by2) + y1

            # 畫出瑕疵框 (紅色)
            cv2.rectangle(original_img, (abs_x1, abs_y1), (abs_x2, abs_y2), (0, 0, 255), 2)
            label = f"Class {int(cls_id)} {conf:.2f}"
            cv2.putText(original_img, label, (abs_x1, abs_y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            results_data.append({
                "class_id": int(cls_id),
                "confidence": round(conf, 3),
                "bbox_original": [abs_x1, abs_y1, abs_x2, abs_y2]
            })

        # --- 效能計時結束 ---
        total_time = time.time() - start_total_time

        # 結算資源佔用
        cpu_end = process.cpu_percent(interval=None)
        mem_end = process.memory_info().rss / (1024 * 1024)

        # 儲存結果圖
        cv2.imwrite(output_path, original_img)

        # ==========================================
        # 輸出報告
        # ==========================================
        print(f"\n{'=' * 40}")
        print("推論指標與資源佔用")
        print(f"{'=' * 40}")
        print(f"總推論時間:     {total_time * 1000:.2f} ms")
        print(f"FPS:            {1.0 / total_time:.2f}")
        print(f"  ├ 模型一(裁切): {crop_time * 1000:.2f} ms")
        print(f"  └ 模型二(瑕疵): {detect_time * 1000:.2f} ms")
        print(f"CPU 使用率變化: +{abs(cpu_end - cpu_start):.2f} %")
        print(f"當前記憶體佔用: {mem_end:.2f} MB")

        print(f"\n{'=' * 40}")
        print("辨識結果")
        print(f"{'=' * 40}")
        print(f"ROI 裁切座標: [{x1}, {y1}, {x2}, {y2}]")
        if not results_data:
            print("完美！在 ROI 內未發現任何瑕疵。")
        else:
            print(f"發現 {len(results_data)} 個目標:")
            for idx, item in enumerate(results_data):
                print(
                    f"  [{idx + 1}] 類別: {item['class_id']}, 信心度: {item['confidence']:.3f}, 座標: {item['bbox_original']}")

        print(f"\n📸 視覺化結果已儲存至: {os.path.abspath(output_path)}")


if __name__ == "__main__":
    # --- 請在此修改你的路徑 ---
    CROP_MODEL_PATH = 'module/cap_crop_mod.pt'
    DETECT_MODEL_PATH = 'module/cap_detect_mod.pt'
    TEST_IMAGE_PATH = 'cut/images_raw/WIN_20260202_19_03_32_Pro.jpg'  # 請準備一張測試圖
    OUTPUT_IMAGE_PATH = 'result_annotated.jpg'

    # 若找不到測試圖，先建立一張全黑的圖來確保程式能跑
    if not os.path.exists(TEST_IMAGE_PATH):
        print(f"找不到 {TEST_IMAGE_PATH}，自動產生一張純黑測試圖...")
        cv2.imwrite(TEST_IMAGE_PATH, np.zeros((640, 640, 3), dtype=np.uint8))

    # 執行驗證
    validator = DualModelValidator(
        crop_model_path=CROP_MODEL_PATH,
        detect_model_path=DETECT_MODEL_PATH
    )
    validator.run_validation(TEST_IMAGE_PATH, OUTPUT_IMAGE_PATH)