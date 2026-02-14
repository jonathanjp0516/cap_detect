import cv2
import numpy as np
import os
import glob


def crop_socket_by_contour(source_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    image_paths = glob.glob(os.path.join(source_folder, "*.jpg"))
    print(f"開始處理 {len(image_paths)} 張圖片...")

    for img_path in image_paths:
        filename = os.path.basename(img_path)
        img = cv2.imread(img_path)
        if img is None: continue

        # 1. 前處理：轉灰階 -> 高斯模糊 (去除雜訊) -> Canny 邊緣檢測
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Canny 的參數可能需要根據你的光線調整，這裡設 50, 150 是通用值
        edges = cv2.Canny(blurred, 50, 150)

        # 2. 找輪廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 依面積大小排序，從最大的開始找 (假設 Socket 是畫面中比較大的物體)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        found = False
        for cnt in contours[:5]:  # 只看最大的前 5 個輪廓
            # 計算輪廓周長
            peri = cv2.arcLength(cnt, True)

            # 多邊形擬合 (把不規則的線條簡化成幾何圖形)
            # 0.02 * peri 是精確度，越小越貼近原圖，越大越簡化
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

            # 3. 判斷條件：
            # A. 必須是 4 個角 (矩形)
            # B. 面積要夠大 (避免抓到小電容)
            area = cv2.contourArea(cnt)
            if len(approx) == 4 and area > 30000:
                # 計算外接矩形 (Bounding Rect)
                x, y, w, h = cv2.boundingRect(approx)

                # C. 檢查長寬比 (Aspect Ratio)，Socket 應該接近正方形 (0.8 ~ 1.2)
                aspect_ratio = float(w) / h
                if 0.8 <= aspect_ratio <= 1.2:
                    # 4. 找到目標！開始裁切
                    # 為了保險，我們可以把框框稍微縮小或擴大一點 (Padding)
                    pad = 20
                    x = max(0, x - pad)
                    y = max(0, y - pad)
                    w = min(img.shape[1] - x, w + pad * 2)
                    h = min(img.shape[0] - y, h + pad * 2)

                    crop_img = img[y:y + h, x:x + w]

                    save_path = os.path.join(output_folder, f"crop_{filename}")
                    cv2.imwrite(save_path, crop_img)
                    print(f"成功抓到矩形: {filename} (面積: {int(area)})")
                    found = True
                    break  # 找到最大的矩形就停

        if not found:
            print(f"找不到合適的矩形: {filename} (建議檢查 Canny 參數或光線)")


# --- 執行 ---
source_dir = "./images_raw"
output_dir = "./images_cropped"
crop_socket_by_contour(source_dir, output_dir)