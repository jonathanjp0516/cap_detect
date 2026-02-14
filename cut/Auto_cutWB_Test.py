import cv2
import numpy as np
import os

# ================= 參數設定區域 (可調整) =================
INPUT_FOLDER = 'images_raw'  # 原始圖片資料夾
OUTPUT_FOLDER = 'images_cropped'  # 結果存檔資料夾
DEBUG_MODE = True  #是否輸出中間過程圖片 (除錯用)

# 1. 二值化閾值 (亮度低於此值變黑，高於此值變白)
# 如果 Debug 圖的白框斷斷續續，請調低此值 (例如 150~180)
THRESHOLD_VALUE = 110
LOWER_BOUND = 90
UPPER_BOUND = 200

# 2. 形態學核心大小 (用於切斷沾黏)
# 核心越大，切斷能力越強，但越容易把框本身切壞
# 如果 Debug Morph 圖的白框不見了，請改小 (例如 (3, 3))
MORPH_KERNEL_SIZE = (1, 1)
MORPH_ITERATIONS = 2

# 3. 篩選條件
MIN_AREA = 8000  # 最小面積 (過濾雜訊)
ASPECT_RATIO_RANGE = (0.8, 1.2)  # 長寬比範圍 (過濾長條形文字)

# 4. 二次裁切比例 (只留中間多少比例的區域)
INNER_CROP_RATIO = 1.0


# =======================================================

def process_batch():
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

    valid_exts = ('.jpg', '.jpeg', '.png')
    file_list = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(valid_exts)]

    print(f"開始處理 {len(file_list)} 張圖片 (Debug模式: {DEBUG_MODE})...")

    for filename in file_list:
        print(f"\n處理中: {filename}")
        img_path = os.path.join(INPUT_FOLDER, filename)
        img = cv2.imread(img_path)
        if img is None: continue

        img_h, img_w = img.shape[:2]
        img_center_x, img_center_y = img_w // 2, img_h // 2

        # --- 步驟 1: 二值化 ---
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)
        #thresh = cv2.inRange(gray, LOWER_BOUND, UPPER_BOUND)

        if DEBUG_MODE:
            cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"debug_thresh_{filename}"), thresh)
            print(" -> 已輸出 Debug 圖: 二值化結果")

        # --- 步驟 2: 形態學開運算 (切斷沾黏) ---
        kernel = np.ones(MORPH_KERNEL_SIZE, np.uint8)
        thresh_clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=MORPH_ITERATIONS)

        if DEBUG_MODE:
            cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"debug_morph_{filename}"), thresh_clean)
            print(" -> 已輸出 Debug 圖: 形態學處理結果")

        # --- 步驟 3: 找輪廓與篩選 ---
        contours, _ = cv2.findContours(thresh_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_cnt = None
        min_dist = float('inf')

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_AREA: continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = float(w) / h

            if ASPECT_RATIO_RANGE[0] < aspect_ratio < ASPECT_RATIO_RANGE[1]:
                cnt_cx, cnt_cy = x + w // 2, y + h // 2
                dist = ((cnt_cx - img_center_x) ** 2 + (cnt_cy - img_center_y) ** 2) ** 0.5

                if dist < min_dist:
                    min_dist = dist
                    best_cnt = cnt

        # --- 步驟 4: 裁切輸出 ---
        if best_cnt is not None:
            x, y, w, h = cv2.boundingRect(best_cnt)

            # 計算內縮裁切範圍
            center_x, center_y = x + w // 2, y + h // 2
            new_w = int(w * INNER_CROP_RATIO)
            new_h = int(h * INNER_CROP_RATIO)
            new_x = max(0, center_x - new_w // 2)
            new_y = max(0, center_y - new_h // 2)

            final_crop = img[new_y: new_y + new_h, new_x: new_x + new_w]

            cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"crop_{filename}"), final_crop)
            print(f"成功裁切！")
        else:
            print(f"失敗：找不到符合條件的白框。請檢查 Debug 圖片。")


if __name__ == "__main__":
    process_batch()