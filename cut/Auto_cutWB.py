import cv2
import os
import numpy as np

# ================= 設定區域 =================
INPUT_FOLDER = 'images_raw'  # 這裡放你的原始圖片資料夾名稱
OUTPUT_FOLDER = 'images_cropped'  # 這裡放裁切後要存檔的資料夾名稱
THRESHOLD_VALUE = 200  # 白框判斷閾值 (原設定 200)
MIN_AREA = 1000  # 最小面積過濾，太小的雜訊不處理


# ===========================================

def process_batch():
    # 1. 檢查並建立輸出資料夾
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
        print(f"已建立輸出資料夾: {OUTPUT_FOLDER}")

    # 2. 取得資料夾內所有圖片檔案
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')
    file_list = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(valid_extensions)]

    if not file_list:
        print(f"在 '{INPUT_FOLDER}' 裡面找不到圖片，請確認路徑是否正確。")
        return

    print(f"🚀 開始處理 {len(file_list)} 張圖片...\n")

    success_count = 0
    fail_count = 0

    for filename in file_list:
        img_path = os.path.join(INPUT_FOLDER, filename)

        # 讀取圖片
        img = cv2.imread(img_path)
        if img is None:
            print(f"無法讀取: {filename}")
            fail_count += 1
            continue

        # --- 原始邏輯開始 ---

        # 轉灰階
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 二值化 (找白框)
        _, thresh = cv2.threshold(gray, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)

        # 尋找輪廓
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            print(f"失敗 (無輪廓): {filename}")
            fail_count += 1
            continue

        # 篩選最大輪廓
        target_contour = max(contours, key=cv2.contourArea)

        # 面積過濾
        if cv2.contourArea(target_contour) < MIN_AREA:
            print(f"失敗 (目標太小): {filename}")
            fail_count += 1
            continue

        # 取得外接矩形並裁切
        x, y, w, h = cv2.boundingRect(target_contour)
        crop_img = img[y:y + h, x:x + w]

        # --- 原始邏輯結束 ---

        # 存檔 (檔名加上 crop_ 前綴)
        save_name = f"crop_{filename}"
        save_path = os.path.join(OUTPUT_FOLDER, save_name)
        cv2.imwrite(save_path, crop_img)

        print(f"成功: {filename} -> 儲存至 {save_name}")
        success_count += 1

    # 總結報告
    print(f"\n處理完成！")
    print(f"總計: {len(file_list)} 張")
    print(f"成功: {success_count} 張")
    print(f"失敗: {fail_count} 張")


# 執行主程式
if __name__ == "__main__":
    # 請確保你的 py 檔旁邊有 'raw_images' 這個資料夾，或是修改上面的 INPUT_FOLDER 路徑
    if not os.path.exists(INPUT_FOLDER):
        os.makedirs(INPUT_FOLDER)
        print(f"找不到輸入資料夾，已幫您建立 '{INPUT_FOLDER}'，請把照片放進去後再執行一次。")
    else:
        process_batch()