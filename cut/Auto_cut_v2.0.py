import cv2
import numpy as np
import os
import glob

# ================= 配置區域 (請依照實際情況修改) =================

# 1. 資料夾設定
INPUT_FOLDER = 'images_raw'  # 原始圖片資料夾名稱
OUTPUT_FOLDER = 'images_cropped'  # 輸出圖片資料夾名稱
EXTENSIONS = ['*.jpg', '*.jpeg', '*.png', '*.bmp']  # 支援的副檔名

# 2. 真實世界尺寸設定 (解決梯形畸變與比例問題)
# 請拿游標卡尺量一下四個散熱孔圍起來的 "真實" 長寬 (單位: mm)
REAL_WIDTH_MM = 60.0  # 範例：Intel LGA1700 孔距約 78mm
REAL_HEIGHT_MM = 60.0  # 如果是長方形插槽，這裡數值會不同
PIXELS_PER_MM = 10  # 解析度設定：每 1mm 代表多少像素 (設 10 代表輸出約 780x780)

# 3. 霍夫圓偵測參數 (依照上一輪測試結果微調)
HOUGH_PARAMS = {
    'dp': 1.2,
    'minDist': 300,  # 圓心最小距離
    'param1': 50,
    'param2': 40,  # 敏感度 (越低越敏感)
    'minRadius': 45,  # 最小半徑 (像素)
    'maxRadius': 60  # 最大半徑 (像素)
}

# 4. 二次裁切設定 (是否只留中間電容區)
CROP_CENTER = False  # 設為 True 會把周圍針腳切掉，只留中間
CENTER_CROP_RATIO = 1.0  # 留下的比例 (0.6 代表只留中間 60% 的區域)


# =============================================================

def order_points(pts):
    """ 對四個點進行排序：左上 -> 右上 -> 右下 -> 左下 """
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def process_batch():
    # 建立輸出資料夾
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
        print(f"已建立輸出資料夾: {OUTPUT_FOLDER}")

    # 搜尋所有圖片
    image_files = []
    for ext in EXTENSIONS:
        image_files.extend(glob.glob(os.path.join(INPUT_FOLDER, ext)))

    if not image_files:
        print(f"在 '{INPUT_FOLDER}' 找不到任何圖片！")
        return

    print(f"開始處理 {len(image_files)} 張圖片...\n")

    success_count = 0
    fail_count = 0

    for file_path in image_files:
        filename = os.path.basename(file_path)
        img = cv2.imread(file_path)

        if img is None:
            print(f"無法讀取: {filename}")
            continue

        # --- 影像處理 ---
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)

        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=HOUGH_PARAMS['dp'],
            minDist=HOUGH_PARAMS['minDist'],
            param1=HOUGH_PARAMS['param1'],
            param2=HOUGH_PARAMS['param2'],
            minRadius=HOUGH_PARAMS['minRadius'],
            maxRadius=HOUGH_PARAMS['maxRadius']
        )

        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            # 取最大的四個圓
            circles = sorted(circles, key=lambda x: x[2], reverse=True)[:4]

            if len(circles) == 4:
                # 取得四個點並排序
                pts = np.array([[x, y] for (x, y, r) in circles], dtype="float32")

                rect = order_points(pts)

                # 計算目標圖片尺寸 (根據真實物理比例)
                target_w = int(REAL_WIDTH_MM * PIXELS_PER_MM)
                target_h = int(REAL_HEIGHT_MM * PIXELS_PER_MM)

                dst_pts = np.array([
                    [0, 0],
                    [target_w - 1, 0],
                    [target_w - 1, target_h - 1],
                    [0, target_h - 1]], dtype="float32")

                # 透視變換
                M = cv2.getPerspectiveTransform(rect, dst_pts)
                warped = cv2.warpPerspective(img, M, (target_w, target_h))

                # --- 二次裁切 (只留中間電容) ---
                if CROP_CENTER:
                    h, w = warped.shape[:2]
                    cy, cx = h // 2, w // 2
                    crop_h, crop_w = int(h * CENTER_CROP_RATIO), int(w * CENTER_CROP_RATIO)

                    y1 = cy - crop_h // 2
                    y2 = cy + crop_h // 2
                    x1 = cx - crop_w // 2
                    x2 = cx + crop_w // 2

                    final_img = warped[y1:y2, x1:x2]
                else:
                    final_img = warped

                # 存檔
                save_path = os.path.join(OUTPUT_FOLDER, f"crop_{filename}")
                cv2.imwrite(save_path, final_img)
                print(f"成功: {filename}")
                success_count += 1

            else:
                print(f"失敗 (圓數量不對: {len(circles)}): {filename}")
                fail_count += 1
        else:
            print(f"失敗 (找不到圓): {filename}")
            fail_count += 1

    print(f"\n處理完成")
    print(f"成功: {success_count} 張")
    print(f"失敗: {fail_count} 張")
    print(f"圖片已儲存至: {OUTPUT_FOLDER}")


# 執行主程式
if __name__ == "__main__":
    process_batch()