import cv2
import numpy as np
import os
import glob

# 1. 資料夾設定
INPUT_FOLDER = 'images_raw'       # 原始圖片資料夾名稱
OUTPUT_FOLDER = 'images_cropped'  # 輸出圖片資料夾名稱
EXTENSIONS = ['*.jpg', '*.jpeg', '*.png', '*.bmp'] # 支援的副檔名



def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # 左上
    rect[2] = pts[np.argmax(s)]  # 右下

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # 右上
    rect[3] = pts[np.argmax(diff)]  # 左下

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

        align_pcb(file_path)

def align_pcb(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("找不到圖片")
        return

    output = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Median Blur
    gray = cv2.medianBlur(gray, 5)

    #HCT
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,  # 解析度倒數，1 代表與原圖一樣，數值越大偵測越粗略
        minDist=100,  # 圓心之間的最小距離 (避免同一個洞被重複偵測)
        param1=50,  # Canny 邊緣檢測的高閾值
        param2=40,  # 圓心檢測閾值 (越小越敏感，但也容易誤判)
        minRadius=45,  # 最小半徑 (根據你的圖片像素調整)
        maxRadius=60  # 最大半徑 (散熱孔通常很大)
    )

    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")

        for (x, y, r) in circles:
            cv2.circle(output, (x, y), r, (0, 255, 255), 2)

        circles = sorted(circles, key=lambda x: x[2], reverse=True)[:4]

        if len(circles) == 4:
            print(f"成功找到散熱孔")

            # 取出圓心座標
            pts = np.array([[x, y] for (x, y, r) in circles], dtype="float32")

            # 排序座標 (左上, 右上, 右下, 左下)
            rect = order_points(pts)

            dst_size = 600
            dst_pts = np.array([
                [0, 0],
                [dst_size - 1, 0],
                [dst_size - 1, dst_size - 1],
                [0, dst_size - 1]], dtype="float32")

            M = cv2.getPerspectiveTransform(rect, dst_pts)
            warped = cv2.warpPerspective(img, M, (dst_size, dst_size))

            for (x, y) in rect:
                cv2.circle(output, (int(x), int(y)), 10, (0, 0, 255), -1)

            cv2.imshow("Detected Holes", output)
            cv2.imshow("Warped & Cropped Result", warped)

            # 儲存結果
            # cv2.imwrite("warped_result.jpg", warped)

        else:
            print(f"偵測到 {len(circles)} 個圓，無法構成四邊形。請調整參數。")
            cv2.imshow("Detected Holes", output)

    else:
        print("未偵測到任何圓形")
        cv2.imshow("Original", img)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


# 執行
if __name__ == "__main__": # 請換成你的圖片路徑
    process_batch()