import cv2
import numpy as np


def crop_white_frame(image_path):
    # 1. 讀取圖片
    img = cv2.imread(image_path)
    if img is None:
        print("無法讀取圖片")
        return

    # 2. 轉為灰階 (Grayscale)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 定義白色的 HSV 範圍 (這裡需要根據實際圖片微調)
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 30, 255])
    mask = cv2.inRange(hsv, lower_white, upper_white)


    # 3. 二值化處理 (Thresholding)
    # 設定閾值，這裡設 200，表示亮度大於 200 的變為白色(255)，其餘黑色
    # 如果白框在某些光線下不夠白，可以調低這個數值 (例如 180 或 150)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

    #thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    #thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    #thresh = cv2.dilate(thresh, kernel, iterations=1)

    # 4. 尋找輪廓 (Find Contours)
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    possible_targets = []
    min_area = 500  # 設定一個最小面積門檻，過濾掉太小的雜訊

    if not contours:
        print("未偵測到任何輪廓")
        return

    # 5. 篩選目標輪廓
    # 假設白框是圖中「面積最大」的白色區域
    target_contour = max(contours, key=cv2.contourArea)
    final_mask = np.zeros_like(thresh)
    cv2.drawContours(final_mask, [target_contour], -1, 255, thickness=cv2.FILLED)

    # 也可以加入額外判斷：例如面積要大於某個值，避免裁到雜訊
    if cv2.contourArea(target_contour) < 6000:
        print("偵測到的區域太小，可能不是目標白框")
        return

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area:
            # 2. 計算輪廓周長
            peri = cv2.arcLength(cnt, True)
            # 進行多邊形擬合，0.02 是擬合精度，越小越精確
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

            # 3. 如果頂點數量為 4，則可能是一個矩形
            if len(approx) == 4:
                possible_targets.append(cnt)

    if possible_targets:
        largest_rectangle = max(possible_targets, key=cv2.contourArea)

        # 創造全黑圖片並繪製結果
        final_mask = np.zeros_like(thresh)
        cv2.drawContours(final_mask, [largest_rectangle], -1, 255, thickness=cv2.FILLED)

    # 6. 取得外接矩形並裁切 (Bounding Box)
    x, y, w, h = cv2.boundingRect(target_contour)

    # 這裡進行裁切 (RoI: Region of Interest)
    crop_img = img[y:y + h, x:x + w]

    # 顯示或儲存結果
    cv2.imshow("Original", img)
    cv2.imshow("Threshold", thresh)  # 可以看一下二值化結果是否乾淨
    cv2.imshow('Isolated Rectangular Frame', final_mask)
    cv2.imshow("Cropped", crop_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# 使用範例
crop_white_frame('WIN_20260202_19_07_15_Pro.jpg')