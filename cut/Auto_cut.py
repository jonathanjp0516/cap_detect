import cv2
import os
import glob
from ultralytics import YOLO
import numpy as np

# --- 設定 ---
# 1. 剛訓練好的模型路徑
model_path = 'socket_cropper/run133/weights/best.pt'
# 2. 原始大圖資料夾
source_folder = './images_raw'
# 3. 切好後要存哪裡
output_folder = './images_cropped'
# 4. 信心度門檻 (因為任務簡單，通常可以設高一點，例如 0.5 或 0.6)
conf_threshold = 0.5

# --- 主程式 ---
# 載入模型
print(f"正在載入模型: {model_path}...")
model = YOLO(model_path)

# 建立輸出資料夾
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 抓取所有圖片
image_paths = glob.glob(os.path.join(source_folder, "*.jpg"))  # 依實際副檔名修改
print(f"找到 {len(image_paths)} 張圖片，開始 AI 批次裁切...")

count = 0
for img_path in image_paths:
    filename = os.path.basename(img_path)

    # 讀取原圖 (為了之後裁切用)
    original_img = cv2.imread(img_path)
    if original_img is None: continue
    h_img, w_img, _ = original_img.shape

    # 進行預測 (Inference)
    # verbose=False 關閉大量終端機輸出
    results = model(img_path, conf=conf_threshold, verbose=False)

    # 檢查是否有偵測到物件
    if len(results[0].boxes) > 0:
        # 找出信心度最高的那個框 (假設一張圖只有一個 socket)
        best_box = results[0].boxes[0]

        # 取得座標 (x1, y1, x2, y2) 並轉成整數
        # .cpu().numpy() 是為了確保 tensor 轉回 numpy 陣列
        x1, y1, x2, y2 = best_box.xyxy[0].cpu().numpy().astype(int)

        # --- 安全邊界檢查 (重要!) ---
        # 確保座標不會超出圖片範圍，不然程式會崩潰
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w_img, x2)
        y2 = min(h_img, y2)

        # 進行裁切 (利用 NumPy Slicing)
        # 注意 opencv 是 [y:y+h, x:x+w] 也就是 [y1:y2, x1:x2]
        crop_img = original_img[y1:y2, x1:x2]

        # 檢查裁切出來的圖片是否有效 (長寬大於0)
        if crop_img.size > 0:
            save_path = os.path.join(output_folder, f"crop_{filename}")
            cv2.imwrite(save_path, crop_img)
            conf = best_box.conf[0].item()
            print(f"成功裁切: {filename} (信心度: {conf:.2f})")
            count += 1
        else:
            print(f"裁切失敗 (區域無效): {filename}")
    else:
        print(f"未偵測到 Socket: {filename}")

print(f"全部完成！共成功處理 {count} / {len(image_paths)} 張圖片。")
print(f"結果存於: {output_folder}")