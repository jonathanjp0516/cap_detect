import cv2
import os
import numpy as np
from ultralytics import YOLO


class DualModelValidator:
    def __init__(self, crop_model_path, detect_model_path, conf_threshold=0.5):
        self.conf_threshold = conf_threshold

        print("開始載入雙模型...")
        self.crop_model = YOLO(crop_model_path)
        self.detect_model = YOLO(detect_model_path)

        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        self.crop_model(dummy_img, verbose=False)
        self.detect_model(dummy_img, verbose=False)
        print("模型載入與預熱完成！\n")

    def export_yolo_label(self, mapped_boxes, img_w, img_h, txt_path):
        with open(txt_path, 'w') as f:
            for box in mapped_boxes:
                # mapped_boxes 格式預期為: [abs_x1, abs_y1, abs_x2, abs_y2, conf, cls_id]
                x1, y1, x2, y2, conf, cls_id = box
                cx = (x1 + x2) / 2.0 / img_w
                cy = (y1 + y2) / 2.0 / img_h
                w = (x2 - x1) / img_w
                h = (y2 - y1) / img_h
                f.write(f"{int(cls_id)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

    def process_image(self, image_path, output_img_path, output_txt_path):
        """處理單張影像的核心邏輯"""
        img = cv2.imread(image_path)
        if img is None:
            print(f"\n無法讀取影像 {image_path}，已跳過。")
            return False

        original_img = img.copy()
        h_img, w_img = img.shape[:2]
        mapped_boxes_for_export = []

        # [階段一] 尋找 ROI
        crop_results = self.crop_model(img, conf=self.conf_threshold, verbose=False)

        if len(crop_results[0].boxes) > 0:
            best_box = crop_results[0].boxes[0]
            x1, y1, x2, y2 = best_box.xyxy[0].cpu().numpy().astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, x2), min(h_img, y2)

            crop_img = img[y1:y2, x1:x2]

            if crop_img.size > 0:
                # [階段二] 針對 ROI 內部偵測瑕疵
                detect_results = self.detect_model(crop_img, verbose=False)[0]
                boxes_data = detect_results.boxes.data.cpu().numpy().tolist()

                # 畫出 ROI 裁切框 (藍色)
                cv2.rectangle(original_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(original_img, "ROI", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

                # 座標映射回原圖並畫出瑕疵
                for box in boxes_data:
                    bx1, by1, bx2, by2, conf, cls_id = box
                    abs_x1, abs_y1 = int(bx1) + x1, int(by1) + y1
                    abs_x2, abs_y2 = int(bx2) + x1, int(by2) + y1

                    mapped_boxes_for_export.append([abs_x1, abs_y1, abs_x2, abs_y2, conf, cls_id])

                    cv2.rectangle(original_img, (abs_x1, abs_y1), (abs_x2, abs_y2), (0, 0, 255), 2)
                    label = f"Class {int(cls_id)} {conf:.2f}"
                    cv2.putText(original_img, label, (abs_x1, abs_y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255),
                                2)

        # 輸出 YOLO 標記檔
        if mapped_boxes_for_export:
            self.export_yolo_label(mapped_boxes_for_export, w_img, h_img, output_txt_path)
        else:
            # 沒瑕疵就產空 TXT 作為背景圖
            open(output_txt_path, 'w').close()

        # 儲存畫好框的預覽圖
        cv2.imwrite(output_img_path, original_img)
        return True

    def process_folder(self, input_dir, output_dir):
        """批次處理整個資料夾的影像"""
        if not os.path.exists(input_dir):
            print(f"錯誤：找不到輸入資料夾 '{input_dir}'")
            return

        # 確保輸出目錄存在
        os.makedirs(output_dir, exist_ok=True)

        # 篩選常見的影像格式
        valid_exts = ('.jpg', '.jpeg', '.png', '.bmp')
        image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_exts)]

        if not image_files:
            print(f"在 '{input_dir}' 中找不到支援的影像檔案。")
            return

        print(f"開始批次處理，共找到 {len(image_files)} 張影像...")
        success_count = 0

        for idx, filename in enumerate(image_files, 1):
            img_path = os.path.join(input_dir, filename)
            base_name = os.path.splitext(filename)[0]

            # 設定輸出路徑
            out_img_path = os.path.join(output_dir, f"{base_name}_result.jpg")
            out_txt_path = os.path.join(output_dir, f"{base_name}.txt")

            # 進度提示 (使用 \r 覆蓋同一行)
            print(f"處理進度 [{idx}/{len(image_files)}] : {filename}", end="\r")

            if self.process_image(img_path, out_img_path, out_txt_path):
                success_count += 1

        print(f"\n批次處理完成！成功處理 {success_count}/{len(image_files)} 張影像。")
        print(f"結果已儲存至 '{os.path.abspath(output_dir)}'")


if __name__ == "__main__":
    # 初始化驗證器
    validator = DualModelValidator(
        crop_model_path='module/cap_crop_mod.pt',
        detect_model_path='module/cap_detect_mod.pt'
    )

    # 定義輸入與輸出資料夾名稱
    INPUT_FOLDER = "v11x_test/valid_img/images"
    OUTPUT_FOLDER = "v11x_test/valid"

    # 建立測試用的輸入資料夾與假影像（確保程式可以直接跑起來測試）
    if not os.path.exists(INPUT_FOLDER):
        os.makedirs(INPUT_FOLDER)
        cv2.imwrite(os.path.join(INPUT_FOLDER, 'test_image1.jpg'), np.zeros((640, 640, 3), dtype=np.uint8))
        cv2.imwrite(os.path.join(INPUT_FOLDER, 'test_image2.jpg'), np.zeros((640, 640, 3), dtype=np.uint8))

    # 執行資料夾批次處理
    validator.process_folder(input_dir=INPUT_FOLDER, output_dir=OUTPUT_FOLDER)