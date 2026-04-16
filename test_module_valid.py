import numpy as np
from ultralytics.utils.metrics import DetMetrics, box_iou
from test_auto_annotated import DualModelValidator

# 這是概念腳本，用於論文數據統計
def validate_system(val_loader, crop_model, detect_model):
    # 初始化指標統計器
    stats = []

    for batch in val_loader:
        img = batch['img']
        gt_boxes = batch['bboxes']  # 原圖標記

        # 1. 跑 Crop Model
        crop_results = crop_model(img, verbose=False)

        if len(crop_results[0].boxes) > 0:
            # 2. 裁切並跑 Detect Model
            # (這部分使用你之前寫的座標映射邏輯...)
            pred_boxes = DualModelValidator.process_image(img, crop_results, detect_model)
        else:
            pred_boxes = []  # 第一層漏抓，後面全是 0

        # 3. 將 pred_boxes 與 gt_boxes 進行 IoU 比較並存入 stats
        # 這裡建議使用 torchmetrics 的 MeanAveragePrecision 套件
        # 或者手動記錄 TP/FP 以計算 Precision-Recall Curve

    return "系統總合 mAP"