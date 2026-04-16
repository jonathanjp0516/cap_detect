from ultralytics import YOLO

def get_model_stats(model_path):
    model = YOLO(model_path)
    # imgsz 設為訓練或推論時的大小，通常是 640
    results = model.info(detailed=False, imgsz=640)
    # info() 會直接在終端機印出：
    # Model summary: xxx layers, xxx parameters, xxx gradients, xxx GFLOPs
    return results

print("--- 模型一 (Crop_v11n) 統計 ---")
get_model_stats('module/cap_crop_mod.pt')

print("\n--- 模型二 (Detect_v11n) 統計 ---")
get_model_stats('module/cap_detect_mod.pt')

print("\n--- 單大模型 (v11x) 統計 ---")
get_model_stats('v11m_test/runs/train_result/weights/best.pt')