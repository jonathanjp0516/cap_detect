from ultralytics import YOLO

# 1. 載入預訓練的 nano 模型
model = YOLO('yolo11n.pt')

# 2. 開始訓練
# data='你的data.yaml路徑'
# epochs=50: 訓練 50 輪就非常足夠了
# imgsz=640: 標準尺寸
results = model.train(data='path/to/your/mini_dataset/data.yaml', epochs=50, imgsz=640, project='socket_cropper', name='run1')

print("訓練完成！模型權重保存在 socket_cropper/run1/weights/best.pt")