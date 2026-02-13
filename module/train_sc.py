from ultralytics import YOLO

def train_model():
    model = YOLO("yolo11n.pt")

    result = model.train(
        data = "data.yaml",
        epochs = 100,
        imgsz = 640,
        device = "cuda:0",
        workers = 8,
        batch = 32,
        project="runs/train",
        name="DSP_Cap",
        mosaic=1.0,
        close_mosaic=10,
        degrees=0.0,
        translate=0.1,
        scale=0.1,
        fliplr=0.0
    )

if __name__ == '__main__':
    train_model()