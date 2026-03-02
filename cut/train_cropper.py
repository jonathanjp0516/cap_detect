from ultralytics import YOLO

def train_model():
    model = YOLO("yolo11m.pt")
    result = model.train(data='data.yaml', epochs=50, imgsz=640, project='socket_cropper', name='run1')

if __name__ == '__main__':
    train_model()

