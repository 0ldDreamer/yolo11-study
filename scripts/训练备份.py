from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"yolo11n.pt")
    model.train(
        data = r"coco8.yaml",
        epochs = 100,
        imgsz = 640,
        batch = -1,
        cache = False,
        workers = 0,
    )