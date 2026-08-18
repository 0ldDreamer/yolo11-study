from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"yolo11s.pt")
    model.train(
        data = r"CSGO.v7-full-data-augment.yolov11.yaml",
        epochs = 100,
        imgsz = 640,
        batch = -1,
        cache = False,
        workers = 1,
    )