from ultralytics import YOLO

model = YOLO(r"D:\code\DeepLearning\ultralytics-8.3.163\models\yolo11s.pt")

print(model.task)
print(model.names)
print(sum(p.numel() for p in model.parameters()))