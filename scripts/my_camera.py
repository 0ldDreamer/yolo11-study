from ultralytics import YOLO

import cv2
#摄像头监测
model = YOLO(r"yolo11s.pt")
results = model(
    source = 0,
    stream = True,
)

for result in results:
    plotted = result.plot()
    cv2.imshow("yolo inderence", plotted)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break