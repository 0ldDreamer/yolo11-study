from ultralytics import YOLO

# 之前中断过训练，继续训练：
if __name__ == '__main__':
    # 1. 加载上次保存的 last.pt（建议填绝对路径）
    model = YOLO(r"D:\code\DeepLearning\ultralytics-8.3.163\runs\detect\train5\weights\last.pt")
    # 2. 直接传入 resume=True，无需再传 data、epochs 等参数，它会自动读取上次的配置继续跑完
    model.train(resume = True)


# # 上次训练已结束，在之前训练模型的基础上再次训练：
# if __name__ == '__main__':
#     # 1. 加载上次表现最好的权重 best.pt
#     model = YOLO(r"D:\code\DeepLearning\ultralytics-8.3.163\runs\detect\train\weights\best.pt")
#     # 2. 重新开启一个训练任务，指定数据集和新的轮数
#     model.train(
#         data = r"CSGO.v7-full-data-augment.yolov11.yaml",
#         epochs = 70,  # 新跑 70 轮
#         imgsz = 640,
#         batch = -1,
#         cache = False,
#         workers = 1
#     )