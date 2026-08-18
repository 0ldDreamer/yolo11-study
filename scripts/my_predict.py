from ultralytics import YOLO

# model = YOLO(r"yolo11n.pt")
# model.predict(
#     source=r"ultralytics/assets",
#     save=True,
#     show=False,
# )

#屏幕预测
if __name__ == '__main__':
    # 1. 加载你的最优模型
    model = YOLO(r"D:\code\DeepLearning\ultralytics-8.3.163\runs\detect\train5\weights\best.pt")

    # 2. 预测并获取生成器
    results = model.predict(
        source="screen",
        show=True,
        conf=0.35,      # 置信度阈值
        device=0,       # 使用 GPU
        stream=True     # 开启流式模式
    )

    # 3. 核心修改：使用 for 循环持续驱动生成器逐帧渲染
    for r in results:
        pass  # 运行时会在桌面上弹出名为 'screen' 的检测窗口，在窗口激活状态下按 'q' 键即可退出