import cv2
import numpy as np
import math
from mss import mss
from ultralytics import YOLO
import win32api
import win32con

#说明：锁头挂，按住alt生效
# 控制鼠标相对移动的函数
def move_mouse(dx, dy):
    # MOUSEEVENTF_MOVE 表示相对移动
    win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, int(dx), int(dy), 0, 0)


if __name__ == '__main__':
    # 1. 加载模型
    model = YOLO(r"D:\code\DeepLearning\ultralytics-8.3.163\models\trained_models\csgo_detect.pt")
    names = model.names

    # 2. 屏幕截取配置
    screen_w, screen_h = 2560, 1440
    crop_size = 960

    monitor = {
        "top": (screen_h - crop_size) // 2,
        "left": (screen_w - crop_size) // 2,
        "width": crop_size,
        "height": crop_size
    }

    # 截图的中心点即为准星
    crosshair_x = crop_size // 2
    crosshair_y = crop_size // 2

    # ==========================================
    # 3. 鼠标控制参数（核心修改区域）
    # ==========================================
    smooth_factor = 0.8  # 将平滑系数从 0.5 提高到 0.9，让拉枪更果断
    sensitivity_multiplier = 1.2  # 新增：灵敏度补偿倍率。
    # -> 觉得准星还是跟不上：调大（如 2.2, 2.5）
    # -> 觉得准星拉过头乱晃：调小（如 1.2, 0.8）

    with mss() as sct:
        while True:
            # 抓取画面
            img = np.array(sct.grab(monitor))
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

            # 模型推理
            results = model.predict(
                img,
                conf=0.25,
                iou=0.45,
                device=0,
                verbose=False
            )

            min_dist = float('inf')
            best_dx = 0
            best_dy = 0

            # 解析检测结果
            if results[0].boxes is not None:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0].item())
                    class_name = names[cls_id]

                    if class_name in ['ct_h', 't_h']:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                        target_center_x = (x1 + x2) / 2
                        target_center_y = (y1 + y2) / 2

                        dx = target_center_x - crosshair_x
                        dy = target_center_y - crosshair_y

                        # 计算目标到准星的欧氏距离
                        dist = math.hypot(dx, dy)

                        # 找出距离准星最近的头部
                        if dist < min_dist:
                            min_dist = dist
                            best_dx = dx
                            best_dy = dy

            # --- 鼠标控制逻辑 ---
            # 只有当找到目标，且按下了特定按键时才执行移动
            # 0x12 是 Alt 键的虚拟键码
            if min_dist < float('inf'):
                if win32api.GetAsyncKeyState(0x12) < 0:
                    # 核心修改：结合平滑系数和游戏补偿倍率，计算最终位移
                    final_dx = best_dx * smooth_factor * sensitivity_multiplier
                    final_dy = best_dy * smooth_factor * sensitivity_multiplier

                    move_mouse(final_dx, final_dy)

            # 绘制结果并显示
            annotated_frame = results[0].plot()
            cv2.imshow("Center Detection", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cv2.destroyAllWindows()