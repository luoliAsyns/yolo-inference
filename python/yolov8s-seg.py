from ultralytics import YOLO
import cv2

# ===================== 配置 =====================
CONFIDENCE = 0.25
CAMERA_INDEX = 0  # 找不到就改成 1
# =================================================

# 加载模型
model = YOLO("yolov8s-seg.pt")

# 打开摄像头
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("❌ 打不开摄像头！尝试 CAMERA_INDEX=1")
    exit()

print("✅ 开始实时分割，按 Q 退出")

# 主循环
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔥 核心：最简单、最稳的推理方式（不会报错）
    results = model(frame, conf=CONFIDENCE)

    # 绘制结果
    annotated_frame = results[0].plot()

    # 显示
    cv2.imshow("iVCam YOLOv8 实时分割", annotated_frame)

    # 按 Q 退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放
cap.release()
cv2.destroyAllWindows()