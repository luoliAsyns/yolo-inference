from ultralytics import YOLO
import cv2
import time
from collections import deque
import numpy as np

# ===================== 配置 =====================
CONFIDENCE = 0.25
CAMERA_INDEX = 0
IMGSZ = 640          # 推理分辨率，320/480/640 越小越快
ENABLE_FP16 = True   # GPU FP16 半精度
DRAW_MASKS = True    # 是否画分割 mask（最吃 CPU，关掉可大幅降 CPU）
SHOW_FPS = True
# =================================================

# 加载模型 + 预热
model = YOLO("yolov8s-seg.pt")
model.to("cuda")

dummy = np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8)
model(dummy, imgsz=IMGSZ, conf=CONFIDENCE, device="cuda", half=ENABLE_FP16, verbose=False)

# 摄像头
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cam_fps = cap.get(cv2.CAP_PROP_FPS)
if cam_fps <= 0:
    cam_fps = 30  # 默认假设 30fps
if not cap.isOpened():
    print("Cannot open camera! Try CAMERA_INDEX=1")
    exit()

print(f"Camera FPS: {cam_fps:.0f}")
print("Real-time segmentation started. Press Q to quit.")

fps_counter = deque(maxlen=30)
target_interval = 1.0 / cam_fps  # 按摄像头帧率限帧

last_display_time = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 帧率控制：不要比摄像头跑得快（避免重复处理同一帧）
    now = time.perf_counter()
    if now - last_display_time < target_interval * 0.8:
        time.sleep(0.001)
        continue
    last_display_time = now

    t0 = time.perf_counter()

    results = model(frame, imgsz=IMGSZ, conf=CONFIDENCE, device="cuda", verbose=False)

    # plot: 按需关闭 mask 渲染，大幅降 CPU
    annotated = results[0].plot(
        masks=DRAW_MASKS,
        boxes=True,
        labels=True,
    )

    dt = time.perf_counter() - t0
    fps_counter.append(1.0 / dt if dt > 0 else 0)

    if SHOW_FPS:
        fps = sum(fps_counter) / len(fps_counter)
        cv2.putText(annotated, f"{fps:.1f} FPS | {dt*1000:.1f}ms",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("YOLOv8 Segmentation (GPU)", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
