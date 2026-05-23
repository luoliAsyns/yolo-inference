"""Export YOLOv8s-seg to ONNX with FP16 for GPU inference."""
from ultralytics import YOLO

model = YOLO("yolov8s-seg.pt")
model.export(format="onnx", imgsz=640, half=True, simplify=True, opset=17)
print("Done → yolov8s-seg.onnx")
