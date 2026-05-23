"""
INT8 calibration for TensorRT via ONNX Runtime.
Feed sample images through the model so TensorRT can calibrate INT8 quantization.
Run once; generates engines/int8.calib. Subsequent runs load the cache.

Usage: python calibrate_int8.py [--images path/to/images/] [--count 100]
"""
import argparse
import onnxruntime as ort
import numpy as np
from pathlib import Path

def calibrate(model_path: str, cache_dir: str, calibration_images: list[np.ndarray]):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    trt_opts = {
        'device_id': '0',
        'trt_fp16_enable': '1',
        'trt_int8_enable': '1',
        'trt_int8_calibration_table_name': str(Path(cache_dir) / 'int8.calib'),
        'trt_int8_num_calibration_batches': str(len(calibration_images)),
        'trt_engine_cache_enable': '1',
        'trt_engine_cache_path': cache_dir,
    }

    print(f"Building INT8 engine with {len(calibration_images)} calibration frames...")
    session = ort.InferenceSession(
        model_path, opts,
        providers=[('TensorrtExecutionProvider', trt_opts)])

    # Feed calibration data — ONNX Runtime caches inputs, then runs calibration
    for i, img in enumerate(calibration_images):
        if i % 10 == 0:
            print(f"  calibration frame {i}/{len(calibration_images)}")
        session.run(None, {'images': img})

    print(f"Done. Calibration table saved to {cache_dir}/int8.calib")
    print(f"Engine cached in {cache_dir}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--images', default='calibration_images/')
    p.add_argument('--count', type=int, default=50)
    p.add_argument('--model', default='../models/yolov8s-seg.onnx')
    p.add_argument('--cache', default='../src/InterviewVision.Segmentation/engines/')
    args = p.parse_args()

    # Generate dummy calibration images (normalized RGB, 640x640)
    # In production, replace with real camera frames
    rng = np.random.RandomState(42)
    imgs = [
        rng.rand(1, 3, 640, 640).astype(np.float32)
        for _ in range(args.count)
    ]

    calibrate(args.model, args.cache, imgs)
