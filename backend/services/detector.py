# -*- coding: utf-8 -*-
"""YOLO26 推理封装：模型只加载一次，避免每次请求重复加载。"""
from pathlib import Path
from threading import Lock
import time
import cv2
import torch
from ultralytics import YOLO

class PCBDetector:
    def __init__(self, model_path, class_names):
        self.model_path = Path(model_path)
        self.class_names = class_names
        self.model = None
        self.lock = Lock()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"模型权重不存在：{self.model_path}")
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self._load_model()

    def _load_model(self):
        print(f"[PCB-Vision] 正在加载模型：{self.model_path}", flush=True)
        self.model = YOLO(str(self.model_path))
        device_name = torch.cuda.get_device_name(0) if self.device == 0 else "CPU"
        print(f"[PCB-Vision] 模型加载成功，设备：{device_name}", flush=True)

    def predict(self, image_path, output_path, conf=0.25, iou=0.45, imgsz=640):
        image_path = Path(image_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 先验证文件能被 OpenCV 解码，避免将坏文件交给模型。
        image = cv2.imdecode(
            __import__("numpy").fromfile(str(image_path), dtype="uint8"),
            cv2.IMREAD_COLOR
        )
        if image is None:
            raise ValueError("无法读取图片，请检查图片是否损坏或格式是否正确")

        start = time.perf_counter()
        with self.lock:
            results = self.model.predict(
                source=str(image_path),
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=self.device,
                verbose=False,
                save=False
            )
        inference_ms = round((time.perf_counter() - start) * 1000, 2)

        if not results:
            raise RuntimeError("YOLO 没有返回预测结果")

        result = results[0]
        plotted = result.plot()
        ok, encoded = cv2.imencode(".jpg", plotted, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError("预测结果图片编码失败")
        encoded.tofile(str(output_path))
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("预测结果图片保存失败")

        detections = []
        boxes = result.boxes
        if boxes is not None:
            xyxy = boxes.xyxy.cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            class_ids = boxes.cls.cpu().tolist()
            for box, score, class_id in zip(xyxy, confidences, class_ids):
                cid = int(class_id)
                detections.append({
                    "class_id": cid,
                    "class_name": self.class_names.get(cid, result.names.get(cid, str(cid))),
                    "confidence": round(float(score), 4),
                    "bbox": [round(float(v), 2) for v in box]
                })

        return {
            "detections": detections,
            "inference_ms": inference_ms,
            "device": "GPU" if self.device == 0 else "CPU"
        }
