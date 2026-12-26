# -*- coding: utf-8 -*-
"""PCB-Vision Flask API."""
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from pathlib import Path
from werkzeug.utils import secure_filename
from datetime import datetime
import uuid

from config import Config
from services.detector import PCBDetector
from database.db import init_db, insert_record, get_record, list_records

app = Flask(__name__)
@app.get("/")
def index():
    return jsonify({
        "code": 200,
        "message": "PCB-Vision Flask API 正常运行",
        "routes": [
            "/",
            "/api/health",
            "/api/detection/predict",
            "/api/records"
        ]
    })

@app.get("/api/routes")
def show_routes():
    return jsonify({
        "code": 200,
        "data": [
            str(rule)
            for rule in app.url_map.iter_rules()
        ]
    })
app.config.from_object(Config)
CORS(app, resources={r"/api/*": {"origins": "*"}})

detector = PCBDetector(
    model_path=app.config["MODEL_PATH"],
    class_names=app.config["CLASS_NAMES"]
)

@app.get("/api/health")
def health():
    return jsonify({
        "code": 200,
        "message": "ok",
        "data": {
            "service": "PCB-Vision Flask API",
            "model_exists": Path(app.config["MODEL_PATH"]).is_file(),
            "upload_dir": str(app.config["UPLOAD_DIR"]),
            "result_dir": str(app.config["RESULT_DIR"])
        }
    })

@app.post("/api/detection/predict")
def predict():
    """上传图片并立即执行检测。字段：image；可选 conf、iou、imgsz。"""
    if "image" not in request.files:
        return jsonify(code=400, message="缺少 image 文件字段", data=None), 400

    file = request.files["image"]
    if not file or not file.filename:
        return jsonify(code=400, message="请选择图片文件", data=None), 400

    original_name = secure_filename(file.filename)
    suffix = Path(original_name).suffix.lower()
    if suffix not in app.config["ALLOWED_EXTENSIONS"]:
        return jsonify(code=400, message="不支持的图片格式", data=None), 400

    record_id = uuid.uuid4().hex
    stored_name = f"{record_id}{suffix}"
    upload_path = Path(app.config["UPLOAD_DIR"]) / stored_name
    result_name = f"{record_id}_pred.jpg"
    result_path = Path(app.config["RESULT_DIR"]) / result_name

    try:
        file.save(upload_path)
        if upload_path.stat().st_size == 0:
            upload_path.unlink(missing_ok=True)
            return jsonify(code=400, message="上传文件为空", data=None), 400

        conf = float(request.form.get("conf", 0.25))
        iou = float(request.form.get("iou", 0.45))
        imgsz = int(request.form.get("imgsz", 640))
        if not (0.0 <= conf <= 1.0 and 0.0 <= iou <= 1.0 and 32 <= imgsz <= 2048):
            return jsonify(code=400, message="conf/iou 必须在 0~1，imgsz 必须在 32~2048", data=None), 400

        detection = detector.predict(
            image_path=upload_path,
            output_path=result_path,
            conf=conf,
            iou=iou,
            imgsz=imgsz
        )

        data = {
            "id": record_id,
            "filename": original_name,
            "image_url": f"/uploads/{stored_name}",
            "result_image_url": f"/results/{result_name}",
            "total_defects": len(detection["detections"]),
            "detections": detection["detections"],
            "inference_ms": detection["inference_ms"],
            "device": detection["device"],
            "created_at": datetime.now().isoformat(timespec="seconds")
        }
        insert_record(data)
        return jsonify(code=200, message="检测成功", data=data)

    except Exception as exc:
        app.logger.exception("PCB image prediction failed")
        return jsonify(code=500, message=f"检测失败：{str(exc)}", data=None), 500

@app.get("/api/detection/result/<record_id>")
def detection_result(record_id):
    record = get_record(record_id)
    if not record:
        return jsonify(code=404, message="检测记录不存在", data=None), 404
    return jsonify(code=200, message="success", data=record)

@app.get("/api/records")
def records():
    try:
        limit = min(max(int(request.args.get("limit", 50)), 1), 200)
    except ValueError:
        limit = 50
    return jsonify(code=200, message="success", data=list_records(limit))

@app.get("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_DIR"], filename)

@app.get("/results/<path:filename>")
def result_file(filename):
    return send_from_directory(app.config["RESULT_DIR"], filename)

@app.errorhandler(404)
def not_found(_):
    return jsonify(code=404, message="接口或资源不存在", data=None), 404

if __name__ == "__main__":
    init_db()
    Path(app.config["UPLOAD_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["RESULT_DIR"]).mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("PCB-Vision Flask API 启动")
    print(f"模型权重：{app.config['MODEL_PATH']}")
    print("接口地址：http://127.0.0.1:5000")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
