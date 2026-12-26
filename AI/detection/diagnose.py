
"""
PCB-Vision - YOLO26s 数据集与模型诊断工具

功能：
1. 检查 Train / Val / Test 标签
2. 统计九类缺陷数量
3. 加载当前 best.pt
4. 对验证集进行预测
5. 统计 TP / FP / FN
6. 保存漏检、误检可视化图片
7. 导出 CSV 诊断报告

注意：
只使用 Val 集进行模型诊断，不使用 Test 集调参。
"""

import csv
import yaml
import cv2
import torch
import numpy as np

from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO


# ============================================================
# 1. 路径配置
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_YAML = (
    ROOT / "datasets" / "processed"
    / "pcb_balanced_v1" / "data.yaml"
)

MODEL_PATH = ROOT / "weights" / "pcb_best.pt"

OUTPUT_DIR = ROOT / "diagnostics" / "pcb_vision_v2"

# 预测参数
IMAGE_SIZE = 640
DEVICE = 0

# 最终统计使用的预测置信度
CONF_THRESHOLD = 0.25

# 预测框与真实框的匹配 IoU
IOU_THRESHOLD = 0.50

# 低置信度预测的最低保存阈值
LOW_CONF_THRESHOLD = 0.05

# 每类最多保存多少张错误图片
MAX_IMAGES_PER_CLASS = 30

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# ============================================================
# 2. 读取数据集配置
# ============================================================

def load_config():

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"找不到数据配置：{DATA_YAML}"
        )

    with open(DATA_YAML, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    dataset_root = Path(config["path"])

    if not dataset_root.is_absolute():
        dataset_root = DATA_YAML.parent / dataset_root

    names = config["names"]

    if isinstance(names, dict):
        names = [
            names[i] if i in names else names[str(i)]
            for i in range(int(config["nc"]))
        ]

    return dataset_root, names


# ============================================================
# 3. YOLO 标签读取
# ============================================================

def read_label(label_path):

    boxes = []
    invalid_lines = 0

    if not label_path.exists():
        return boxes, invalid_lines

    with open(label_path, "r", encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            try:

                if len(parts) != 5:
                    raise ValueError("标签字段数量不是5")

                cls_id = int(float(parts[0]))

                x, y, w, h = map(float, parts[1:])

                if (
                    cls_id < 0
                    or x < 0 or x > 1
                    or y < 0 or y > 1
                    or w <= 0 or w > 1
                    or h <= 0 or h > 1
                    or x - w / 2 < -1e-6
                    or x + w / 2 > 1 + 1e-6
                    or y - h / 2 < -1e-6
                    or y + h / 2 > 1 + 1e-6
                ):
                    raise ValueError("类别ID或归一化坐标异常")

                boxes.append([
                    cls_id, x, y, w, h
                ])

            except Exception:
                invalid_lines += 1

    return boxes, invalid_lines


# ============================================================
# 4. 数据集标签统计
# ============================================================

def audit_dataset(dataset_root, names):

    print("\n" + "=" * 65)
    print("开始检查数据集标签")
    print("=" * 65)

    stats = defaultdict(
        lambda: {
            "images": 0,
            "instances": 0
        }
    )

    audit_rows = []

    for split in ["train", "val", "test"]:

        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split

        if not image_dir.exists():
            print(f"警告：找不到图片目录 {image_dir}")
            continue

        images = [
            p for p in image_dir.rglob("*")
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        total_images = len(images)
        total_instances = 0
        invalid_total = 0
        missing_labels = 0

        print(f"\n{split.upper()}：{total_images} 张图片")

        for image_path in images:

            label_path = (
                label_dir
                / image_path.relative_to(image_dir).with_suffix(".txt")
            )

            boxes, invalid = read_label(label_path)

            invalid_total += invalid

            if not label_path.exists():
                missing_labels += 1

            image_classes = set()

            for box in boxes:

                cls_id = box[0]

                if cls_id >= len(names):
                    invalid_total += 1
                    continue

                stats[(split, cls_id)]["instances"] += 1
                image_classes.add(cls_id)
                total_instances += 1

            for cls_id in image_classes:
                stats[(split, cls_id)]["images"] += 1

        print(f"标注框数量：{total_instances}")
        print(f"缺失标签文件：{missing_labels}")
        print(f"异常标签行：{invalid_total}")

        audit_rows.append({
            "split": split,
            "images": total_images,
            "instances": total_instances,
            "missing_labels": missing_labels,
            "invalid_labels": invalid_total
        })

    # 输出类别统计
    print("\n" + "=" * 65)
    print("九类缺陷分布")
    print("=" * 65)

    print(
        f"{'类别':<25}"
        f"{'Train框数':>12}"
        f"{'Val框数':>12}"
        f"{'Test框数':>12}"
    )

    for cls_id, name in enumerate(names):

        train_num = stats[("train", cls_id)]["instances"]
        val_num = stats[("val", cls_id)]["instances"]
        test_num = stats[("test", cls_id)]["instances"]

        print(
            f"{name:<25}"
            f"{train_num:>12}"
            f"{val_num:>12}"
            f"{test_num:>12}"
        )

    with open(
        OUTPUT_DIR / "dataset_audit.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "images",
                "instances",
                "missing_labels",
                "invalid_labels"
            ]
        )

        writer.writeheader()
        writer.writerows(audit_rows)


# ============================================================
# 5. IoU计算
# ============================================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area1 = (
        max(0, box1[2] - box1[0])
        * max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0])
        * max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# 6. YOLO标签转换为像素坐标
# ============================================================

def yolo_to_xyxy(box, width, height):

    _, x, y, w, h = box

    x1 = (x - w / 2) * width
    y1 = (y - h / 2) * height

    x2 = (x + w / 2) * width
    y2 = (y + h / 2) * height

    return [
        x1, y1, x2, y2
    ]


# ============================================================
# 7. 可视化绘制
# ============================================================

def draw_box(image, box, color, text):

    x1, y1, x2, y2 = map(int, box)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    cv2.putText(
        image,
        text,
        (x1, max(20, y1 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )


# ============================================================
# 8. 模型验证集诊断
# ============================================================

def diagnose_model(dataset_root, names):

    val_image_dir = dataset_root / "images" / "val"
    val_label_dir = dataset_root / "labels" / "val"

    if not val_image_dir.exists():
        raise FileNotFoundError(
            f"找不到验证图片目录：{val_image_dir}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"找不到模型：{MODEL_PATH}"
        )

    print("\n" + "=" * 65)
    print("加载 YOLO26s 模型")
    print("=" * 65)

    model = YOLO(str(MODEL_PATH))

    images = sorted([
        p for p in val_image_dir.rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ])

    # 每类统计
    metrics = {
        i: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "low_conf": 0
        }
        for i in range(len(names))
    }

    error_count = defaultdict(int)

    error_rows = []

    for index, image_path in enumerate(images):

        if index % 20 == 0:
            print(
                f"处理进度：{index}/{len(images)}"
            )

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"无法读取图片：{image_path}")
            continue

        height, width = image.shape[:2]

        label_path = (
            val_label_dir
            / image_path.relative_to(val_image_dir).with_suffix(".txt")
        )

        raw_gt, _ = read_label(label_path)

        gt_boxes = []

        for item in raw_gt:

            if item[0] >= len(names):
                continue

            gt_boxes.append({
                "cls": item[0],
                "box": yolo_to_xyxy(
                    item, width, height
                )
            })

        # 低阈值推理，保留低置信度候选
        result = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=LOW_CONF_THRESHOLD,
            iou=0.7,
            device=DEVICE,
            verbose=False,
            save=False
        )[0]

        pred_boxes = []

        if result.boxes is not None:

            for box in result.boxes:

                cls_id = int(box.cls.item())
                confidence = float(box.conf.item())

                if cls_id >= len(names):
                    continue

                xyxy = box.xyxy[0].cpu().numpy().tolist()

                pred_boxes.append({
                    "cls": cls_id,
                    "conf": confidence,
                    "box": xyxy
                })

        # 按置信度排序
        pred_boxes.sort(
            key=lambda x: x["conf"],
            reverse=True
        )

        # 只对正式统计阈值以上的预测计算 TP / FP
        active_preds = [
            p for p in pred_boxes
            if p["conf"] >= CONF_THRESHOLD
        ]

        matched_gt = set()
        matched_pred = set()

        # 同类别匹配，IoU达到阈值视为匹配
        candidates = []

        for pi, pred in enumerate(active_preds):

            for gi, gt in enumerate(gt_boxes):

                if pred["cls"] != gt["cls"]:
                    continue

                iou = calculate_iou(
                    pred["box"],
                    gt["box"]
                )

                if iou >= IOU_THRESHOLD:
                    candidates.append(
                        (iou, pi, gi)
                    )

        candidates.sort(
            key=lambda x: x[0],
            reverse=True
        )

        for iou, pi, gi in candidates:

            if pi in matched_pred or gi in matched_gt:
                continue

            matched_pred.add(pi)
            matched_gt.add(gi)

            cls_id = active_preds[pi]["cls"]

            metrics[cls_id]["tp"] += 1

        # 统计误检
        for pi, pred in enumerate(active_preds):

            if pi in matched_pred:
                continue

            cls_id = pred["cls"]

            metrics[cls_id]["fp"] += 1

            error_count[cls_id] += 1

            error_rows.append({
                "image": image_path.name,
                "type": "FP",
                "class": names[cls_id],
                "confidence": round(pred["conf"], 4)
            })

        # 统计漏检
        for gi, gt in enumerate(gt_boxes):

            if gi in matched_gt:
                continue

            cls_id = gt["cls"]

            metrics[cls_id]["fn"] += 1

            error_count[cls_id] += 1

            error_rows.append({
                "image": image_path.name,
                "type": "FN",
                "class": names[cls_id],
                "confidence": ""
            })

        # 低置信度预测统计
        for pred in pred_boxes:

            if pred["conf"] < CONF_THRESHOLD:
                metrics[pred["cls"]]["low_conf"] += 1

        # 只保存有错误的图片，限制每类数量
        bad_classes = set()

        for pi, pred in enumerate(active_preds):

            if pi not in matched_pred:
                bad_classes.add(pred["cls"])

        for gi, gt in enumerate(gt_boxes):

            if gi not in matched_gt:
                bad_classes.add(gt["cls"])

        allowed = any(
            error_count[c] <= MAX_IMAGES_PER_CLASS
            for c in bad_classes
        )

        if bad_classes and allowed:

            canvas = image.copy()

            # 真实标注框：
            # 绿色 = 已匹配
            # 红色 = 漏检
            for gi, gt in enumerate(gt_boxes):

                color = (
                    (0, 255, 0)
                    if gi in matched_gt
                    else (0, 0, 255)
                )

                text = (
                    "GT " + names[gt["cls"]]
                )

                draw_box(
                    canvas,
                    gt["box"],
                    color,
                    text
                )

            # 预测框：
            # 蓝色 = 匹配成功
            # 橙色 = 误检
            for pi, pred in enumerate(active_preds):

                color = (
                    (255, 0, 0)
                    if pi in matched_pred
                    else (0, 165, 255)
                )

                text = (
                    f"Pred {names[pred['cls']]} "
                    f"{pred['conf']:.2f}"
                )

                draw_box(
                    canvas,
                    pred["box"],
                    color,
                    text
                )

            save_name = (
                f"{index:04d}_{image_path.stem}.jpg"
            )

            cv2.imwrite(
                str(OUTPUT_DIR / "error_images" / save_name),
                canvas
            )

    # ========================================================
    # 9. 生成类别统计报告
    # ========================================================

    summary_rows = []

    print("\n" + "=" * 85)
    print("验证集模型诊断结果")
    print("=" * 85)

    print(
        f"{'类别':<25}"
        f"{'TP':>8}"
        f"{'FP':>8}"
        f"{'FN':>8}"
        f"{'P':>12}"
        f"{'R':>12}"
    )

    for cls_id, name in enumerate(names):

        item = metrics[cls_id]

        tp = item["tp"]
        fp = item["fp"]
        fn = item["fn"]

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0
        )

        print(
            f"{name:<25}"
            f"{tp:>8}"
            f"{fp:>8}"
            f"{fn:>8}"
            f"{precision:>11.2%}"
            f"{recall:>11.2%}"
        )

        summary_rows.append({
            "class": name,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision_at_threshold": round(precision, 4),
            "recall_at_threshold": round(recall, 4),
            "low_conf_predictions": item["low_conf"]
        })

    with open(
        OUTPUT_DIR / "model_diagnosis.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class",
                "TP",
                "FP",
                "FN",
                "precision_at_threshold",
                "recall_at_threshold",
                "low_conf_predictions"
            ]
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    with open(
        OUTPUT_DIR / "error_details.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "type",
                "class",
                "confidence"
            ]
        )

        writer.writeheader()
        writer.writerows(error_rows)

    print("\n诊断完成！")
    print(f"结果目录：{OUTPUT_DIR}")


# ============================================================
# 10. 主程序
# ============================================================

def main():

    print("=" * 65)
    print("PCB-Vision YOLO26s 诊断程序")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise RuntimeError("没有检测到CUDA GPU")

    print(f"GPU：{torch.cuda.get_device_name(0)}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT_DIR / "error_images").mkdir(
        parents=True,
        exist_ok=True
    )

    dataset_root, names = load_config()

    print(f"数据集：{dataset_root}")
    print(f"模型：{MODEL_PATH}")
    print(f"类别数量：{len(names)}")

    audit_dataset(
        dataset_root,
        names
    )

    diagnose_model(
        dataset_root,
        names
    )

    print("\n所有诊断任务完成！")


if __name__ == "__main__":
    main()
