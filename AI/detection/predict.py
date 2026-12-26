
# -*- coding: utf-8 -*-
"""
PCB-Vision | YOLO26 PCB 图片缺陷预测

模型：weights/pcb_best.pt
输入：datasets/test_images
输出：runs/predict
"""

from pathlib import Path
import traceback

import cv2
import torch
from ultralytics import YOLO


# ======================== 路径配置 ========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "weights" / "pcb_best.pt"

INPUT_DIR = PROJECT_ROOT / "datasets" / "test_images"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "predict"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

CONF = 0.25
IOU = 0.45
IMGSZ = 640


# ======================== 图片保存函数 ========================

def save_image(image, save_path):
    """兼容 Windows 中文路径保存图片。"""

    save_path.parent.mkdir(parents=True, exist_ok=True)

    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    if not success:
        raise RuntimeError("OpenCV 图片编码失败")

    encoded.tofile(str(save_path))

    if not save_path.exists():
        raise RuntimeError("保存后文件不存在")

    if save_path.stat().st_size == 0:
        raise RuntimeError("保存后的图片大小为 0")

    return save_path.stat().st_size


# ======================== 主程序 ========================

def main():

    print("=" * 65, flush=True)
    print("PCB-Vision | PCB 电子元器件缺陷检测", flush=True)
    print("=" * 65, flush=True)

    print(f"模型路径：{MODEL_PATH}", flush=True)
    print(f"输入目录：{INPUT_DIR}", flush=True)
    print(f"输出目录：{OUTPUT_DIR}", flush=True)

    # 1. 检查模型
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"找不到模型权重：{MODEL_PATH}"
        )

    # 2. 检查输入目录
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 3. 检查输入图片
    image_files = sorted(
        [
            p for p in INPUT_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )

    print(f"\n找到图片数量：{len(image_files)}", flush=True)

    if not image_files:
        print("\n没有找到待检测图片！", flush=True)
        print(f"请将图片放入：{INPUT_DIR}", flush=True)
        return

    # 4. 选择设备
    device = 0 if torch.cuda.is_available() else "cpu"

    if device == 0:
        print(f"使用 GPU：{torch.cuda.get_device_name(0)}", flush=True)
    else:
        print("使用 CPU 进行预测", flush=True)

    # 5. 加载模型
    print("\n正在加载 YOLO26 模型...", flush=True)
    model = YOLO(str(MODEL_PATH))
    print("模型加载成功！", flush=True)

    # 6. 逐张预测并保存
    success_count = 0
    fail_count = 0

    for index, image_path in enumerate(image_files, start=1):

        print("\n" + "-" * 65, flush=True)
        print(
            f"[{index}/{len(image_files)}] 正在检测：{image_path.name}",
            flush=True
        )

        try:
            results = model.predict(
                source=str(image_path),
                conf=CONF,
                iou=IOU,
                imgsz=IMGSZ,
                device=device,
                verbose=False,
                save=False
            )

            if not results:
                raise RuntimeError("模型没有返回预测结果")

            result = results[0]

            # 获取画好检测框的图片
            plotted_image = result.plot()

            # 输出文件名
            output_name = (
                f"{index:04d}_{image_path.stem}_pred.jpg"
            )

            output_path = OUTPUT_DIR / output_name

            # 保存图片
            file_size = save_image(
                plotted_image,
                output_path
            )

            success_count += 1

            print(f"[保存成功] {output_path}", flush=True)
            print(
                f"图片大小：{file_size / 1024:.2f} KB",
                flush=True
            )

            # 打印检测目标数量
            if result.boxes is not None:
                detection_count = len(result.boxes)
            else:
                detection_count = 0

            print(
                f"检测到目标数量：{detection_count}",
                flush=True
            )

        except Exception as error:
            fail_count += 1
            print(f"[检测失败] {image_path.name}", flush=True)
            print(f"错误原因：{error}", flush=True)
            traceback.print_exc()

    # 7. 汇总
    saved_files = [
        p for p in OUTPUT_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and p.name.endswith("_pred.jpg")
    ]

    print("\n" + "=" * 65, flush=True)
    print("PCB-Vision 图片预测完成", flush=True)
    print("=" * 65, flush=True)

    print(f"输入图片数量：{len(image_files)}", flush=True)
    print(f"预测成功数量：{success_count}", flush=True)
    print(f"预测失败数量：{fail_count}", flush=True)
    print(f"输出目录图片数量：{len(saved_files)}", flush=True)
    print(f"结果保存位置：{OUTPUT_DIR}", flush=True)

    if saved_files:
        print("\n已保存的预测图片：", flush=True)
        for path in saved_files:
            print(f"  {path}", flush=True)

    print("\n程序运行结束。", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n程序发生致命错误：", flush=True)
        traceback.print_exc()

    input("\n按回车键退出...")
