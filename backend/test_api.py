
import requests
from pathlib import Path

BASE_URL = "http://127.0.0.1:5000"

# PCB 测试图片目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]\nIMAGE_DIR = PROJECT_ROOT / "datasets" / "test_images"

# 支持的图片格式
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}


def main():
    if not IMAGE_DIR.exists():
        print(f"图片目录不存在：{IMAGE_DIR}")
        return

    # 自动查找图片
    images = [
        p for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not images:
        print(f"文件夹中没有找到图片：{IMAGE_DIR}")
        return

    print(f"找到 {len(images)} 张图片")

    # 先测试第一张
    image_path = images[0]

    print(f"本次测试图片：{image_path.name}")
    print("开始调用 YOLO26 检测...")

    try:
        with image_path.open("rb") as image:
            response = requests.post(
                f"{BASE_URL}/api/detection/predict",
                files={
                    "image": (
                        image_path.name,
                        image,
                        "application/octet-stream"
                    )
                },
                data={
                    "conf": 0.25,
                    "iou": 0.45,
                    "imgsz": 640
                },
                timeout=180
            )

        print("\nHTTP 状态码：", response.status_code)
        print("服务器返回：", response.text)

        if response.status_code != 200:
            return

        result = response.json()["data"]

        print("\n========== 检测成功 ==========")
        print("检测编号：", result["id"])
        print("图片名称：", result["filename"])
        print("缺陷数量：", result["total_defects"])
        print("推理耗时：", result["inference_ms"], "ms")
        print("检测设备：", result["device"])
        print("结果图片：", result["result_image_url"])

        print("\n缺陷明细：")
        for item in result["detections"]:
            print(item)

        result_path = PROJECT_ROOT / "backend" / "results"
        print("\n结果保存目录：", result_path)

    except requests.exceptions.ConnectionError:
        print("连接失败，请先启动 Flask 后端。")
    except requests.exceptions.Timeout:
        print("请求超时，请检查 YOLO26 推理情况。")
    except Exception as e:
        print("测试异常：", repr(e))


if __name__ == "__main__":
    main()
