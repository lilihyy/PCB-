
import os
import sys
import traceback
from pathlib import Path

print("=" * 65)
print("PCB-Vision OpenMP 运行阶段诊断")
print("=" * 65)

def show_dlls():
    import psutil

    process = psutil.Process(os.getpid())
    dlls = set()

    for item in process.memory_maps():
        path = item.path

        if path and "libiomp" in path.lower():
            dlls.add(path)

    for dll in sorted(dlls):
        print("已加载:", dll)


def test(name, func):
    print("\n" + "-" * 65)
    print("测试:", name)

    try:
        func()
        print("结果: 正常")
        show_dlls()

    except Exception:
        print("结果: 异常")
        traceback.print_exc()


# 1. NumPy 数值计算
def test_numpy():
    import numpy as np

    a = np.random.rand(1000, 1000)
    b = np.random.rand(1000, 1000)

    c = np.dot(a, b)
    print("NumPy 矩阵计算完成:", c.shape)


# 2. PyTorch GPU 计算
def test_torch():
    import torch

    print("CUDA 可用:", torch.cuda.is_available())

    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")

    c = torch.matmul(a, b)

    torch.cuda.synchronize()

    print("GPU 矩阵计算完成:", c.shape)


# 3. OpenCV 读取真实训练图片
def test_opencv():
    import cv2

    root = Path(
        str(Path(__file__).resolve().parents[2] / "datasets" / "raw" / "bare_board" / "train" / "images")
    )

    images = list(root.glob("*"))

    if not images:
        raise FileNotFoundError("训练图片目录为空")

    image = cv2.imread(str(images[0]))

    if image is None:
        raise RuntimeError("OpenCV 图片读取失败")

    print("图片路径:", images[0])
    print("图片尺寸:", image.shape)


# 4. Matplotlib 绘图
def test_matplotlib():
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.random.rand(1000)

    plt.figure()
    plt.plot(x)
    plt.savefig(
        str(Path(__file__).resolve().parents[2] / "runs" / "detect" / "omp_test.png")
    )
    plt.close()

    print("Matplotlib 绘图完成")


# 5. PyTorch + NumPy + OpenCV 联合操作
def test_combined():
    import torch
    import numpy as np
    import cv2

    image = np.random.randint(
        0, 255, (640, 640, 3), dtype=np.uint8
    )

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    tensor = torch.from_numpy(image).float().cuda()

    result = tensor.mean()

    torch.cuda.synchronize()

    print("联合计算完成:", result.item())


test("NumPy 矩阵计算", test_numpy)
test("PyTorch GPU 计算", test_torch)
test("OpenCV 真实图片读取", test_opencv)
test("Matplotlib 绘图", test_matplotlib)
test("PyTorch + NumPy + OpenCV 联合操作", test_combined)

print("\n" + "=" * 65)
print("诊断结束")
print("=" * 65)
