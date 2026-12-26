
import numpy as np
import torch
import cv2
from threadpoolctl import threadpool_info

print("=" * 60)
print("NumPy、PyTorch、OpenCV 线程库诊断")
print("=" * 60)

print("\nNumPy 版本:", np.__version__)
print("PyTorch 版本:", torch.__version__)
print("OpenCV 版本:", cv2.__version__)

# 触发数值计算
a = np.random.rand(1000, 1000)
b = np.random.rand(1000, 1000)
c = a @ b

# 触发 PyTorch 计算
x = torch.randn(1000, 1000, device="cuda")
y = x @ x
torch.cuda.synchronize()

print("\n线程池信息：")

for item in threadpool_info():
    print("-" * 60)
    for key, value in item.items():
        print(f"{key}: {value}")

print("\n诊断结束")
