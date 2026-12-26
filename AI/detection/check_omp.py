
import os
import sys
import subprocess
from pathlib import Path

print("=" * 60)
print("PCB-Vision OpenMP 环境诊断")
print("=" * 60)

print("\n【1】Python 环境")
print(sys.executable)
print(sys.version)

print("\n【2】导入相关库")

try:
    import numpy
    print("NumPy:", numpy.__version__)
except Exception as e:
    print("NumPy 导入失败:", e)

try:
    import cv2
    print("OpenCV:", cv2.__version__)
except Exception as e:
    print("OpenCV 导入失败:", e)

try:
    import torch
    print("PyTorch:", torch.__version__)
except Exception as e:
    print("PyTorch 导入失败:", e)

try:
    import ultralytics
    print("Ultralytics:", ultralytics.__version__)
except Exception as e:
    print("Ultralytics 导入失败:", e)

print("\n【3】检查当前进程加载的 OpenMP DLL")

try:
    import psutil

    process = psutil.Process(os.getpid())

    dll_list = []

    for item in process.memory_maps():
        path = item.path

        if path and "libiomp" in path.lower():
            dll_list.append(path)

    dll_list = sorted(set(dll_list))

    if dll_list:
        for dll in dll_list:
            print("发现:", dll)
    else:
        print("没有发现已加载的 libiomp DLL")

except Exception as e:
    print("DLL 检查失败:", e)

print("\n【4】搜索 Conda 环境中的 OpenMP DLL")

env_path = Path(sys.prefix)

for dll in env_path.rglob("libiomp5md.dll"):
    print("找到:", dll)

print("\n【5】检查完成")
print("=" * 60)
