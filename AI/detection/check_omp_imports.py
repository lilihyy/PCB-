
import subprocess
import sys
import os

modules = [
    "numpy",
    "cv2",
    "torch",
    "matplotlib",
    "scipy",
    "sklearn",
    "pandas",
    "ultralytics",
]

tests = []

# 单独导入
for module in modules:
    tests.append([module])

# 测试 PyTorch 与其他库的导入顺序
for module in modules:
    if module != "torch":
        tests.append(["torch", module])
        tests.append([module, "torch"])


print("=" * 65)
print("PCB-Vision OpenMP 导入顺序诊断")
print("=" * 65)

env = os.environ.copy()
env["PYTHONIOENCODING"] = "utf-8"

for test in tests:

    code = f"""
import importlib
import os
import psutil

modules = {test!r}

for name in modules:
    print("IMPORT:", name, flush=True)
    importlib.import_module(name)

process = psutil.Process(os.getpid())

for item in process.memory_maps():
    path = item.path
    if path and "libiomp" in path.lower():
        print("OPENMP_DLL:", path, flush=True)
"""

    print("\n" + "-" * 65)
    print("测试组合:", " -> ".join(test))

    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=60
        )

        if result.returncode == 0:
            print("结果: 正常")
        else:
            print("结果: 异常")
            print("退出代码:", result.returncode)

        if result.stdout:
            print("标准输出:")
            print(result.stdout.strip())

        if result.stderr:
            print("错误输出:")
            print(result.stderr[-2000:])

    except subprocess.TimeoutExpired:
        print("结果: 超时，导入耗时超过 60 秒")

    except Exception as e:
        print("诊断脚本异常:", repr(e))

print("\n" + "=" * 65)
print("全部测试完成")
print("=" * 65)
