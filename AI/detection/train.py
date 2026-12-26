
"""
PCB-Vision
YOLO26s PCB电子元器件缺陷检测训练程序

训练数据：
D:/PCB-Vision/datasets/processed/pcb_balanced_v1

模型：
YOLO26s

检测类别：
9类PCB缺陷
"""

import os
import sys
import random
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# 1. 项目路径配置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 预训练模型
MODEL_PATH = PROJECT_ROOT / "weights" / "yolo26s.pt"

# 新划分的数据集配置文件
DATA_YAML = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "pcb_balanced_v1"
    / "data.yaml"
)

# 训练结果保存目录
RUNS_DIR = PROJECT_ROOT / "runs" / "detect"

# 本次训练名称
RUN_NAME = "pcb_vision_v2"


# ============================================================
# 2. 训练参数配置
# ============================================================

EPOCHS = 30

IMAGE_SIZE = 640

BATCH_SIZE = 8

DEVICE = 0

WORKERS = 2

SEED = 42

# 优化器
OPTIMIZER = "AdamW"

# 初始学习率
LEARNING_RATE = 0.001

# 最终学习率比例
LR_FINAL = 0.01

# 权重衰减
WEIGHT_DECAY = 0.0005

# 早停轮数
PATIENCE = 25


# ============================================================
# 3. 随机种子
# ============================================================

def set_seed(seed=42):
    """固定随机种子，提高实验可复现性"""

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 4. 环境检查
# ============================================================

def check_environment():

    print("=" * 65)
    print("PCB-Vision YOLO26s 训练环境检查")
    print("=" * 65)

    print(f"Python版本：{sys.version.split()[0]}")
    print(f"PyTorch版本：{torch.__version__}")
    print(f"CUDA是否可用：{torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "没有检测到可用的CUDA GPU，请检查PyTorch和显卡环境。"
        )

    print(f"GPU型号：{torch.cuda.get_device_name(0)}")

    gpu_memory = (
        torch.cuda.get_device_properties(0).total_memory / 1024**3
    )

    print(f"GPU显存：{gpu_memory:.2f} GB")

    print("-" * 65)

    # 检查模型
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"找不到预训练权重：{MODEL_PATH}"
        )

    # 检查数据配置
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"找不到数据配置文件：{DATA_YAML}"
        )

    print(f"模型权重：{MODEL_PATH}")
    print(f"数据配置：{DATA_YAML}")
    print(f"训练输出：{RUNS_DIR}")

    print("=" * 65)


# ============================================================
# 5. 开始训练
# ============================================================

def train():

    set_seed(SEED)

    check_environment()

    print("\n正在加载YOLO26s模型...")

    model = YOLO(str(MODEL_PATH))

    print("模型加载成功！")

    print("\n" + "=" * 65)
    print("PCB-Vision YOLO26s 开始训练")
    print("=" * 65)

    print(f"训练轮数：{EPOCHS}")
    print(f"图片尺寸：{IMAGE_SIZE}")
    print(f"Batch Size：{BATCH_SIZE}")
    print(f"GPU设备：{DEVICE}")
    print(f"优化器：{OPTIMIZER}")
    print(f"初始学习率：{LEARNING_RATE}")
    print(f"早停轮数：{PATIENCE}")

    print("=" * 65)

    # --------------------------------------------------------
    # 执行训练
    # --------------------------------------------------------

    results = model.train(

        # 数据配置
        data=str(DATA_YAML),

        # 训练参数
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,

        # GPU配置
        device=DEVICE,
        workers=WORKERS,

        # 优化器
        optimizer=OPTIMIZER,
        lr0=LEARNING_RATE,
        lrf=LR_FINAL,
        weight_decay=WEIGHT_DECAY,

        # 学习率策略
        cos_lr=True,

        # 早停
        patience=PATIENCE,

        # 混合精度
        amp=True,

        # 随机种子
        seed=SEED,
        deterministic=True,

        # 数据增强
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,

        degrees=5.0,
        translate=0.1,
        scale=0.3,

        shear=0.0,
        perspective=0.0,

        fliplr=0.5,
        flipud=0.0,

        mosaic=1.0,
        mixup=0.0,
        close_mosaic=10,

        # 损失权重
        box=7.5,
        cls=0.5,
        dfl=1.5,

        # 输出配置
        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=False,

        # 保存配置
        save=True,
        save_period=10,

        # 验证配置
        val=True,

        # 可视化
        plots=True,

        # 日志
        verbose=True,

        # 不使用缓存，降低内存占用
        cache=False,

    )

    # ========================================================
    # 6. 训练完成
    # ========================================================

    save_dir = Path(results.save_dir)

    best_model = save_dir / "weights" / "best.pt"
    last_model = save_dir / "weights" / "last.pt"

    print("\n" + "=" * 65)
    print("PCB-Vision 模型训练完成！")
    print("=" * 65)

    print(f"训练结果目录：{save_dir}")

    print(f"\n最佳模型：{best_model}")
    print(f"最后模型：{last_model}")

    if best_model.exists():

        print("\n最佳模型已成功保存。")

    else:

        print("\n警告：没有找到best.pt，请检查训练日志。")

    print("\n训练结果包含：")
    print("1. best.pt       最佳模型")
    print("2. last.pt       最后一轮模型")
    print("3. results.csv   每轮训练指标")
    print("4. results.png   训练曲线")
    print("5. confusion_matrix.png  混淆矩阵")
    print("6. PR_curve.png  PR曲线")

    print("=" * 65)


# ============================================================
# 7. 程序入口
# ============================================================

if __name__ == "__main__":

    try:

        train()

    except KeyboardInterrupt:

        print("\n训练被用户手动中断。")

    except Exception as e:

        print("\n训练发生错误：")
        print(str(e))

        raise
