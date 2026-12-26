# -*- coding: utf-8 -*-
"""
PCB-Vision：YOLO26s 全新训练脚本（不使用任何之前训练保存的模型）

训练起点：
    D:\\PCB-Vision\\weights\\yolo26s.pt

数据集：
    D:\\PCB-Vision\\datasets\\processed\\pcb_group_split_v2\\data.yaml

说明：
1. 每次都从原始预训练权重 yolo26s.pt 开始训练。
2. 不读取旧实验的 best.pt / last.pt。
3. 不启用 resume，不接续之前的训练。
4. 新实验保存到独立目录，不覆盖旧实验。
5. 训练完成后使用本次训练产生的 best.pt，在 test 集评估一次。
"""

from pathlib import Path
import json
import sys
import traceback
from datetime import datetime

import torch
from ultralytics import YOLO


# ============================================================
# 1. 路径配置
# ============================================================

# 当前脚本位于：D:\\PCB-Vision\\AI\\detection\\
PROJECT_ROOT = Path(__file__).resolve().parents[2]

WEIGHTS_PATH = PROJECT_ROOT / "weights" / "yolo26s.pt"
DATA_YAML = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "pcb_group_split_v2"
    / "data.yaml"
)

RUNS_DIR = PROJECT_ROOT / "runs" / "detect"
EXPERIMENT_NAME = "pcb_vision_v2_fresh"


# ============================================================
# 2. 训练参数
# ============================================================

TRAIN_ARGS = {
    "data": str(DATA_YAML),
    "epochs":40 ,
    "imgsz": 640,
    "batch": 8,
    "device": 0,
    "workers": 2,

    "optimizer": "AdamW",
    "lr0": 0.0001,
    "lrf": 0.01,
    "weight_decay": 0.0005,
    "cos_lr": True,

    "patience": 25,
    "amp": True,
    "seed": 42,
    "deterministic": True,

    "project": str(RUNS_DIR),
    "name": EXPERIMENT_NAME,
    "exist_ok": False,

    "save": True,
    "save_period": 10,
    "val": True,
    "plots": True,
    "verbose": True,

    # 不恢复旧训练；每次都从 yolo26s.pt 重新开始
    "resume": False,

    # 常规增强参数
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 5.0,
    "translate": 0.1,
    "scale": 0.5,
    "fliplr": 0.5,
    "flipud": 0.0,
    "mosaic": 1.0,
    "close_mosaic": 10,
}


def check_environment():
    print("=" * 68)
    print("PCB-Vision | YOLO26s 全新训练")
    print("=" * 68)
    print(f"项目根目录：{PROJECT_ROOT}")
    print(f"预训练权重：{WEIGHTS_PATH}")
    print(f"数据配置：  {DATA_YAML}")
    print(f"实验输出：  {RUNS_DIR}")
    print()

    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(
            f"找不到原始预训练权重：{WEIGHTS_PATH}\n"
            "请确认 yolo26s.pt 位于 D:\\PCB-Vision\\weights\\ 目录。"
        )

    if not DATA_YAML.is_file():
        raise FileNotFoundError(
            f"找不到数据集配置：{DATA_YAML}\n"
            "请确认 pcb_group_split_v2\\data.yaml 存在。"
        )

    print(f"Python 版本：{sys.version.split()[0]}")
    print(f"PyTorch 版本：{torch.__version__}")
    print(f"CUDA 是否可用：{torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "当前环境未检测到 CUDA。请检查 PyTorch CUDA 版本和 NVIDIA 驱动。"
        )

    print(f"GPU：{torch.cuda.get_device_name(0)}")
    print(f"GPU 显存：{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print()


def main():
    check_environment()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    # 关键：只加载官方/原始预训练权重，绝不加载以前训练得到的 best.pt 或 last.pt
    print("[1/4] 加载原始预训练权重，不加载旧训练模型……")
    model = YOLO(str(WEIGHTS_PATH))

    print("[2/4] 开始全新训练……")
    print("训练不会 resume，也不会读取以前实验的 best.pt / last.pt。")
    print()

    train_results = model.train(**TRAIN_ARGS)

    # 从本次训练结果目录中定位 best.pt
    save_dir = Path(train_results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"

    # 保存本次实验配置，便于复现
    experiment_info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "initial_weights": str(WEIGHTS_PATH),
        "dataset_yaml": str(DATA_YAML),
        "resume": False,
        "training_args": TRAIN_ARGS,
        "save_dir": str(save_dir),
        "best_weights": str(best_weights),
        "last_weights": str(last_weights),
    }

    info_path = save_dir / "experiment_config.json"
    with info_path.open("w", encoding="utf-8") as f:
        json.dump(experiment_info, f, ensure_ascii=False, indent=4)

    print()
    print("[3/4] 训练结束，检查本次训练权重……")

    if not best_weights.is_file():
        raise FileNotFoundError(
            f"本次训练未找到 best.pt：{best_weights}\n"
            "请检查训练日志和实验输出目录。"
        )

    print(f"本次最佳权重：{best_weights}")
    if last_weights.is_file():
        print(f"本次最后权重：{last_weights}")

    # 只加载本次训练刚刚生成的 best.pt，进行独立 test 评估
    print()
    print("[4/4] 使用本次 best.pt 在 Test 集评估一次……")
    best_model = YOLO(str(best_weights))
    test_metrics = best_model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        plots=True,
        project=str(save_dir),
        name="test_evaluation",
        exist_ok=True,
        verbose=True,
    )

    # 保存关键指标
    metrics_summary = {}
    results_dict = getattr(test_metrics, "results_dict", {})
    if isinstance(results_dict, dict):
        for key, value in results_dict.items():
            try:
                metrics_summary[key] = float(value)
            except (TypeError, ValueError):
                metrics_summary[key] = str(value)

    metrics_path = save_dir / "test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, ensure_ascii=False, indent=4)

    print()
    print("=" * 68)
    print("PCB-Vision YOLO26s 全新训练完成")
    print("=" * 68)
    print(f"实验目录：{save_dir}")
    print(f"最佳权重：{best_weights}")
    print(f"测试指标：{metrics_path}")
    print()
    print("注意：本次训练从 yolo26s.pt 开始，没有使用任何之前训练保存的模型。")
    print("Test 集已用于本次最终评估；后续调参请使用 Val 集，不要反复使用 Test 集。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print()
        print("[错误] 训练流程异常终止：")
        print(exc)
        traceback.print_exc()
        raise
