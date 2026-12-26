
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2] / "datasets" / "raw" / "bare_board"

SPLITS = {
    "train": ROOT / "train" / "labels",
    "val": ROOT / "vaild" / "labels",
    "test": ROOT / "test" / "labels",
}

CLASS_NAMES = [
    "insufficient_solder",
    "excess_solder",
    "solder_bridge",
    "solder_void",
    "missing_component",
    "shifted_component",
    "burn",
    "physical_damage",
    "oxidation",
]

for split, label_dir in SPLITS.items():
    print(f"\n{'=' * 55}")
    print(f"{split.upper()} 数据集")
    print(f"标签目录：{label_dir}")

    if not label_dir.exists():
        print("目录不存在，跳过")
        continue

    counts = Counter()
    invalid = []

    files = list(label_dir.glob("*.txt"))

    for file in files:
        for line_no, line in enumerate(
            file.read_text(encoding="utf-8").splitlines(), 1
        ):
            parts = line.strip().split()

            if not parts:
                continue

            try:
                class_id = int(float(parts[0]))
            except ValueError:
                invalid.append((file.name, line_no, line))
                continue

            counts[class_id] += 1

    print(f"标签文件数：{len(files)}")
    print("\n各类别实例数量：")

    for class_id, name in enumerate(CLASS_NAMES):
        print(f"{class_id:2d} | {name:22s} | {counts[class_id]}")

    unknown = {
        k: v for k, v in counts.items()
        if k < 0 or k >= len(CLASS_NAMES)
    }

    print("\n异常类别 ID：", unknown)
    print("格式异常标签行数：", len(invalid))
