
from pathlib import Path
from collections import Counter
import random
import shutil
import yaml
import csv

# ============================================================
# PCB-Vision 数据集重新划分工具
# Version: 1.0
# Train: 80%
# Val:   10%
# Test:  10%
# ============================================================

# 原始数据集
ROOT = Path(
    str(Path(__file__).resolve().parents[2] / "datasets" / "raw" / "bare_board")
)

# 新数据集输出位置
OUTPUT = Path(
    str(Path(__file__).resolve().parents[2] / "datasets" / "processed" / "pcb_balanced_v1")
)

# 数据集比例
RATIOS = {
    "train": 0.8,
    "val": 0.1,
    "test": 0.1
}

# 随机种子，保证每次划分结果一致
SEED = 42

# 9个缺陷类别
CLASS_NAMES = [
    "insufficient_solder",
    "excess_solder",
    "solder_bridge",
    "solder_void",
    "missing_component",
    "shifted_component",
    "burn",
    "physical_damage",
    "oxidation"
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

# 正式执行复制
EXECUTE_COPY = True


# ============================================================
# 1. 读取原始数据集
# ============================================================

def read_dataset():

    samples = []
    errors = []

    source_splits = [
        "train",
        "vaild",
        "test"
    ]

    print("\n开始扫描原始数据集...")

    for split in source_splits:

        image_dir = ROOT / split / "images"
        label_dir = ROOT / split / "labels"

        if not image_dir.exists():
            raise FileNotFoundError(
                f"图片目录不存在：{image_dir}"
            )

        if not label_dir.exists():
            raise FileNotFoundError(
                f"标签目录不存在：{label_dir}"
            )

        image_files = sorted([
            p for p in image_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ])

        print(f"{split}: {len(image_files)} 张图片")

        for image_path in image_files:

            label_path = (
                label_dir /
                (image_path.stem + ".txt")
            )

            if not label_path.exists():

                errors.append(
                    f"缺少标签：{image_path}"
                )

                continue

            classes = set()

            try:

                with open(
                    label_path,
                    "r",
                    encoding="utf-8"
                ) as f:

                    for line_no, line in enumerate(f, 1):

                        parts = line.strip().split()

                        if not parts:
                            continue

                        class_id = int(float(parts[0]))

                        if not 0 <= class_id < len(CLASS_NAMES):

                            errors.append(
                                f"类别ID越界："
                                f"{label_path}:{line_no}"
                            )

                            continue

                        classes.add(class_id)

            except Exception as e:

                errors.append(
                    f"读取标签失败：{label_path}，原因：{e}"
                )

                continue

            samples.append({

                "image": image_path,
                "label": label_path,
                "source_split": split,
                "classes": classes

            })

    if errors:

        print("\n发现数据异常：")

        for error in errors[:30]:
            print(error)

        raise RuntimeError(
            f"共发现 {len(errors)} 个异常，停止执行。"
        )

    if not samples:
        raise RuntimeError("没有读取到有效图片。")

    print(
        f"\n数据扫描完成，共 {len(samples)} 张图片。"
    )

    return samples


# ============================================================
# 2. 多标签分层划分
# ============================================================

def stratified_split(samples):

    rng = random.Random(SEED)

    split_names = list(RATIOS.keys())

    total = len(samples)

    # 每个集合目标图片数量
    targets = {
        name: total * RATIOS[name]
        for name in split_names
    }

    # 每个类别出现于多少张图片
    class_totals = Counter()

    for sample in samples:

        for class_id in sample["classes"]:
            class_totals[class_id] += 1

    # 每个集合的类别目标图片数量
    class_targets = {

        name: {
            class_id:
                class_totals[class_id] * RATIOS[name]

            for class_id in range(len(CLASS_NAMES))
        }

        for name in split_names
    }

    # 随机打乱，优先分配稀有类别图片
    indices = list(range(total))

    rng.shuffle(indices)

    indices.sort(

        key=lambda i: sum(

            1.0 / max(
                class_totals[c],
                1
            )

            for c in samples[i]["classes"]

        ),

        reverse=True

    )

    assignments = {
        name: [] for name in split_names
    }

    current_classes = {
        name: Counter() for name in split_names
    }

    print("\n正在执行多标签分层划分...")

    for index in indices:

        sample = samples[index]

        candidates = []

        for name in split_names:

            size_deficit = (

                targets[name] -
                len(assignments[name])

            ) / max(targets[name], 1)

            class_deficit = 0.0

            for class_id in sample["classes"]:

                target = class_targets[name][class_id]

                current = current_classes[name][class_id]

                class_deficit += (

                    target - current

                ) / max(target, 1)

            score = (
                class_deficit * 2.0 +
                size_deficit
            )

            candidates.append((score, name))

        best_score = max(
            score for score, _ in candidates
        )

        best_names = [

            name

            for score, name in candidates

            if abs(score - best_score) < 1e-9

        ]

        chosen = rng.choice(best_names)

        assignments[chosen].append(index)

        for class_id in sample["classes"]:

            current_classes[chosen][class_id] += 1

    return assignments


# ============================================================
# 3. 统计数据集分布
# ============================================================

def calculate_statistics(samples, assignments):

    statistics = {}

    print("\n" + "=" * 65)
    print("数据集划分统计")
    print("=" * 65)

    for split, indices in assignments.items():

        counts = Counter()

        for index in indices:

            for class_id in samples[index]["classes"]:
                counts[class_id] += 1

        statistics[split] = counts

        print(f"\n{split.upper()}")
        print(f"图片数量：{len(indices)}")

        for class_id, class_name in enumerate(CLASS_NAMES):

            print(
                f"{class_id:2d} | "
                f"{class_name:22s} | "
                f"{counts[class_id]}"
            )

    return statistics


# ============================================================
# 4. 复制图片和标签
# ============================================================

def copy_dataset(samples, assignments):

    if OUTPUT.exists():

        raise FileExistsError(
            f"\n输出目录已经存在：\n{OUTPUT}\n"
            "为防止覆盖数据，程序已经停止。\n"
            "请更换 OUTPUT 路径或先检查已有数据。"
        )

    print("\n开始复制数据集...")

    for split, indices in assignments.items():

        image_out = (
            OUTPUT / "images" / split
        )

        label_out = (
            OUTPUT / "labels" / split
        )

        image_out.mkdir(
            parents=True,
            exist_ok=True
        )

        label_out.mkdir(
            parents=True,
            exist_ok=True
        )

        for index in indices:

            sample = samples[index]

            # 使用原始集合名称作为文件名前缀
            filename = (
                f"{sample['source_split']}_"
                f"{sample['image'].name}"
            )

            label_filename = (
                Path(filename).stem + ".txt"
            )

            shutil.copy2(

                sample["image"],

                image_out / filename

            )

            shutil.copy2(

                sample["label"],

                label_out / label_filename

            )

        print(
            f"{split.upper()} 复制完成："
            f"{len(indices)} 张图片"
        )


# ============================================================
# 5. 生成 data.yaml
# ============================================================

def create_yaml():

    data_config = {

        "path": OUTPUT.as_posix(),

        "train": "images/train",

        "val": "images/val",

        "test": "images/test",

        "nc": len(CLASS_NAMES),

        "names": {
            i: name
            for i, name in enumerate(CLASS_NAMES)
        }

    }

    yaml_path = OUTPUT / "data.yaml"

    with open(
        yaml_path,
        "w",
        encoding="utf-8"
    ) as f:

        yaml.safe_dump(

            data_config,

            f,

            allow_unicode=True,

            sort_keys=False

        )

    print(f"\ndata.yaml 已生成：{yaml_path}")


# ============================================================
# 6. 生成类别统计 CSV
# ============================================================

def create_report(samples, assignments, statistics):

    report_path = OUTPUT / "class_distribution.csv"

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "class_id",
            "class_name",
            "train_images",
            "val_images",
            "test_images"
        ])

        for class_id, class_name in enumerate(CLASS_NAMES):

            writer.writerow([

                class_id,

                class_name,

                statistics["train"][class_id],

                statistics["val"][class_id],

                statistics["test"][class_id]

            ])

    print(
        f"类别统计报告已生成：{report_path}"
    )


# ============================================================
# 7. 主程序
# ============================================================

def main():

    print("=" * 65)
    print("PCB-Vision 数据集重新划分工具")
    print("=" * 65)

    print(f"\n原始目录：{ROOT}")
    print(f"输出目录：{OUTPUT}")

    if not EXECUTE_COPY:
        print("\n当前为预览模式。")
        return

    # 读取数据
    samples = read_dataset()

    # 划分数据
    assignments = stratified_split(samples)

    # 统计分布
    statistics = calculate_statistics(
        samples,
        assignments
    )

    # 正式复制
    copy_dataset(
        samples,
        assignments
    )

    # 生成配置文件
    create_yaml()

    # 生成统计报告
    create_report(
        samples,
        assignments,
        statistics
    )

    print("\n" + "=" * 65)
    print("数据集重新划分完成！")
    print("=" * 65)

    print(f"\n新数据集位置：{OUTPUT}")

    print("\n下一步：")
    print("1. 检查新数据集图片和标签")
    print("2. 检查 data.yaml")
    print("3. 使用新数据集训练 YOLO26")
    print("4. 使用独立 Test 集评估模型")


if __name__ == "__main__":

    main()
