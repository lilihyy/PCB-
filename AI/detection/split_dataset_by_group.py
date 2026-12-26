# -*- coding: utf-8 -*-
"""
PCB-Vision：按疑似原始 PCB 图片组重新划分数据集

输入：
D:\\PCB-Vision\\datasets\\processed\\pcb_balanced_v1

输出：
D:\\PCB-Vision\\datasets\\processed\\pcb_group_split_v2

功能：
1. 自动定位 PCB-Vision 项目根目录
2. 扫描 images/train、images/val、images/test
3. 根据文件名识别数据来源及疑似原始图片 group_id
4. 同一 group_key 的图片整体分配到同一个集合
5. 尽量平衡总图片数、来源图片数、九类缺陷图片数
6. 复制图片和标签，不修改输入数据
7. 输出 CSV 统计报告及跨集合 group 检查结果

重要说明：
- 分组依据是文件名规则，不是图像内容相似度。
- 如果原图被改名、重新编码或命名格式不符合规则，仍可能漏检。
- 80/10/10 是优化目标，不保证精确达到；同一组不可拆分优先。
- 输出目录已存在时脚本会停止，绝不覆盖。
"""

import re
import shutil
import random
from pathlib import Path
from collections import Counter

import yaml
import numpy as np
import pandas as pd


# ============================================================
# 1. 路径配置：根据脚本所在位置自动寻找项目根目录
# ============================================================

def find_project_root():
    """
    推荐脚本位置：
    D:\\PCB-Vision\\AI\\detection\\split_dataset_by_group.py

    从当前脚本向上查找包含 datasets 目录的 PCB-Vision 根目录。
    """
    script_path = Path(__file__).resolve()

    for parent in script_path.parents:
        candidate = parent / "datasets" / "processed" / "pcb_balanced_v1"
        if candidate.exists():
            return parent

    # 如果输入目录暂时不存在，仍按脚本位置推断：
    # ...\\PCB-Vision\\AI\\detection\\script.py
    # parents[0] = AI
    # parents[1] = PCB-Vision
    if len(script_path.parents) >= 2:
        candidate = script_path.parents[1]
        if candidate.name.lower() == "pcb-vision":
            return candidate

    # 最后使用项目约定的绝对路径
    fallback = script_path.parents[2]
    return fallback


PROJECT_ROOT = find_project_root()

SOURCE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "pcb_balanced_v1"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "pcb_group_split_v2"
)

DATA_YAML = SOURCE_DIR / "data.yaml"

SPLITS = ["train", "val", "test"]
RATIOS = {"train": 0.80, "val": 0.10, "test": 0.10}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

KNOWN_SOURCES = [
    "cv_solder_splash",
    "neazu_solder",
    "numeric123",
    "sssssc_assembly",
    "vattipalli",
    "zurab_bga",
]

SEED = 42

# False：正常执行复制
# True：只生成 CSV 划分计划，不复制图片和标签
DRY_RUN = False


# ============================================================
# 2. 读取 data.yaml
# ============================================================

def load_config():
    if not DATA_YAML.is_file():
        raise FileNotFoundError(
            f"找不到数据配置文件：{DATA_YAML}\n"
            "请检查 pcb_balanced_v1 目录中是否存在 data.yaml。"
        )

    with open(DATA_YAML, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("data.yaml 内容不是有效字典。")

    if "nc" not in config or "names" not in config:
        raise ValueError("data.yaml 必须包含 nc 和 names。")

    nc = int(config["nc"])
    names_obj = config["names"]

    if isinstance(names_obj, dict):
        names = []
        for i in range(nc):
            if i in names_obj:
                names.append(str(names_obj[i]))
            elif str(i) in names_obj:
                names.append(str(names_obj[str(i)]))
            else:
                raise ValueError(f"data.yaml 缺少类别 ID：{i}")
    elif isinstance(names_obj, list):
        names = [str(x) for x in names_obj]
    else:
        raise ValueError("data.yaml 的 names 必须是列表或字典。")

    if len(names) != nc:
        raise ValueError(
            f"类别数量不一致：nc={nc}，names={len(names)}"
        )

    return config, names


# ============================================================
# 3. 来源与 group_id 识别
# ============================================================

def extract_source(filename):
    name = filename.lower()
    matched = [
        source for source in KNOWN_SOURCES
        if source.lower() in name
    ]

    if len(matched) == 1:
        return matched[0]
    if len(matched) == 0:
        return "unknown"

    return "ambiguous"


def extract_group_id(filename):
    """
    清理文件名中的 split 前缀和常见裁剪/旋转后缀。

    示例：
    train_neazu_xxx__t0_0.jpg
    test_neazu_xxx__t0_1920.jpg
    val_neazu_xxx__t1920_0__r90.jpg

    以上文件会尝试归一到同一个 group_id。
    """
    stem = Path(filename).stem.lower()

    stem = re.sub(
        r"^(train|val|vaild|test)_",
        "",
        stem,
        flags=re.IGNORECASE
    )

    suffix_patterns = [
        r"__(r90|r180|r270)$",
        r"__t\d+_\d+$",
        r"__full$",
        r"__part\d+$",
    ]

    changed = True
    while changed:
        changed = False
        for pattern in suffix_patterns:
            new_stem = re.sub(
                pattern, "", stem, flags=re.IGNORECASE
            )
            if new_stem != stem:
                stem = new_stem
                changed = True

    return stem.strip("_")


# ============================================================
# 4. 读取 YOLO 标签
# ============================================================

def read_label(label_path, nc):
    """
    返回：
    box_counts：每类标注框数量
    invalid_lines：非法标签行数量
    label_exists：标签文件是否存在
    """
    box_counts = np.zeros(nc, dtype=np.int64)
    invalid_lines = 0
    label_exists = label_path.is_file()

    if not label_exists:
        return box_counts, invalid_lines, label_exists

    try:
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split()

                try:
                    if len(parts) != 5:
                        raise ValueError("字段数量不是 5")

                    values = np.asarray(parts, dtype=np.float64)

                    if not np.all(np.isfinite(values)):
                        raise ValueError("存在 NaN 或 Inf")

                    class_value = float(values[0])
                    if not class_value.is_integer():
                        raise ValueError("类别 ID 不是整数")

                    class_id = int(class_value)
                    x, y, w, h = values[1:]

                    if not 0 <= class_id < nc:
                        raise ValueError("类别 ID 越界")

                    if not (
                        0 <= x <= 1
                        and 0 <= y <= 1
                        and 0 < w <= 1
                        and 0 < h <= 1
                    ):
                        raise ValueError("坐标超出 0~1 范围")

                    if (
                        x - w / 2 < -1e-6
                        or x + w / 2 > 1 + 1e-6
                        or y - h / 2 < -1e-6
                        or y + h / 2 > 1 + 1e-6
                    ):
                        raise ValueError("检测框越过图片边界")

                    box_counts[class_id] += 1

                except (ValueError, TypeError):
                    invalid_lines += 1

    except OSError:
        invalid_lines += 1

    return box_counts, invalid_lines, label_exists


# ============================================================
# 5. 扫描图片并建立 manifest
# ============================================================

def build_manifest(names):
    image_root = SOURCE_DIR / "images"
    label_root = SOURCE_DIR / "labels"

    if not image_root.is_dir():
        raise FileNotFoundError(
            f"图片根目录不存在：{image_root}"
        )

    records = []
    nc = len(names)

    for split in SPLITS:
        split_image_dir = image_root / split
        split_label_dir = label_root / split

        if not split_image_dir.is_dir():
            raise FileNotFoundError(
                f"缺少集合图片目录：{split_image_dir}"
            )

        image_paths = sorted(
            p for p in split_image_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(f"{split.upper()}：扫描到 {len(image_paths)} 张图片")

        for image_path in image_paths:
            relative_path = image_path.relative_to(split_image_dir)
            label_path = split_label_dir / relative_path.with_suffix(".txt")

            source = extract_source(image_path.name)
            group_id = extract_group_id(image_path.name)

            if not group_id:
                group_id = image_path.stem.lower()

            # 避免 unknown 来源的相同短 group_id 被误合并：
            # unknown/ambiguous 时，仍以来源状态 + 完整归一化 stem 作为键。
            group_key = f"{source}::{group_id}"

            box_counts, invalid_lines, label_exists = read_label(
                label_path, nc
            )

            row = {
                "filename": image_path.name,
                "relative_path": str(relative_path),
                "old_split": split,
                "source": source,
                "group_id": group_id,
                "group_key": group_key,
                "image_path": str(image_path),
                "label_path": str(label_path),
                "label_exists": label_exists,
                "invalid_label_lines": invalid_lines,
                "total_boxes": int(box_counts.sum()),
            }

            for class_id, class_name in enumerate(names):
                row[f"{class_name}_boxes"] = int(box_counts[class_id])
                row[f"{class_name}_present"] = int(box_counts[class_id] > 0)

            records.append(row)

    if not records:
        raise RuntimeError("没有扫描到图片，请检查数据集目录。")

    return pd.DataFrame(records)


# ============================================================
# 6. 按 group_key 汇总分组特征
# ============================================================

def build_group_table(manifest, names):
    rows = []

    for group_key, group in manifest.groupby("group_key", sort=False):
        first = group.iloc[0]

        row = {
            "group_key": group_key,
            "source": first["source"],
            "group_id": first["group_id"],
            "image_count": int(len(group)),
            "old_splits": ",".join(sorted(group["old_split"].unique())),
        }

        for class_name in names:
            row[f"{class_name}_images"] = int(
                group[f"{class_name}_present"].sum()
            )
            row[f"{class_name}_boxes"] = int(
                group[f"{class_name}_boxes"].sum()
            )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 7. 分组多标签近似分层分配
# ============================================================

def assign_groups(group_table, names):
    """
    以 group 为不可拆分单位，贪心优化：
    - 总图片数 80/10/10
    - 每个来源的图片数 80/10/10
    - 每类缺陷图片数 80/10/10

    注意：这是近似分层算法，不能保证精确比例。
    """
    rng = random.Random(SEED)

    group_table = group_table.copy()
    sources = sorted(group_table["source"].unique())

    feature_cols = ["image_count"]

    for source in sources:
        col = f"source__{source}"
        group_table[col] = np.where(
            group_table["source"] == source,
            group_table["image_count"],
            0
        )
        feature_cols.append(col)

    for class_name in names:
        col = f"class__{class_name}"
        group_table[col] = group_table[f"{class_name}_images"]
        feature_cols.append(col)

    matrix = group_table[feature_cols].to_numpy(dtype=np.float64)
    totals = matrix.sum(axis=0)

    ratios = np.array(
        [RATIOS[name] for name in SPLITS],
        dtype=np.float64
    )

    targets = ratios[:, None] * totals[None, :]
    scales = np.maximum(targets.mean(axis=0), 1.0)

    # 稀有类别优先级：某组含稀有类别时适当提高排序优先级
    class_totals = {
        name: max(float(group_table[f"{name}_images"].sum()), 1.0)
        for name in names
    }

    order_items = []

    for row_idx, row in group_table.iterrows():
        rarity = 0.0
        for name in names:
            count = float(row[f"{name}_images"])
            if count > 0:
                rarity += count / class_totals[name]

        size = float(row["image_count"]) / max(
            float(group_table["image_count"].max()), 1.0
        )

        order_items.append(
            (rarity + size, rng.random(), row_idx)
        )

    order_items.sort(reverse=True)

    current = np.zeros_like(targets)
    assignments = {}

    for _, _, row_idx in order_items:
        vector = matrix[row_idx]
        best_split_idx = None
        best_cost = None

        for split_idx in range(len(SPLITS)):
            candidate = current.copy()
            candidate[split_idx] += vector

            normalized_error = (
                candidate - targets
            ) / scales[None, :]

            cost = float(np.square(normalized_error).sum())

            # 总图片数过量时增加惩罚
            total_target = max(targets[split_idx, 0], 1.0)
            over_images = max(
                candidate[split_idx, 0] - targets[split_idx, 0],
                0.0
            )
            cost += 2.0 * (over_images / total_target) ** 2

            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_split_idx = split_idx

        current[best_split_idx] += vector
        group_key = group_table.loc[row_idx, "group_key"]
        assignments[group_key] = SPLITS[best_split_idx]

    return assignments, feature_cols


# ============================================================
# 8. 生成报告
# ============================================================

def make_reports(manifest, group_table, names, assignments):
    manifest = manifest.copy()
    group_table = group_table.copy()

    manifest["new_split"] = manifest["group_key"].map(assignments)
    group_table["new_split"] = group_table["group_key"].map(assignments)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest.to_csv(
        OUTPUT_DIR / "group_split_manifest.csv",
        index=False,
        encoding="utf-8-sig"
    )

    group_table.to_csv(
        OUTPUT_DIR / "group_assignments.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 跨集合检查：同一个 group_key 只能有一个 new_split
    leakage_rows = []

    for group_key, group in manifest.groupby("group_key"):
        splits = sorted(group["new_split"].dropna().unique())

        if len(splits) > 1:
            leakage_rows.append({
                "group_key": group_key,
                "new_splits": ",".join(splits),
                "image_count": len(group),
                "filenames": " | ".join(group["filename"].tolist())
            })

    leakage_df = pd.DataFrame(
        leakage_rows,
        columns=[
            "group_key",
            "new_splits",
            "image_count",
            "filenames"
        ]
    )

    leakage_df.to_csv(
        OUTPUT_DIR / "new_split_leakage_check.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Train / Val / Test 汇总
    summary_rows = []

    for split in SPLITS:
        part = manifest[manifest["new_split"] == split]

        row = {
            "split": split,
            "images": int(len(part)),
            "groups": int(part["group_key"].nunique()),
            "ratio": float(len(part) / max(len(manifest), 1)),
            "total_boxes": int(part["total_boxes"].sum()),
        }

        for source in sorted(manifest["source"].unique()):
            row[f"source__{source}"] = int(
                (part["source"] == source).sum()
            )

        for class_name in names:
            row[f"{class_name}_images"] = int(
                part[f"{class_name}_present"].sum()
            )
            row[f"{class_name}_boxes"] = int(
                part[f"{class_name}_boxes"].sum()
            )

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        OUTPUT_DIR / "new_split_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 来源分布
    source_df = (
        manifest.groupby(["source", "new_split"])
        .size()
        .reset_index(name="images")
    )

    source_df.to_csv(
        OUTPUT_DIR / "new_source_split_distribution.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 类别图片数和框数
    class_rows = []

    for split in SPLITS:
        part = manifest[manifest["new_split"] == split]

        for class_name in names:
            class_rows.append({
                "split": split,
                "class": class_name,
                "images": int(part[f"{class_name}_present"].sum()),
                "boxes": int(part[f"{class_name}_boxes"].sum()),
            })

    pd.DataFrame(class_rows).to_csv(
        OUTPUT_DIR / "new_class_distribution.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 输入数据质量
    quality_rows = [
        {
            "check": "unknown_or_ambiguous_source_images",
            "count": int(
                manifest["source"].isin(["unknown", "ambiguous"]).sum()
            )
        },
        {
            "check": "missing_label_files",
            "count": int((~manifest["label_exists"]).sum())
        },
        {
            "check": "invalid_label_lines",
            "count": int(manifest["invalid_label_lines"].sum())
        },
    ]

    pd.DataFrame(quality_rows).to_csv(
        OUTPUT_DIR / "input_quality_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return manifest, group_table, summary_df, leakage_df


# ============================================================
# 9. 复制图片、标签并生成新 data.yaml
# ============================================================

def copy_dataset(manifest, config, names):
    if DRY_RUN:
        print("\nDRY_RUN=True：仅生成划分报告，不复制图片和标签。")
        return

    # main() 在任何写入前已经检查过 OUTPUT_DIR 不存在。
    for split in SPLITS:
        (OUTPUT_DIR / "images" / split).mkdir(
            parents=True, exist_ok=True
        )
        (OUTPUT_DIR / "labels" / split).mkdir(
            parents=True, exist_ok=True
        )

    copied_images = 0
    copied_labels = 0

    for _, row in manifest.iterrows():
        split = row["new_split"]
        relative_path = Path(row["relative_path"])

        src_image = Path(row["image_path"])
        src_label = Path(row["label_path"])

        if not src_image.is_file():
            raise FileNotFoundError(f"图片文件不存在：{src_image}")

        dst_image = OUTPUT_DIR / "images" / split / relative_path
        dst_label = (
            OUTPUT_DIR
            / "labels"
            / split
            / relative_path.with_suffix(".txt")
        )

        dst_image.parent.mkdir(parents=True, exist_ok=True)
        dst_label.parent.mkdir(parents=True, exist_ok=True)

        if dst_image.exists():
            raise FileExistsError(f"目标图片已存在，停止复制：{dst_image}")

        shutil.copy2(src_image, dst_image)
        copied_images += 1

        if src_label.is_file():
            if dst_label.exists():
                raise FileExistsError(f"目标标签已存在，停止复制：{dst_label}")

            shutil.copy2(src_label, dst_label)
            copied_labels += 1

    new_config = dict(config)
    new_config["path"] = str(OUTPUT_DIR).replace("\\", "/")
    new_config["train"] = "images/train"
    new_config["val"] = "images/val"
    new_config["test"] = "images/test"
    new_config["nc"] = len(names)
    new_config["names"] = {
        i: name for i, name in enumerate(names)
    }

    with open(OUTPUT_DIR / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(
            new_config,
            f,
            allow_unicode=True,
            sort_keys=False
        )

    print(
        f"\n复制完成：图片 {copied_images} 张，"
        f"标签文件 {copied_labels} 个"
    )
    print(f"新配置文件：{OUTPUT_DIR / 'data.yaml'}")


# ============================================================
# 10. 主程序
# ============================================================

def main():
    print("=" * 72)
    print("PCB-Vision 按原图组重新划分数据集")
    print("=" * 72)

    print(f"脚本位置：{Path(__file__).resolve()}")
    print(f"项目根目录：{PROJECT_ROOT}")
    print(f"输入数据集：{SOURCE_DIR}")
    print(f"输入配置：{DATA_YAML}")
    print(f"输出目录：{OUTPUT_DIR}")
    print(f"输入目录存在：{SOURCE_DIR.is_dir()}")
    print(f"配置文件存在：{DATA_YAML.is_file()}")
    print("=" * 72)

    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(
            f"输入数据集不存在：{SOURCE_DIR}\n"
            "请确认目录实际为："
            "datasets/processed/pcb_balanced_v1"
        )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"目标目录已经存在，为防止覆盖，程序停止：{OUTPUT_DIR}\n"
            "请检查该目录，或将 OUTPUT_DIR 改为一个全新的目录名。"
        )

    config, names = load_config()

    print(f"\n类别数量：{len(names)}")
    print("类别名称：", names)
    print("目标比例：", RATIOS)

    manifest = build_manifest(names)
    group_table = build_group_table(manifest, names)

    print("\n输入数据概况：")
    print(f"图片总数：{len(manifest)}")
    print(f"疑似原图组数量：{len(group_table)}")
    print(
        "多图片分组数量：",
        int((group_table["image_count"] > 1).sum())
    )
    print(
        "最大分组图片数：",
        int(group_table["image_count"].max())
    )
    print(
        "未知/歧义来源图片：",
        int(manifest["source"].isin(["unknown", "ambiguous"]).sum())
    )

    assignments, _ = assign_groups(group_table, names)

    manifest, group_table, summary_df, leakage_df = make_reports(
        manifest,
        group_table,
        names,
        assignments
    )

    print("\n新划分统计：")
    print(
        summary_df[
            ["split", "images", "groups", "ratio", "total_boxes"]
        ].to_string(index=False)
    )

    print(f"\n新划分跨集合 group 数量：{len(leakage_df)}")

    if len(leakage_df) != 0:
        raise RuntimeError(
            "发现同一个 group_key 被分配到多个集合，请检查分配逻辑。"
        )

    if manifest["source"].isin(["unknown", "ambiguous"]).any():
        print(
            "\n[警告] 存在 unknown/ambiguous 来源图片。"
            "请检查文件名中的来源标识是否符合 KNOWN_SOURCES。"
        )

    if (manifest["invalid_label_lines"] > 0).any():
        print(
            "\n[警告] 输入数据存在非法标签行，"
            "脚本不会自动修复标签，请检查 input_quality_summary.csv。"
        )

    if (~manifest["label_exists"]).any():
        print(
            "\n[警告] 部分图片缺少标签文件。"
            "请确认这些图片是否本来就属于负样本。"
        )

    copy_dataset(manifest, config, names)

    print("\n" + "=" * 72)
    print("分组划分处理完成")
    print("=" * 72)
    print(f"报告目录：{OUTPUT_DIR}")
    print("请重点检查以下文件：")
    print("1. new_split_summary.csv")
    print("2. new_class_distribution.csv")
    print("3. new_source_split_distribution.csv")
    print("4. new_split_leakage_check.csv")
    print("5. group_assignments.csv")
    print("6. input_quality_summary.csv")


if __name__ == "__main__":
    main()
