
# -*- coding: utf-8 -*-
"""
PCB-Vision
数据集来源与分布深度分析工具

功能：
1. 按文件名识别数据来源
2. 统计各来源图片数量
3. 统计各来源九类缺陷图片数量
4. 统计各来源九类缺陷标注框数量
5. 分析 Train / Val / Test 来源分布
6. 识别疑似同一原图的裁剪、旋转版本
7. 检查疑似同源图片是否跨数据集
8. 检查完全重复图片
9. 检查缺失标签、非法标签和图片读取失败
10. 输出 CSV 和 PNG 图表

注意：
本程序只读取数据，不修改图片、标签和模型。
"""

import re
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

import cv2
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. 路径配置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_YAML = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "pcb_balanced_v1"
    / "data.yaml"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "diagnostics"
    / "dataset_source_analysis"
)

SPLITS = ["train", "val", "test"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp"
}

# 已知数据来源
KNOWN_SOURCES = [
    "cv_solder_splash",
    "neazu_solder",
    "numeric123",
    "sssssc_assembly",
    "vattipalli",
    "zurab_bga",
]

# 中文字体配置，图表中主要使用英文标题
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# 2. 读取数据配置
# ============================================================

def load_config():

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"找不到数据配置文件：{DATA_YAML}"
        )

    with open(DATA_YAML, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("data.yaml 格式错误")

    if "path" not in config:
        raise ValueError("data.yaml 缺少 path 配置")

    if "nc" not in config or "names" not in config:
        raise ValueError("data.yaml 缺少 nc 或 names 配置")

    root = Path(config["path"])

    if not root.is_absolute():
        root = DATA_YAML.parent / root

    nc = int(config["nc"])
    names = config["names"]

    if isinstance(names, dict):
        names = [
            names[i] if i in names else names[str(i)]
            for i in range(nc)
        ]

    if len(names) != nc:
        raise ValueError(
            f"类别数量不一致：nc={nc}，names={len(names)}"
        )

    return root, names


# ============================================================
# 3. 提取数据来源
# ============================================================

def extract_source(filename):

    name = str(filename).lower()

    for source in KNOWN_SOURCES:

        if source.lower() in name:
            return source

    return "unknown"


# ============================================================
# 4. 提取疑似原始图片分组 ID
# ============================================================

def extract_group_id(filename):

    """
    基于文件命名规则识别疑似同一原图。

    示例：

    xxx__full.jpg
    xxx__t1920_0.jpg
    xxx__t1920_0__r90.jpg

    以上文件尝试归为同一组。

    注意：
    该方法是文件名启发式识别，不等于图像内容级别的
    重复检测。命名不符合规则时可能漏检。
    """

    stem = Path(filename).stem.lower()

    # 删除数据集划分前缀
    stem = re.sub(
        r"^(train|val|vaild|test)_",
        "",
        stem
    )

    # 循环清除末尾的裁剪、旋转等标记
    patterns = [
        r"__(r90|r180|r270)$",
        r"__t\d+_\d+$",
        r"__full$",
        r"__part\d+$",
    ]

    changed = True

    while changed:

        changed = False

        for pattern in patterns:

            new_stem = re.sub(
                pattern,
                "",
                stem
            )

            if new_stem != stem:
                stem = new_stem
                changed = True

    return stem


# ============================================================
# 5. 读取 YOLO 标签
# ============================================================

def read_labels(label_path, nc):

    boxes = []
    invalid = 0

    if not label_path.exists():
        return boxes, invalid

    try:

        with open(label_path, "r", encoding="utf-8") as f:

            for line in f:

                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                try:

                    if len(parts) != 5:
                        raise ValueError("字段数量错误")

                    values = np.asarray(
                        parts,
                        dtype=np.float64
                    )

                    if not np.all(np.isfinite(values)):
                        raise ValueError("存在 NaN 或 Inf")

                    cls_value = values[0]

                    if not cls_value.is_integer():
                        raise ValueError("类别 ID 不是整数")

                    cls_id = int(cls_value)

                    x, y, w, h = values[1:]

                    if not 0 <= cls_id < nc:
                        raise ValueError("类别 ID 越界")

                    if not (
                        0 <= x <= 1
                        and 0 <= y <= 1
                        and 0 < w <= 1
                        and 0 < h <= 1
                    ):
                        raise ValueError("坐标超出范围")

                    if (
                        x - w / 2 < -1e-6
                        or x + w / 2 > 1 + 1e-6
                        or y - h / 2 < -1e-6
                        or y + h / 2 > 1 + 1e-6
                    ):
                        raise ValueError("检测框超出图片边界")

                    boxes.append(cls_id)

                except (ValueError, TypeError):
                    invalid += 1

    except OSError:
        invalid += 1

    return boxes, invalid


# ============================================================
# 6. 扫描数据集
# ============================================================

def scan_dataset(root, names):

    print("\n开始扫描数据集...")

    records = []

    nc = len(names)

    for split in SPLITS:

        image_dir = root / "images" / split
        label_dir = root / "labels" / split

        if not image_dir.exists():

            print(f"警告：目录不存在：{image_dir}")
            continue

        images = sorted([
            p for p in image_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ])

        print(
            f"\n{split.upper()}：{len(images)} 张图片"
        )

        for index, image_path in enumerate(images):

            if index % 500 == 0:

                print(
                    f"  扫描进度：{index}/{len(images)}"
                )

            relative_path = image_path.relative_to(
                image_dir
            )

            label_path = (
                label_dir
                / relative_path.with_suffix(".txt")
            )

            class_ids, invalid = read_labels(
                label_path,
                nc
            )

            class_counter = Counter(class_ids)

            record = {

                "filename": image_path.name,

                "relative_path": str(relative_path),

                "split": split,

                "source": extract_source(
                    image_path.name
                ),

                "group_id": extract_group_id(
                    image_path.name
                ),

                "label_exists": label_path.exists(),

                "invalid_labels": invalid,

                "total_boxes": len(class_ids),

                "image_width": 0,

                "image_height": 0,

                "image_readable": False,

                "image_path": str(image_path),

            }

            # 图片读取及尺寸检查
            image = cv2.imread(str(image_path))

            if image is not None:

                h, w = image.shape[:2]

                record["image_width"] = w
                record["image_height"] = h

                record["image_readable"] = True

            # 九类缺陷统计
            for cls_id, cls_name in enumerate(names):

                box_count = class_counter[cls_id]

                record[f"{cls_name}_boxes"] = box_count

                record[f"{cls_name}_present"] = (
                    1 if box_count > 0 else 0
                )

            records.append(record)

    return pd.DataFrame(records)


# ============================================================
# 7. 来源分布统计
# ============================================================

def analyze_sources(df, names):

    print("\n" + "=" * 70)
    print("数据来源分布统计")
    print("=" * 70)

    source_stats = []

    for source, group in df.groupby("source"):

        row = {

            "source": source,

            "total_images": len(group),

            "train_images": len(
                group[group["split"] == "train"]
            ),

            "val_images": len(
                group[group["split"] == "val"]
            ),

            "test_images": len(
                group[group["split"] == "test"]
            ),

            "total_boxes": int(
                group["total_boxes"].sum()
            ),

        }

        for cls in names:

            row[f"{cls}_images"] = int(
                group[f"{cls}_present"].sum()
            )

            row[f"{cls}_boxes"] = int(
                group[f"{cls}_boxes"].sum()
            )

        source_stats.append(row)

    result = pd.DataFrame(source_stats)

    result = result.sort_values(
        "total_images",
        ascending=False
    )

    result.to_csv(
        OUTPUT_DIR / "source_distribution.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(
        result[
            [
                "source",
                "total_images",
                "train_images",
                "val_images",
                "test_images",
                "total_boxes"
            ]
        ].to_string(index=False)
    )

    return result


# ============================================================
# 8. 类别来源统计
# ============================================================

def analyze_classes(df, names):

    rows = []

    print("\n" + "=" * 70)
    print("九类缺陷来源分布")
    print("=" * 70)

    for source, group in df.groupby("source"):

        for cls in names:

            rows.append({

                "source": source,

                "class": cls,

                "images": int(
                    group[f"{cls}_present"].sum()
                ),

                "boxes": int(
                    group[f"{cls}_boxes"].sum()
                )

            })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT_DIR / "class_source_distribution.csv",
        index=False,
        encoding="utf-8-sig"
    )

    for cls in names:

        print(f"\n类别：{cls}")

        part = result[
            result["class"] == cls
        ].sort_values(
            "boxes",
            ascending=False
        )

        print(
            part[
                ["source", "images", "boxes"]
            ].to_string(index=False)
        )

    return result


# ============================================================
# 9. Train / Val / Test 来源分布
# ============================================================

def analyze_split_distribution(df):

    result = (
        df.groupby(["source", "split"])
        .size()
        .reset_index(name="images")
    )

    result.to_csv(
        OUTPUT_DIR / "split_source_distribution.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n数据集划分来源分布：")

    if not result.empty:
        print(result.to_string(index=False))

    return result


# ============================================================
# 10. 疑似同源图片跨集合检查
# ============================================================

def check_group_leakage(df):

    print("\n" + "=" * 70)
    print("疑似同源图片跨集合检查")
    print("=" * 70)

    rows = []

    for (source, group_id), group in df.groupby(
        ["source", "group_id"]
    ):

        # 忽略只有一张图片的组
        if len(group) < 2:
            continue

        splits = sorted(
            group["split"].unique().tolist()
        )

        if len(splits) > 1:

            rows.append({

                "source": source,

                "group_id": group_id,

                "splits": ",".join(splits),

                "split_count": len(splits),

                "image_count": len(group),

                "filenames": " | ".join(
                    group["filename"].tolist()
                )

            })

    columns = [
        "source",
        "group_id",
        "splits",
        "split_count",
        "image_count",
        "filenames"
    ]

    result = pd.DataFrame(
        rows,
        columns=columns
    )

    output_path = (
        OUTPUT_DIR / "possible_group_leakage.csv"
    )

    result.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    if not result.empty:

        print(
            f"发现 {len(result)} 个疑似跨集合分组。"
        )

        print(
            result.head(30).to_string(index=False)
        )

    else:

        print(
            "未发现基于文件名规则的跨集合分组。"
        )

    return result


# ============================================================
# 11. 精确文件重复检查
# ============================================================

def calculate_file_hash(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


def check_exact_duplicates(df):

    print("\n开始检查完全相同的图片文件...")

    hash_map = defaultdict(list)

    for index, row in df.iterrows():

        image_path = Path(row["image_path"])

        if not image_path.exists():
            continue

        try:

            file_hash = calculate_file_hash(
                image_path
            )

            hash_map[file_hash].append({

                "filename": row["filename"],

                "split": row["split"],

                "source": row["source"],

                "image_path": str(image_path)

            })

        except OSError as e:

            print(
                f"文件哈希计算失败：{image_path}，原因：{e}"
            )

    rows = []

    for file_hash, items in hash_map.items():

        if len(items) > 1:

            rows.append({

                "sha256": file_hash,

                "count": len(items),

                "splits": ",".join(
                    sorted(
                        set(x["split"] for x in items)
                    )
                ),

                "sources": ",".join(
                    sorted(
                        set(x["source"] for x in items)
                    )
                ),

                "files": " | ".join(
                    x["image_path"] for x in items
                )

            })

    columns = [
        "sha256",
        "count",
        "splits",
        "sources",
        "files"
    ]

    result = pd.DataFrame(
        rows,
        columns=columns
    )

    result.to_csv(
        OUTPUT_DIR / "exact_duplicates.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"发现完全相同的重复图片组：{len(result)}"
    )

    return result


# ============================================================
# 12. 数据质量检查
# ============================================================

def analyze_data_quality(df):

    print("\n" + "=" * 70)
    print("数据质量检查")
    print("=" * 70)

    missing_labels = df[
        ~df["label_exists"]
    ]

    invalid_labels = df[
        df["invalid_labels"] > 0
    ]

    unreadable_images = df[
        ~df["image_readable"]
    ]

    unknown_sources = df[
        df["source"] == "unknown"
    ]

    rows = [

        {
            "check": "missing_label_files",
            "count": len(missing_labels)
        },

        {
            "check": "images_with_invalid_labels",
            "count": len(invalid_labels)
        },

        {
            "check": "invalid_label_lines",
            "count": int(df["invalid_labels"].sum())
        },

        {
            "check": "unreadable_images",
            "count": len(unreadable_images)
        },

        {
            "check": "unknown_sources",
            "count": len(unknown_sources)
        },

        {
            "check": "zero_box_images",
            "count": int(
                (df["total_boxes"] == 0).sum()
            )
        },

    ]

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT_DIR / "data_quality_report.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(result.to_string(index=False))

    # 输出异常图片明细
    problems = df[
        (~df["label_exists"])
        | (df["invalid_labels"] > 0)
        | (~df["image_readable"])
        | (df["source"] == "unknown")
    ]

    problems.to_csv(
        OUTPUT_DIR / "data_quality_details.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return result


# ============================================================
# 13. 绘制来源图片数量图
# ============================================================

def plot_source_distribution(source_stats):

    if source_stats.empty:
        return

    data = source_stats.sort_values(
        "total_images",
        ascending=True
    )

    plt.figure(figsize=(11, 6))

    plt.barh(
        data["source"],
        data["total_images"]
    )

    plt.xlabel("Number of Images")
    plt.ylabel("Data Source")

    plt.title(
        "PCB Dataset Source Distribution"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "source_distribution.png",
        dpi=200
    )

    plt.close()


# ============================================================
# 14. 绘制类别来源热力图
# ============================================================

def plot_class_heatmap(class_stats, names):

    if class_stats.empty:
        return

    pivot = class_stats.pivot(
        index="source",
        columns="class",
        values="boxes"
    ).fillna(0)

    pivot = pivot.reindex(
        columns=names,
        fill_value=0
    )

    plt.figure(figsize=(15, 7))

    plt.imshow(
        pivot.values,
        aspect="auto",
        cmap="YlOrRd"
    )

    plt.xticks(
        range(len(pivot.columns)),
        pivot.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(pivot.index)),
        pivot.index
    )

    plt.colorbar(
        label="Number of Bounding Boxes"
    )

    plt.title(
        "PCB Defect Class Distribution by Source"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "class_source_heatmap.png",
        dpi=200
    )

    plt.close()


# ============================================================
# 15. 绘制 Train / Val / Test 来源分布
# ============================================================

def plot_split_distribution(split_stats):

    if split_stats.empty:
        return

    pivot = split_stats.pivot(
        index="source",
        columns="split",
        values="images"
    ).fillna(0)

    pivot = pivot.reindex(
        columns=SPLITS,
        fill_value=0
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 6)
    )

    ax.set_title(
        "Data Source Distribution Across Splits"
    )

    ax.set_xlabel("Data Source")
    ax.set_ylabel("Number of Images")

    plt.xticks(
        rotation=30,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "split_source_distribution.png",
        dpi=200
    )

    plt.close()


# ============================================================
# 16. 主程序
# ============================================================

def main():

    print("=" * 70)
    print("PCB-Vision 数据集来源与分布深度分析")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    root, names = load_config()

    print(f"\n数据集路径：{root}")
    print(f"类别数量：{len(names)}")
    print(f"输出目录：{OUTPUT_DIR}")

    # 扫描数据集
    df = scan_dataset(
        root,
        names
    )

    if df.empty:
        raise RuntimeError(
            "没有扫描到数据集图片"
        )

    # 保存图片级信息
    df.to_csv(
        OUTPUT_DIR / "image_level_details.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 来源统计
    source_stats = analyze_sources(
        df,
        names
    )

    # 类别统计
    class_stats = analyze_classes(
        df,
        names
    )

    # Train / Val / Test 来源分布
    split_stats = analyze_split_distribution(
        df
    )

    # 疑似同源图片跨集合检查
    leakage_stats = check_group_leakage(
        df
    )

    # 完全重复图片检查
    duplicate_stats = check_exact_duplicates(
        df
    )

    # 数据质量检查
    quality_stats = analyze_data_quality(
        df
    )

    # 绘制图表
    plot_source_distribution(
        source_stats
    )

    plot_class_heatmap(
        class_stats,
        names
    )

    plot_split_distribution(
        split_stats
    )

    # 最终报告
    print("\n" + "=" * 70)
    print("数据集深度分析完成")
    print("=" * 70)

    print(f"总图片数量：{len(df)}")

    print(
        f"数据来源数量：{df['source'].nunique()}"
    )

    print(
        f"疑似跨集合分组：{len(leakage_stats)}"
    )

    print(
        f"完全重复图片组：{len(duplicate_stats)}"
    )

    print(
        f"缺失标签文件：{int((~df['label_exists']).sum())}"
    )

    print(
        f"异常标签行数：{int(df['invalid_labels'].sum())}"
    )

    print(
        f"无法读取图片：{int((~df['image_readable']).sum())}"
    )

    print(
        f"未知数据来源图片：{int((df['source'] == 'unknown').sum())}"
    )

    print(f"\n分析结果目录：{OUTPUT_DIR}")

    print("\n重点检查以下文件：")

    output_files = [

        "source_distribution.csv",

        "class_source_distribution.csv",

        "split_source_distribution.csv",

        "possible_group_leakage.csv",

        "exact_duplicates.csv",

        "data_quality_report.csv",

        "data_quality_details.csv",

        "image_level_details.csv",

        "source_distribution.png",

        "class_source_heatmap.png",

        "split_source_distribution.png",

    ]

    for filename in output_files:
        print(f"  - {filename}")


if __name__ == "__main__":

    main()
