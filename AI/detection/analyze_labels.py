
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2] / "datasets" / "raw" / "bare_board"

SPLITS = {
    "train": ROOT / "train" / "labels",
    "images": ROOT / "vaild" / "labels",
    "test": ROOT / "test" / "labels",
}

NAMES = {
    0: "insufficient_solder",
    1: "excess_solder",
    2: "solder_bridge",
    3: "solder_void",
    4: "missing_component",
    5: "shifted_component",
    6: "burn",
    7: "physical_damage",
    8: "oxidation",
}

for split, label_dir in SPLITS.items():

    print("\n" + "=" * 65)
    print(f"{split.upper()} 类别统计")
    print("=" * 65)

    class_instances = Counter()
    class_images = Counter()
    empty_count = 0
    total_images = 0

    for txt in label_dir.glob("*.txt"):
        total_images += 1

        content = txt.read_text(
            encoding="utf-8-sig"
        ).strip()

        if not content:
            empty_count += 1
            continue

        image_classes = set()

        for line in content.splitlines():
            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                class_id = int(float(parts[0]))
            except ValueError:
                continue

            if class_id not in NAMES:
                continue

            class_instances[class_id] += 1
            image_classes.add(class_id)

        for class_id in image_classes:
            class_images[class_id] += 1

    print(f"标签文件数量：{total_images}")
    print(f"空标签数量：{empty_count}")
    print(f"有标注图片：{total_images - empty_count}")

    print("\n类别统计：")
    print(f"{'类别ID':<10}{'类别名称':<25}{'目标数量':<12}{'图片数量'}")

    for class_id, name in NAMES.items():
        print(
            f"{class_id:<10}"
            f"{name:<25}"
            f"{class_instances[class_id]:<12}"
            f"{class_images[class_id]}"
        )

    print(f"\n目标总数：{sum(class_instances.values())}")
