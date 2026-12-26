
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = PROJECT_ROOT / "configs" / "data.yaml"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def check_dataset():
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    root = Path(config["path"])
    nc = int(config["nc"])
    names = config["names"]

    if isinstance(names, dict):
        names = {int(k): v for k, v in names.items()}
    else:
        names = dict(enumerate(names))

    print("=" * 55)
    print("PCB-Vision 数据集检查")
    print("=" * 55)
    print("数据集路径：", root)
    print("类别数量：", nc)
    print("类别名称：", names)

    for split in ["train", "images", "test"]:
        image_value = config.get(split)

        if not image_value:
            continue

        image_dir = Path(image_value)
        if not image_dir.is_absolute():
            image_dir = root / image_dir

        # 将 images/train 映射为 labels/train
        label_dir = image_dir.parent / "labels"

        if not image_dir.exists():
            print(f"\n[缺失] {split}: {image_dir}")
            continue

        images = [
            p for p in image_dir.rglob("*")
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        missing = 0
        invalid = 0
        empty = 0

        for img in images:
            label = label_dir / f"{img.stem}.txt"

            if not label.exists():
                missing += 1
                continue

            lines = label.read_text(
                encoding="utf-8"
            ).splitlines()

            if not lines:
                empty += 1
                continue

            for line in lines:
                parts = line.split()

                if len(parts) != 5:
                    invalid += 1
                    continue

                try:
                    cls = int(parts[0])
                    x, y, w, h = map(float, parts[1:])
                except ValueError:
                    invalid += 1
                    continue

                if not 0 <= cls < nc:
                    invalid += 1
                    continue

                if not all(
                    0 <= v <= 1
                    for v in [x, y, w, h]
                ):
                    invalid += 1
                    continue

                if w <= 0 or h <= 0:
                    invalid += 1

        print(f"\n[{split.upper()}]")
        print("图片数量：", len(images))
        print("缺失标签：", missing)
        print("空标签：", empty)
        print("异常标注：", invalid)
        print("标签目录：", label_dir)

    print("\n检查完成！")


if __name__ == "__main__":
    check_dataset()
