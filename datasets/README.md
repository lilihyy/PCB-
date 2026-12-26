# 数据集

原始图片和标签未随 GitHub 上传。请只添加你有权公开的数据。

训练脚本预期的原始数据结构：

```text
raw/bare_board/
  train/images/  train/labels/
  vaild/images/  vaild/labels/
  test/images/   test/labels/
```

`configs/data.yaml` 指向此结构。划分脚本会在 `processed/` 下生成训练数据，该目录默认不纳入版本控制。