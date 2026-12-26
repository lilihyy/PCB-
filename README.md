# PCB-Vision

PCB 缺陷检测项目，包含 Flask 检测 API、React 前端、YOLO 训练脚本和模型权重。

## 目录

- `backend/`：Flask API、数据库访问和推理服务
- `frontend/`：React + Vite 页面
- `AI/detection/`：数据检查、数据集划分、训练和预测脚本
- `configs/data.yaml`：数据集配置模板
- `weights/pcb_best.pt`：项目训练得到的检测模型
- `weights/yolo26s.pt`：训练起始权重
- `ultralytics-main/`：项目使用的 Ultralytics 源码，保留其许可证文件

原始数据集、训练日志、运行输出、检测历史数据库、上传图片和前端依赖目录没有放进仓库。数据集结构见 `datasets/README.md`。

## 环境安装

需要 Python 3.10、Node.js 和 npm。先按你的 CPU/CUDA 环境安装匹配的 PyTorch，再在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .\ultralytics-main
python -m pip install -r .\backend\requirements.txt
cd frontend
npm ci
```

## 启动

在项目根目录开一个终端启动后端：

```powershell
python backend/app.py
```

再开一个终端启动前端：

```powershell
cd frontend
npm run dev
```

前端默认地址为 `http://localhost:5173`，后端为 `http://127.0.0.1:5000`。

## 许可证

`ultralytics-main/` 中的第三方源码附带其 AGPL-3.0 许可证文件。项目发布时请一并保留该目录中的许可证和版权声明。