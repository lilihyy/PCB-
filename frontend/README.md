# PCB-Vision React 前端

## 运行环境
- Node.js 18 或更高版本
- Flask 后端运行在 `http://127.0.0.1:5000`

## 启动
在 `frontend` 目录打开终端：

```bash
npm install
npm run dev
```

浏览器打开：

`http://localhost:5173`

## 页面
- 数据总览：读取 `/api/health` 和 `/api/records`
- 图片检测：调用 `POST /api/detection/predict`
- 检测记录：读取 `/api/records`，查看原图与结果图

## 重要
1. 先启动 Flask：运行 `D:\\PCB-Vision\\backend\\app.py`。
2. 再启动 React：在前端目录执行 `npm install`、`npm run dev`。
3. 前端通过 Vite 代理访问 Flask 的 `/api`、`/uploads`、`/results`，不要把 API 地址改成 `localhost:5173/api` 以外的其他路径。
4. 如果 Flask 的 5000 端口不是本机，请修改 `vite.config.js` 中 proxy 的 target。
