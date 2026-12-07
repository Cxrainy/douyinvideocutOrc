# 抖音短视频剪辑分析与复刻

## 项目简介

本项目用于分析抖音（Douyin）短视频的剪辑手法与内容结构，并基于分析结果生成可用于复刻的拍摄与剪辑配方。系统由 FastAPI 接口层、Celery 异步任务工作进程、Redis 队列与缓存、PostgreSQL 数据存储组成，通过 Docker Compose 一键启动。

产品界面、分析报告与提示信息均为中文（zh-CN）；代码、注释与日志为英文。

## 功能

- **视频分析**：上传或导入短视频，解析镜头结构、剪辑节奏、字幕与音效使用、画面构图与调色风格等要素，输出结构化分析结果。
- **爆款流量与转化率分析**：结合视频的公开互动数据，估算流量层级与转化路径，给出流量来源与转化瓶颈的判断。
- **复刻配方**：将分析结论汇总为可执行的复刻配方，包含镜头拆分表、时间轴、文案与配乐建议、拍摄要点与剪辑参数。
- **人工复核**：所有自动生成的结论支持人工复核与修正，复核结果会保留记录，用于后续质量改进与规则迭代。

## 快速开始

前置要求：已安装 Docker 与 Docker Compose（v2）。

1. 克隆仓库并进入项目根目录：

   ```bash
   git clone <your-repo-url>
   cd douyin-video-analysis
   ```

2. 首次运行前准备环境变量文件。在项目根目录创建 `.env`（该文件已被 `.gitignore` 忽略，切勿提交）：

   ```bash
   # .env
   POSTGRES_URL=postgresql://<user>:<password>@postgres:5432/douyin
   REDIS_URL=redis://redis:6379/0
   ANALYSIS_MODEL_BASE_URL=https://your-model-endpoint.example.com/v1
   ANALYSIS_MODEL_API_KEY=<your-api-key>
   MAX_UPLOAD_SIZE_MB=200
   ```

   `ANALYSIS_MODEL_BASE_URL` 与 `ANALYSIS_MODEL_API_KEY` 需要由使用者自行填写，详见下方「配置说明」。

3. 启动全部服务：

   ```bash
   docker compose up -d --build
   ```

4. 验证服务状态：

   ```bash
   curl http://localhost:8000/health
   # {"status": "ok"}
   ```

5. 打开接口文档：<http://localhost:8000/docs>

6. 查看日志与停止服务：

   ```bash
   docker compose logs -f api worker
   docker compose down
   ```

## 配置说明

所有配置均通过环境变量注入，代码中不包含任何默认密钥。

| 环境变量 | 说明 | 是否必填 |
| --- | --- | --- |
| `POSTGRES_URL` | PostgreSQL 连接串（`postgresql://user:password@host:port/db`） | 是 |
| `REDIS_URL` | Redis 连接串（`redis://host:port/db`） | 是 |
| `ANALYSIS_MODEL_BASE_URL` | 分析模型服务的 `BASE_URL`，由用户自行配置 | 是 |
| `ANALYSIS_MODEL_API_KEY` | 分析模型服务的 `API_KEY`，由用户自行配置 | 是 |
| `MAX_UPLOAD_SIZE_MB` | 单个上传视频的大小上限（MB），默认 200 | 否 |
| `ALLOWED_VIDEO_EXTENSIONS` | 允许上传的视频扩展名，逗号分隔，默认 `mp4,mov,m4v,webm` | 否 |
| `CORS_ALLOW_ORIGINS` | 允许跨域访问的前端来源，逗号分隔，默认本地前端 | 否 |

### BASE_URL 与 API_KEY（首次运行设置）

- `BASE_URL`（即 `ANALYSIS_MODEL_BASE_URL`）与 `API_KEY`（即 `ANALYSIS_MODEL_API_KEY`）**不提供任何默认值**，必须由使用者在首次运行前自行配置。
- 首次运行请先创建 `.env` 文件并填入上述两项，再执行 `docker compose up -d --build`。
- 若缺少这两项配置，API 与 Worker 在启动时会直接报错并提示缺失的变量名，不会以空密钥静默运行。
- 如分析模型服务位于宿主机，可将 `BASE_URL` 指向 `http://host.docker.internal:<port>`（Linux 下需额外配置 `extra_hosts`）。
- 密钥仅保存在运行环境的 `.env` 或密钥管理系统中，请勿写入代码、镜像或提交至仓库。

## 项目结构

```
douyin-video-analysis/
├── README.md
├── docker-compose.yml
└── backend/
    ├── requirements.txt
    └── app/
        ├── __init__.py
        ├── main.py       # FastAPI app factory, health check, analyze stub
        └── config.py     # Settings loaded from environment variables
```

## 安全说明

- **仓库零密钥**：本仓库不包含任何 API Key、Token、数据库口令或私钥；所有敏感信息均从环境变量读取。
- `.env` 文件、本地数据目录与上传文件目录已加入 `.gitignore`，请勿强制提交。
- 提交代码前请自行检查是否携带密钥；如不慎泄露，请立即在对应平台轮换密钥，并清理 Git 历史。
- 上传文件仅用于分析用途，请确保你拥有相应视频的使用权，并遵守目标平台的服务条款与相关法律法规。

## 许可证说明

本项目暂定采用 MIT 许可证发布，正式 `LICENSE` 文件将在项目定稿后补充。在 `LICENSE` 文件加入仓库之前，请视为「保留所有权利」，未经许可不得用于商业分发。