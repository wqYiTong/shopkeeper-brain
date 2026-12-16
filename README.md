# 掌柜智库 · Shopkeeper Brain

**把几百页的产品手册变成能对话的知识库。**

上传一份 PDF，系统自动解析图文、切片、生成向量并入库；之后用自然语言提问，它会找到最相关的原文片段，让大模型基于原文回答——而不是凭空编造。

---

## 它解决什么问题

| 痛点 | 传统做法 | 本项目的做法 |
|---|---|---|
| 手册几百页，翻起来慢 | Ctrl+F 关键词搜 | 语义检索，问「怎么防止烫伤」也能命中 |
| 图里的信息搜不到 | 图片对搜索不可见 | 先让视觉模型把图翻译成文字，再参与检索 |
| 答案散落在多处 | 人工拼凑 | RRF 融合多路召回，再用精排模型挑出最相关的几段 |
| 大模型瞎编 | 无依据生成 | 强制「只根据检索到的原文回答」 |

---

## 系统架构

### 导入流水线（离线，一次性）

```
 PDF / Markdown
       │
       ▼
 ┌─────────────┐   MinerU 云端解析：PDF → Markdown + 抽取图片
 │ node_entry  │  判断输入类型，决定走哪条分支
 └─────────────┘
       │
       ▼
 ┌──────────────┐  PDF 转 Markdown（云端 MinerU API）
 │node_pdf_to_md│
 └──────────────┘
       │
       ▼
 ┌─────────────┐   ① 视觉模型给每张图生成中文描述
 │ node_md_img │   ② 图片上传 MinIO，拿到可访问外链
 └─────────────┘   ③ 把 Markdown 里的图片语法替换成「描述 + 外链」
       │
       ▼
 ┌────────────────────┐  按标题层级切块，过长的再二次切分
 │node_document_split │  每块补上归属信息（文档名 / 父标题 / 序号）
 └────────────────────┘
       │
       ▼
 ┌──────────────────────────┐  大模型识别「这篇文档讲的是什么产品」
 │node_item_name_recognition│  结果回填到每个切片，让切片自包含
 └──────────────────────────┘
       │
       ▼
 ┌──────────────────┐  BGE-M3 生成两种向量：
 │node_bge_embedding│    稠密向量（语义相似）+ 稀疏向量（关键词权重）
 └──────────────────┘
       │
       ▼
 ┌────────────────────┐  写入 Milvus；同一产品重复导入时先删旧数据
 │node_import_milvus  │
 └────────────────────┘
       │
       ▼
    Milvus（向量库）
```

### 检索流水线（在线，实时）

```
 用户提问
    │
    ▼
 主体确认 ── 判断问的是哪个产品，缩小检索范围
    │
    ▼
 双路召回 ── 稠密向量（语义） + 稀疏向量（关键词），各自取 Top-N
    │
    ├── HyDE：先让模型「假设一个答案」，用答案去检索
    └── MCP：本地查不到时，走联网搜索兜底
    │
    ▼
 RRF 融合 ── 把多路结果按排名融合成一个列表（不依赖分数尺度，稳健）
    │
    ▼
 交叉编码器精排 ── 逐个「精读」候选片段，重新打分排序
    │
    ▼
 答案生成 ── 只根据选中的片段作答，流式输出（SSE）
```

---

## 技术栈

| 层次 | 技术 | 作用 |
|---|---|---|
| 工作流编排 | **LangGraph** | 把节点串成有状态的有向图，支持条件分支 |
| 文档解析 | **MinerU**（云端 API） | PDF → Markdown，保留标题层级和图片 |
| 大模型 | **DeepSeek**（OpenAI 兼容） | 图片理解、主体识别、答案生成 |
| 向量模型 | **BGE-M3** | 同时输出稠密 + 稀疏向量，支持混合检索 |
| 重排序 | **bge-reranker-large** | 交叉编码器精排 |
| 向量数据库 | **Milvus** | 存切片与向量，支持稠密/稀疏混合检索 |
| 对象存储 | **MinIO** | 存文档里的图片，提供可访问 URL |
| 文档数据库 | **MongoDB** | 存问答历史 |
| 包管理 | **uv** | 依赖管理与虚拟环境 |

---

## 关键设计取舍

**为什么要把图片描述写进 Markdown？**
切片是按文本切的。如果图片只是 `![](images/x.jpg)`，这块内容对检索毫无价值；让视觉模型先描述一遍，图片里的「高温危险，禁止触摸」就成了可检索的文字。

**为什么要识别「文档主体」？**
同一个产品的手册可能分多册。重复导入时要能幂等地删掉旧数据，检索时也能按产品过滤——这需要一个文档级的主语，而不是靠文件名猜。

**为什么要稠密 + 稀疏两种向量？**
稠密向量擅长「意思相近」，但会漏掉型号、编号这类精确词；稀疏向量正好补上。两路一起召回，再融合。

**为什么召回之后还要重排？**
向量检索快但粗（只看整体相似度）；交叉编码器把「问题 + 候选片段」一起读一遍，判断更准，但慢。所以先用前者粗筛，再用后者精排。

---

## 目录结构

```
shopkeeper-brain/
├── common/
│   ├── config/                  # 各服务的配置读取（从 .env 读）
│   ├── logging/                 # 统一日志 + node_log/step_log 装饰器
│   └── prompt/                  # 提示词模板
├── processor/
│   ├── import_processor/        # 导入流水线
│   │   ├── state.py             # 全流程共享的状态定义
│   │   ├── main_graph.py        # 导入主图（7 个节点串联）
│   │   └── nodes/               # 7 个业务节点
│   └── query_processor/         # 检索流水线（后续实现）
├── utils/                       # 工具层（路径、客户端、格式化）
├── test/                        # 验证脚本，一章一个
├── doc/                         # 测试用文档
└── pyproject.toml
```

---

## 快速开始

### 环境要求

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Docker（跑 Milvus / MinIO / MongoDB）

### 安装

```powershell
git clone <本仓库地址>
cd shopkeeper-brain
uv sync
```

### 配置

复制 `.env.example` 为 `.env`，填入：

| 配置项 | 说明 |
|---|---|
| `MINERU_API_TOKEN` | [mineru.net](https://mineru.net/apiManage/token) 申请 |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` | 大模型服务（默认 DeepSeek） |
| `MINIO_*` / `MILVUS_URL` / `MONGO_URL` | 本地中间件地址 |

### 启动中间件

```powershell
# 在 WSL 里
cd /home/ubuntu/code/milvus && docker compose up -d
# 等 Milvus 就绪
docker inspect --format "{{.State.Health.Status}}" milvus-standalone
```

### 验证骨架

```powershell
.venv\Scripts\python.exe -m test.test_01_import_main_graph
```

预期：三种输入各走一遍，PRINT 出各自的节点路线 + 一张 ASCII 流程图。

---

## 开发状态

| 模块 | 状态 |
|---|---|
| 项目骨架（状态定义 + 主图 + 7 个节点空壳）
| `node_entry` 入口节点 
| `node_pdf_to_md` PDF 转 Markdown 
| `node_md_img` 图片处理 
| `node_document_split` 文档切片 
| `node_item_name_recognition` 主体识别 
| `node_bge_embedding` 向量化 
| `node_import_milvus` 写入向量库 
| 检索流水线（7 个节点） 
| Web 服务（导入 / 问答接口） 

---

## 命名约定
| ⏳ 待实现 |
- 节点文件：`node_<做什么>.py`，函数名与文件名一致
- 节点内部按 `step_1 / step_2 / ...` 拆分，每步用 `@step_log` 包住，日志里能看到每步耗时
- 状态字段：谁写谁读都写在 `state.py` 的注释里

---
