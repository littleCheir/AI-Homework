# AgriKG-RAG：面向农业病虫害问答的检索增强与混合路径推理系统

本项目为华南农业大学《人工智能》选修课期末课程项目，基于纯本地零依赖架构实现**轻量级农业病虫害知识图谱 + 启发式 A\* 与 MCTS 混合多跳路径搜索 + TF-IDF 对比式特征校准与幻觉风险拦截**，并提供 **FastAPI 后端 + 原生 SVG 交互式知识图谱前端**，无需任何外部大模型 API Key 即可开箱运行。

## 核心特性

- **零依赖轻量级图谱引擎（`core/kg.py`）**：收录华南常见 6 类作物（水稻、荔枝、柑橘、番茄、玉米、香蕉）的病害、虫害、症状、环境诱因与防治措施，支持双向遍历、低资源方言/口语别名映射（如“谷瘟/稻瘟病”“禾虱/褐飞虱”“桂味/荔枝”“臭屁虫/荔枝蝽”）与字符二元重叠模糊实体链接。
- **混合多跳路径推理（`core/search.py`）**：结合启发式 **A\* 搜索**（高置信最短语义路径）与 **UCB1 蒙特卡洛树搜索 MCTS**（多样化多跳探索），并对双算法共识路径赋予增益加权。
- **特征校准与幻觉拦截（`core/rag_calibrator.py`）**：内置 BM25 单跳基线检索器、字符 N-gram TF-IDF 向量校准、跨作物难负例对比惩罚及幻觉风险检测（自动识别未收录概念、病虫害-药剂张冠李戴及无连通传播路径）。
- **可复现消融评测（`eval_experiments.py`）**：在 40 道多跳问答与幻觉陷阱测试集上对比 5 种模式（无图谱直答、Basic RAG、仅 A\*、仅 MCTS、混合+校准），自动生成汇总 JSON 与实验图表。
- **交互式演示界面（`static/index.html`）**：内置分层 SVG 知识图谱高亮、Top-K 证据路径排序、幻觉风险进度条、三模式同题实时对比与基准评测结果表。

## 目录结构

```text
agri_kg_rag_system/
├── app.py                  # FastAPI 后端服务入口
├── eval_experiments.py     # 40题对比与消融评测脚本（自动生成图表）
├── requirements.txt        # Python 依赖列表
├── core/
│   ├── __init__.py
│   ├── kg.py               # 知识图谱与低资源别名实体链接
│   ├── search.py           # A* 启发式搜索 / MCTS / 混合搜索
│   ├── rag_calibrator.py   # BM25 / 对比式特征校准 / 幻觉检测
│   └── engine.py           # 5模式统一推理引擎
├── data/
│   ├── agri_kg.json        # 农业病虫害知识图谱数据
│   └── eval_qa.json        # 40道多跳问答与幻觉陷阱评测集
├── results/                # 评测输出 JSON 与 PNG 图表
└── static/
    └── index.html          # 原生 HTML/CSS/SVG 交互式前端
```

## 快速启动

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行评测脚本（生成 results/benchmark_summary.json 与对比图表）
python eval_experiments.py

# 3. 启动 Web 服务
uvicorn app:app --reload --port 8000
```

打开浏览器访问 `http://127.0.0.1:8000` 即可使用。