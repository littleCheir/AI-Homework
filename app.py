"""FastAPI 后端服务：提供知识图谱查询、多跳问答推理、模式对比与评测数据接口。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from core.engine import AgriRAGReasoningEngine

BASE_DIR = Path(__file__).resolve().parent
KG_PATH = BASE_DIR / "data" / "agri_kg.json"
EVAL_SUMMARY_PATH = BASE_DIR / "results" / "benchmark_summary.json"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="AgriKG-RAG 农业病虫害多跳推理问答系统",
    description="基于启发式 A* + MCTS 混合路径搜索与对比式特征校准的零依赖本地推理系统",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = AgriRAGReasoningEngine(KG_PATH)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="用户农业病虫害问题")
    mode: str = Field(
        default="hybrid_calibrated",
        description="direct_baseline | basic_rag | astar_only | mcts_only | hybrid_calibrated",
    )
    max_hops: int = Field(default=3, ge=1, le=4)
    top_k: int = Field(default=5, ge=1, le=10)


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=1)
    max_hops: int = Field(default=3, ge=1, le=4)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/graph")
def get_graph():
    return engine.kg.export_full_graph()


@app.get("/api/entities")
def get_entities(entity_type: Optional[str] = None):
    items = [
        {"id": e.id, "name": e.name, "type": e.type, "aliases": e.aliases}
        for e in engine.kg.entities.values()
        if entity_type is None or e.type == entity_type
    ]
    return {"count": len(items), "entities": items}


@app.post("/api/ask")
def ask_question(req: AskRequest):
    return engine.answer(
        query=req.query.strip(),
        mode=req.mode,
        max_hops=req.max_hops,
        top_k=req.top_k,
    )


@app.post("/api/compare")
def compare_modes(req: CompareRequest):
    q = req.query.strip()
    return {
        "query": q,
        "direct_baseline": engine.answer(q, mode="direct_baseline", max_hops=req.max_hops, top_k=3),
        "basic_rag": engine.answer(q, mode="basic_rag", max_hops=req.max_hops, top_k=4),
        "hybrid_calibrated": engine.answer(q, mode="hybrid_calibrated", max_hops=req.max_hops, top_k=5),
    }


@app.get("/api/eval")
def get_eval_summary():
    if EVAL_SUMMARY_PATH.exists():
        return JSONResponse(json.loads(EVAL_SUMMARY_PATH.read_text(encoding="utf-8")))
    return JSONResponse({"error": "尚未生成评测结果，请先运行 python eval_experiments.py"}, status_code=404)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
