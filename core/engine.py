"""统一问答推理引擎：支持 5 种消融与对比模式（无图谱基线、Basic RAG、A*、MCTS、混合校准）。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .kg import AgriKnowledgeGraph
from .rag_calibrator import BM25TripleRetriever, ContrastiveCalibrator
from .search import (
    ReasoningPath,
    astar_search_paths,
    hybrid_search_paths,
    infer_target_intents,
    mcts_search_paths,
)


class AgriRAGReasoningEngine:
    """农业病虫害检索增强与混合路径推理统一引擎。"""

    def __init__(self, kg_path: str | Path) -> None:
        self.kg = AgriKnowledgeGraph(kg_path)
        self.bm25 = BM25TripleRetriever(self.kg)
        self.calibrator = ContrastiveCalibrator(self.kg)

    def _synthesize_answer(
        self,
        query: str,
        paths: Sequence[ReasoningPath],
        risk_info: Dict,
        linked_entities: Sequence,
        mode: str,
    ) -> str:
        if risk_info.get("is_unsupported") and mode == "hybrid_calibrated":
            reason_txt = "；".join(risk_info.get("reasons", []))
            fallback_tips = []
            for eid, sc, _ in linked_entities:
                ent = self.kg.entities[eid]
                if ent.type in ("病害", "虫害"):
                    related = [
                        f"{e.relation}：{self.kg.entities[e.tail].name}（{e.desc}）"
                        for e in self.kg.neighbors(eid)
                        if not e.reverse and e.relation in ("推荐防治", "环境诱发", "典型症状")
                    ]
                    if related:
                        fallback_tips.append(f"关于【{ent.name}】的已验证知识：" + "；".join(related[:2]))
            tip_block = "\n".join(fallback_tips) if fallback_tips else "建议补充具体作物名称、症状或参考农业农村部门权威防治指南。"
            return (
                f"⚠️ 幻觉拦截提示：缺乏证据支撑该说法，无法直接给出肯定结论（{reason_txt}）。\n"
                f"依据图谱未收录或路径不匹配原则，已阻断无依据生成。\n{tip_block}"
            )

        if not paths:
            return "未在知识图谱中检索到相关证据，请尝试补充作物或病虫害名称。"

        lines: List[str] = []
        primary_facts: List[str] = []
        seen_desc = set()
        for p in paths[:3]:
            for e in p.edges:
                if e.desc and e.desc not in seen_desc:
                    seen_desc.add(e.desc)
                    primary_facts.append(
                        f"• {self.kg.entities[e.head].name} —[{e.relation}]→ {self.kg.entities[e.tail].name}：{e.desc}"
                    )

        lead_nodes = []
        for p in paths[:2]:
            for nid in p.nodes:
                name = self.kg.entities[nid].name
                if name not in lead_nodes:
                    lead_nodes.append(name)

        lines.append(f"基于知识图谱多跳推理，涉及核心实体：{'、'.join(lead_nodes[:5])}。")
        lines.extend(primary_facts[:5])
        if risk_info.get("risk_score", 0.0) >= 0.35 and mode == "hybrid_calibrated":
            lines.append("（注：当前置信度中等，建议结合田间实际症状进一步核实。）")
        return "\n".join(lines)

    def answer(
        self,
        query: str,
        mode: str = "hybrid_calibrated",
        max_hops: int = 3,
        top_k: int = 5,
        override_starts: Optional[List[str]] = None,
    ) -> Dict:
        """
        mode 可选:
          - "direct_baseline": 无图谱直答基线（模拟无外部证据的通用模板/关键词猜测）
          - "basic_rag": 仅 BM25 单跳三元组检索
          - "astar_only": 仅 A* 启发式路径搜索（无对比式重排与幻觉拦截）
          - "mcts_only": 仅 MCTS 路径探索（无对比式重排与幻觉拦截）
          - "hybrid_calibrated": 本文完整方法（A*+MCTS 混合搜索 + 特征校准对比重排 + 幻觉风险拦截）
        """
        t0 = time.perf_counter()
        linked = self.kg.link_entities(query, top_k=4)
        start_ids = (
            override_starts
            if override_starts is not None
            else [eid for eid, sc, _ in linked if sc >= 0.60]
        )
        intents = infer_target_intents(query)
        q_vec = self.calibrator.query_vec(query)
        node_sim_fn = lambda nid: self.calibrator.node_similarity(q_vec, nid)

        paths: List[ReasoningPath] = []
        risk_info: Dict = {
            "is_unsupported": False,
            "risk_score": 0.45,
            "confidence": 0.55,
            "reasons": [],
        }

        if mode == "direct_baseline":
            # 模拟无检索约束的纯参数化模型：易在未知/错配问题上盲目自信产生幻觉
            if linked:
                ent = self.kg.entities[linked[0][0]]
                answer_text = f"根据一般经验判断，关于{ent.name}的描述在特定条件下可能是有效的，建议结合常见药剂进行处理。"
            else:
                answer_text = "根据一般经验判断，建议采用常规广谱杀菌剂或生物防治方法进行统一处理。"
            risk_info = {
                "is_unsupported": False,
                "risk_score": 0.62,
                "confidence": 0.38,
                "reasons": ["无图谱与检索证据锚定"],
            }

        elif mode == "basic_rag":
            bm25_hits = self.bm25.retrieve(query, top_k=top_k)
            for idx, score in bm25_hits:
                edge = self.kg.relations[idx]
                paths.append(
                    ReasoningPath(
                        nodes=[edge.head, edge.tail],
                        edges=[edge],
                        raw_score=min(1.0, score / 12.0),
                        calibrated_score=round(min(1.0, score / 12.0), 4),
                        source="bm25",
                    )
                )
            answer_text = self._synthesize_answer(query, paths, risk_info, linked, mode)

        elif mode == "astar_only":
            paths = astar_search_paths(
                self.kg, start_ids, node_sim_fn, intents, max_hops=max_hops, top_k=top_k
            )
            for p in paths:
                p.calibrated_score = round(p.raw_score, 4)
            risk_info["confidence"] = round(paths[0].raw_score, 3) if paths else 0.1
            risk_info["risk_score"] = round(1.0 - risk_info["confidence"], 3)
            answer_text = self._synthesize_answer(query, paths, risk_info, linked, mode)

        elif mode == "mcts_only":
            paths = mcts_search_paths(
                self.kg, start_ids, node_sim_fn, intents, max_hops=max_hops, top_k=top_k
            )
            for p in paths:
                p.calibrated_score = round(p.raw_score, 4)
            risk_info["confidence"] = round(paths[0].raw_score, 3) if paths else 0.1
            risk_info["risk_score"] = round(1.0 - risk_info["confidence"], 3)
            answer_text = self._synthesize_answer(query, paths, risk_info, linked, mode)

        else:  # hybrid_calibrated
            raw_paths = hybrid_search_paths(
                self.kg, start_ids, node_sim_fn, intents, max_hops=max_hops, top_k=max(8, top_k)
            )
            paths = self.calibrator.rerank(query, raw_paths, linked, intents)[:top_k]
            risk_info = self.calibrator.assess_hallucination_risk(query, linked, paths)
            answer_text = self._synthesize_answer(query, paths, risk_info, linked, mode)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 提取用于前端高亮的节点与边 ID
        highlight_nodes = []
        highlight_edges = []
        for p in paths[:2]:
            for nid in p.nodes:
                if nid not in highlight_nodes:
                    highlight_nodes.append(nid)
            for e in p.edges:
                edge_pair = {"source": e.head, "target": e.tail, "relation": e.relation}
                if edge_pair not in highlight_edges:
                    highlight_edges.append(edge_pair)

        return {
            "query": query,
            "mode": mode,
            "intents": intents,
            "linked_entities": [
                {
                    "id": eid,
                    "name": self.kg.entities[eid].name,
                    "type": self.kg.entities[eid].type,
                    "score": sc,
                    "matched_term": term,
                }
                for eid, sc, term in linked
            ],
            "answer": answer_text,
            "paths": [p.to_dict(self.kg) for p in paths],
            "hallucination_guard": risk_info,
            "highlight": {
                "nodes": highlight_nodes,
                "edges": highlight_edges,
            },
            "latency_ms": latency_ms,
        }
