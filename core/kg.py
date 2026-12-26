"""轻量级农业病虫害知识图谱结构与实体链接模块（无第三方图库依赖）。"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple


@dataclass
class Entity:
    id: str
    name: str
    type: str
    aliases: List[str] = field(default_factory=list)


@dataclass
class Edge:
    head: str
    relation: str
    tail: str
    weight: float
    desc: str
    reverse: bool = False

    def key(self) -> Tuple[str, str, str]:
        return (self.head, self.relation, self.tail)


def _char_bigrams(text: str) -> Set[str]:
    clean = re.sub(r"\s+", "", text.lower())
    if len(clean) < 2:
        return set(clean)
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


class AgriKnowledgeGraph:
    """支持双向遍历、方言别名映射与模糊实体链接的有向带权知识图谱。"""

    def __init__(self, json_path: str | Path) -> None:
        self.json_path = Path(json_path)
        self.entities: Dict[str, Entity] = {}
        self.relations: List[Edge] = []
        self.adj: Dict[str, List[Edge]] = defaultdict(list)
        self.metadata: Dict[str, str] = {}
        self._alias_index: Dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        data = json.loads(self.json_path.read_text(encoding="utf-8"))
        self.metadata = data.get("metadata", {})

        for item in data.get("entities", []):
            ent = Entity(
                id=item["id"],
                name=item["name"],
                type=item["type"],
                aliases=item.get("aliases", []),
            )
            self.entities[ent.id] = ent
            self._alias_index[ent.name] = ent.id
            for alias in ent.aliases:
                self._alias_index[alias] = ent.id

        for rel in data.get("relations", []):
            fwd = Edge(
                head=rel["head"],
                relation=rel["relation"],
                tail=rel["tail"],
                weight=float(rel.get("weight", 0.9)),
                desc=rel.get("desc", ""),
                reverse=False,
            )
            rev = Edge(
                head=rel["tail"],
                relation=f"逆:{rel['relation']}",
                tail=rel["head"],
                weight=max(0.5, float(rel.get("weight", 0.9)) - 0.04),
                desc=rel.get("desc", ""),
                reverse=True,
            )
            self.relations.append(fwd)
            self.adj[fwd.head].append(fwd)
            self.adj[rev.head].append(rev)

    def stats(self) -> Dict[str, int]:
        type_counts: Dict[str, int] = defaultdict(int)
        for ent in self.entities.values():
            type_counts[ent.type] += 1
        return {
            "num_entities": len(self.entities),
            "num_relations": len(self.relations),
            "entity_types": dict(type_counts),
        }

    def neighbors(self, entity_id: str) -> List[Edge]:
        return self.adj.get(entity_id, [])

    def degree(self, entity_id: str) -> int:
        return len(self.adj.get(entity_id, []))

    def entity_text(self, entity_id: str) -> str:
        ent = self.entities[entity_id]
        alias_str = " ".join(ent.aliases)
        return f"{ent.name} {ent.type} {alias_str}"

    def link_entities(self, query: str, top_k: int = 4) -> List[Tuple[str, float, str]]:
        """
        将自然语言问题链接到图谱实体。
        返回: [(entity_id, match_score, matched_term), ...]
        支持精确名称匹配、低资源方言/俗称别名匹配与字符二元重叠匹配。
        """
        q_norm = re.sub(r"\s+", "", query.lower())
        q_bigrams = _char_bigrams(q_norm)
        best: Dict[str, Tuple[float, str]] = {}

        # 1. 精确名称与别名子串匹配（按词长优先）
        for term, ent_id in sorted(self._alias_index.items(), key=lambda x: -len(x[0])):
            t_norm = term.lower()
            if len(t_norm) == 1:
                # 单字别名仅在明确语境词（如“禾”）下低冲突匹配
                if t_norm in q_norm:
                    score = 0.72
                    if ent_id not in best or score > best[ent_id][0]:
                        best[ent_id] = (score, term)
                continue
            if t_norm in q_norm:
                is_canonical = term == self.entities[ent_id].name
                score = 1.0 if is_canonical else 0.94
                # 长词更具体，微调区分度
                score += min(0.05, len(t_norm) * 0.008)
                if ent_id not in best or score > best[ent_id][0]:
                    best[ent_id] = (score, term)

        # 2. 对未命中的实体做字符二元重叠召回（应对口语省略或错别字）
        for ent_id, ent in self.entities.items():
            if ent_id in best:
                continue
            for term in [ent.name] + ent.aliases:
                t_bi = _char_bigrams(term)
                if not t_bi:
                    continue
                inter = len(q_bigrams & t_bi)
                if inter == 0:
                    continue
                recall = inter / len(t_bi)
                if recall >= 0.45:
                    score = 0.40 + 0.42 * recall
                    if ent_id not in best or score > best[ent_id][0]:
                        best[ent_id] = (score, term)

        ranked = [
            (eid, round(sc, 4), matched)
            for eid, (sc, matched) in sorted(best.items(), key=lambda x: -x[1][0])
        ]
        return ranked[:top_k]

    def has_direct_or_short_path(self, src_id: str, dst_id: str, max_hops: int = 2) -> bool:
        """检查两个实体在给定跳数内是否存在连通路径。"""
        if src_id == dst_id:
            return True
        frontier = {src_id}
        visited = {src_id}
        for _ in range(max_hops):
            nxt = set()
            for node in frontier:
                for edge in self.adj.get(node, []):
                    if edge.tail == dst_id:
                        return True
                    if edge.tail not in visited:
                        visited.add(edge.tail)
                        nxt.add(edge.tail)
            frontier = nxt
        return False

    def export_full_graph(self) -> Dict:
        return {
            "metadata": self.metadata,
            "stats": self.stats(),
            "nodes": [
                {
                    "id": e.id,
                    "name": e.name,
                    "type": e.type,
                    "aliases": e.aliases,
                    "degree": self.degree(e.id),
                }
                for e in self.entities.values()
            ],
            "edges": [
                {
                    "source": r.head,
                    "target": r.tail,
                    "relation": r.relation,
                    "weight": r.weight,
                    "desc": r.desc,
                }
                for r in self.relations
            ],
        }
