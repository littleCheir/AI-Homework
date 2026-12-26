"""多跳路径推理搜索模块：启发式 A* 搜索、蒙特卡洛树搜索 (MCTS) 及混合搜索策略。"""
from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .kg import AgriKnowledgeGraph, Edge


@dataclass
class ReasoningPath:
    """一条带评分的知识图谱多跳推理路径。"""

    nodes: List[str]
    edges: List[Edge]
    raw_score: float
    source: str  # "astar" | "mcts" | "hybrid"
    calibrated_score: float = 0.0

    @property
    def hop_count(self) -> int:
        return len(self.edges)

    def signature(self) -> Tuple[str, ...]:
        return tuple(self.nodes)

    def format_text(self, kg: AgriKnowledgeGraph) -> str:
        if not self.edges:
            return kg.entities[self.nodes[0]].name if self.nodes else ""
        parts = [kg.entities[self.nodes[0]].name]
        for edge in self.edges:
            parts.append(f" --[{edge.relation}]--> {kg.entities[edge.tail].name}")
        return "".join(parts)

    def to_dict(self, kg: AgriKnowledgeGraph) -> Dict:
        return {
            "source": self.source,
            "hops": self.hop_count,
            "raw_score": round(self.raw_score, 4),
            "calibrated_score": round(self.calibrated_score, 4),
            "text": self.format_text(kg),
            "nodes": [
                {
                    "id": nid,
                    "name": kg.entities[nid].name,
                    "type": kg.entities[nid].type,
                }
                for nid in self.nodes
            ],
            "edges": [
                {
                    "source": e.head,
                    "target": e.tail,
                    "relation": e.relation,
                    "weight": e.weight,
                    "desc": e.desc,
                    "reverse": e.reverse,
                }
                for e in self.edges
            ],
        }


def _heuristic_edge_utility(
    edge: Edge,
    kg: AgriKnowledgeGraph,
    node_sim_fn: Callable[[str], float],
    target_intents: Sequence[str],
) -> float:
    """结合语义相似度、边置信权重与问题意图关系的局部启发式效用。"""
    tail_ent = kg.entities[edge.tail]
    sem = node_sim_fn(edge.tail)
    intent_bonus = 0.14 if tail_ent.type in target_intents else 0.0
    if "症状" in target_intents and "症状" in edge.relation:
        intent_bonus += 0.10
    if "防治措施" in target_intents and "防治" in edge.relation:
        intent_bonus += 0.12
    if "病害" in target_intents and tail_ent.type in ("病害", "虫害"):
        intent_bonus += 0.06
    return edge.weight * 0.45 + sem * 0.45 + intent_bonus


def infer_target_intents(query: str) -> List[str]:
    """根据问句关键词推断期望推理目标节点类型。"""
    intents: List[str] = []
    if any(k in query for k in ("防治", "治疗", "打药", "喷药", "药剂", "怎么治", "治理", "控制", "保护", "改良")):
        intents.append("防治措施")
    if any(k in query for k in ("症状", "特征", "表现", "病斑", "什么样")):
        intents.append("症状")
    if any(k in query for k in ("传播", "诱发", "引起", "什么病", "哪种病", "什么虫", "害虫", "病毒病", "病害")):
        intents.extend(["病害", "虫害"])
    if any(k in query for k in ("天气", "环境", "气候", "原因", "诱因", "关系")):
        intents.append("环境诱因")
    if not intents:
        intents = ["病害", "虫害", "防治措施", "症状"]
    return list(dict.fromkeys(intents))


def astar_search_paths(
    kg: AgriKnowledgeGraph,
    start_entities: Sequence[str],
    node_sim_fn: Callable[[str], float],
    target_intents: Sequence[str],
    max_hops: int = 3,
    top_k: int = 6,
    max_expansions: int = 120,
) -> List[ReasoningPath]:
    """
    启发式 A* 多跳路径搜索。
    代价函数 g(n): 路径累计负对数转移置信度 + 跳数惩罚；
    启发函数 h(n): 节点与问题的语义距离 + 意图匹配奖励。
    """
    pq: List[Tuple[float, float, int, List[str], List[Edge]]] = []
    counter = 0
    for sid in start_entities:
        if sid not in kg.entities:
            continue
        h0 = 1.0 - node_sim_fn(sid)
        heapq.heappush(pq, (h0, 0.0, counter, [sid], []))
        counter += 1

    candidates: Dict[Tuple[str, ...], ReasoningPath] = {}
    expansions = 0

    while pq and expansions < max_expansions:
        f_val, g_val, _, nodes, edges = heapq.heappop(pq)
        expansions += 1
        curr = nodes[-1]

        if edges:
            # 路径平均效用得分（更高越好）
            avg_sim = sum(node_sim_fn(nid) for nid in nodes[1:]) / len(nodes[1:])
            avg_w = sum(e.weight for e in edges) / len(edges)
            end_type = kg.entities[curr].type
            intent_hit = 0.16 if end_type in target_intents else 0.0
            score = 0.42 * avg_w + 0.42 * avg_sim + intent_hit - 0.03 * max(0, len(edges) - 1)
            sig = tuple(nodes)
            if sig not in candidates or score > candidates[sig].raw_score:
                candidates[sig] = ReasoningPath(
                    nodes=list(nodes),
                    edges=list(edges),
                    raw_score=score,
                    source="astar",
                )

        if len(edges) >= max_hops:
            continue

        for edge in kg.neighbors(curr):
            if edge.tail in nodes:
                continue
            step_cost = (1.05 - edge.weight) + 0.18
            util = _heuristic_edge_utility(edge, kg, node_sim_fn, target_intents)
            new_g = g_val + step_cost
            new_h = max(0.0, 0.95 - util)
            heapq.heappush(
                pq,
                (new_g + new_h, new_g, counter, nodes + [edge.tail], edges + [edge]),
            )
            counter += 1

    ranked = sorted(candidates.values(), key=lambda p: -p.raw_score)
    return ranked[:top_k]


@dataclass
class _MCTSNode:
    entity_id: str
    nodes: List[str]
    edges: List[Edge]
    parent: Optional["_MCTSNode"] = None
    children: List["_MCTSNode"] = field(default_factory=list)
    visits: int = 0
    total_reward: float = 0.0
    untried_edges: Optional[List[Edge]] = None

    @property
    def q_value(self) -> float:
        return self.total_reward / self.visits if self.visits > 0 else 0.0


def mcts_search_paths(
    kg: AgriKnowledgeGraph,
    start_entities: Sequence[str],
    node_sim_fn: Callable[[str], float],
    target_intents: Sequence[str],
    max_hops: int = 3,
    simulations: int = 90,
    exploration_c: float = 0.85,
    top_k: int = 6,
    seed: int = 42,
) -> List[ReasoningPath]:
    """
    基于 UCB1 选择策略的蒙特卡洛树搜索 (MCTS)，用于探索多样化的多跳推理证据路径。
    """
    rng = random.Random(seed)
    valid_starts = [s for s in start_entities if s in kg.entities]
    if not valid_starts:
        return []

    collected: Dict[Tuple[str, ...], ReasoningPath] = {}

    def _evaluate_path(nodes: List[str], edges: List[Edge]) -> float:
        if not edges:
            return 0.0
        avg_w = sum(e.weight for e in edges) / len(edges)
        avg_sim = sum(node_sim_fn(n) for n in nodes[1:]) / len(nodes[1:])
        type_set = {kg.entities[n].type for n in nodes}
        coverage = sum(1 for t in target_intents if t in type_set) / max(1, len(target_intents))
        end_bonus = 0.12 if kg.entities[nodes[-1]].type in target_intents else 0.0
        return 0.35 * avg_w + 0.35 * avg_sim + 0.22 * coverage + end_bonus

    def _ucb1(child: _MCTSNode, parent_visits: int) -> float:
        if child.visits == 0:
            return float("inf")
        return child.q_value + exploration_c * math.sqrt(math.log(max(1, parent_visits)) / child.visits)

    per_start = max(25, simulations // len(valid_starts))
    for sid in valid_starts:
        root = _MCTSNode(entity_id=sid, nodes=[sid], edges=[])
        for _ in range(per_start):
            node = root
            # 1. Selection
            while node.edges.__len__() < max_hops:
                if node.untried_edges is None:
                    node.untried_edges = [
                        e for e in kg.neighbors(node.entity_id) if e.tail not in node.nodes
                    ]
                    rng.shuffle(node.untried_edges)
                if node.untried_edges:
                    break
                if not node.children:
                    break
                node = max(node.children, key=lambda c: _ucb1(c, node.visits))

            # 2. Expansion
            if node.untried_edges and len(node.edges) < max_hops:
                edge = node.untried_edges.pop()
                child = _MCTSNode(
                    entity_id=edge.tail,
                    nodes=node.nodes + [edge.tail],
                    edges=node.edges + [edge],
                    parent=node,
                )
                node.children.append(child)
                node = child

            # 3. Rollout（轻度启发式随机游走）
            sim_nodes = list(node.nodes)
            sim_edges = list(node.edges)
            while len(sim_edges) < max_hops:
                avail = [e for e in kg.neighbors(sim_nodes[-1]) if e.tail not in sim_nodes]
                if not avail:
                    break
                weights = [
                    max(0.05, _heuristic_edge_utility(e, kg, node_sim_fn, target_intents))
                    for e in avail
                ]
                chosen = rng.choices(avail, weights=weights, k=1)[0]
                sim_nodes.append(chosen.tail)
                sim_edges.append(chosen)

            reward = _evaluate_path(sim_nodes, sim_edges)

            # 记录当前树节点路径和模拟路径
            for p_nodes, p_edges in ((node.nodes, node.edges), (sim_nodes, sim_edges)):
                if not p_edges:
                    continue
                sig = tuple(p_nodes)
                p_score = _evaluate_path(p_nodes, p_edges)
                if sig not in collected or p_score > collected[sig].raw_score:
                    collected[sig] = ReasoningPath(
                        nodes=list(p_nodes),
                        edges=list(p_edges),
                        raw_score=p_score,
                        source="mcts",
                    )

            # 4. Backpropagation
            back = node
            while back is not None:
                back.visits += 1
                back.total_reward += reward
                back = back.parent

    ranked = sorted(collected.values(), key=lambda p: -p.raw_score)
    return ranked[:top_k]


def hybrid_search_paths(
    kg: AgriKnowledgeGraph,
    start_entities: Sequence[str],
    node_sim_fn: Callable[[str], float],
    target_intents: Sequence[str],
    max_hops: int = 3,
    top_k: int = 8,
) -> List[ReasoningPath]:
    """
    混合推理路径搜索：融合 A* 的高置信启发式最短路径与 MCTS 的多样化多跳探索路径。
    """
    astar_paths = astar_search_paths(
        kg, start_entities, node_sim_fn, target_intents, max_hops=max_hops, top_k=top_k
    )
    mcts_paths = mcts_search_paths(
        kg, start_entities, node_sim_fn, target_intents, max_hops=max_hops, top_k=top_k
    )

    merged: Dict[Tuple[str, ...], ReasoningPath] = {}
    for p in astar_paths:
        merged[p.signature()] = p

    for p in mcts_paths:
        sig = p.signature()
        if sig in merged:
            # 两种算法共同命中的路径给予共识增益
            merged[sig].raw_score = min(1.0, max(merged[sig].raw_score, p.raw_score) + 0.08)
            merged[sig].source = "hybrid"
        else:
            merged[sig] = p

    return sorted(merged.values(), key=lambda x: -x.raw_score)[:top_k]
