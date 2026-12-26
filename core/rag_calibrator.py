"""检索增强与幻觉抑制模块：BM25基线检索、字符N-gram语义向量校准、对比式重排与幻觉风险评估。"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

from .kg import AgriKnowledgeGraph
from .search import ReasoningPath


def tokenize_zh(text: str) -> List[str]:
    """轻量级中文分词（无外部分词库依赖）：保留英文词 + 中文单字与二元语法。"""
    clean = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text.lower()).strip()
    tokens: List[str] = []
    for seg in clean.split():
        if re.fullmatch(r"[a-z0-9_]+", seg):
            tokens.append(seg)
        else:
            chars = list(seg)
            tokens.extend(chars)
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


class CharTFIDFVectorizer:
    """轻量级 TF-IDF 余弦相似度编码器，用于零依赖语义特征校准。"""

    def __init__(self, corpus: Sequence[str]) -> None:
        self.idf: Dict[str, float] = {}
        n = max(1, len(corpus))
        df: Counter[str] = Counter()
        for doc in corpus:
            for tok in set(tokenize_zh(doc)):
                df[tok] += 1
        for tok, freq in df.items():
            self.idf[tok] = math.log((n + 1.0) / (freq + 1.0)) + 1.0

    def encode(self, text: str) -> Dict[str, float]:
        toks = tokenize_zh(text)
        if not toks:
            return {}
        tf = Counter(toks)
        total = float(len(toks))
        vec: Dict[str, float] = {}
        for tok, cnt in tf.items():
            if tok in self.idf:
                vec[tok] = (cnt / total) * self.idf[tok]
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    @staticmethod
    def cosine(v1: Dict[str, float], v2: Dict[str, float]) -> float:
        if not v1 or not v2:
            return 0.0
        if len(v1) > len(v2):
            v1, v2 = v2, v1
        return sum(val * v2.get(tok, 0.0) for tok, val in v1.items())


class BM25TripleRetriever:
    """基础 BM25 单跳三元组检索器（作为 Basic RAG 对照基线）。"""

    def __init__(self, kg: AgriKnowledgeGraph, k1: float = 1.5, b: float = 0.75) -> None:
        self.kg = kg
        self.k1 = k1
        self.b = b
        self.docs: List[str] = []
        self.doc_tokens: List[List[str]] = []
        self.doc_lens: List[int] = []
        self.df: Counter[str] = Counter()

        for edge in kg.relations:
            h_txt = kg.entity_text(edge.head)
            t_txt = kg.entity_text(edge.tail)
            doc = f"{h_txt} {edge.relation} {t_txt} {edge.desc}"
            toks = tokenize_zh(doc)
            self.docs.append(doc)
            self.doc_tokens.append(toks)
            self.doc_lens.append(len(toks))
            for tok in set(toks):
                self.df[tok] += 1

        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.n_docs = len(self.docs)

    def retrieve(self, query: str, top_k: int = 4) -> List[Tuple[int, float]]:
        q_toks = tokenize_zh(query)
        scores: List[Tuple[int, float]] = []
        for idx, d_toks in enumerate(self.doc_tokens):
            tf = Counter(d_toks)
            dl = self.doc_lens[idx]
            s = 0.0
            for tok in q_toks:
                if tok not in tf:
                    continue
                df_t = self.df.get(tok, 0)
                idf = math.log((self.n_docs - df_t + 0.5) / (df_t + 0.5) + 1.0)
                denom = tf[tok] + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                s += idf * (tf[tok] * (self.k1 + 1.0)) / denom
            if s > 0:
                scores.append((idx, s))
        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]


class ContrastiveCalibrator:
    """
    小样本特征校准与对比式检索重排器：
    - 基于查询与路径文本的 TF-IDF 余弦相似度做特征校准
    - 引入难负例对比惩罚（压制无关作物/无依据防治药剂路径）
    - 综合实体覆盖度、图谱连通性及矛盾药剂检测输出幻觉风险评分
    """

    UNSUPPORTED_CONCEPTS = (
        "青霉素", "基因编辑", "苹果腐烂病", "葡萄黑痘病", "阿莫西林", "头孢", "万能药"
    )

    def __init__(self, kg: AgriKnowledgeGraph) -> None:
        self.kg = kg
        corpus = [kg.entity_text(eid) for eid in kg.entities]
        corpus.extend(
            f"{kg.entity_text(e.head)} {e.relation} {kg.entity_text(e.tail)} {e.desc}"
            for e in kg.relations
        )
        self.vectorizer = CharTFIDFVectorizer(corpus)
        self.entity_vecs: Dict[str, Dict[str, float]] = {
            eid: self.vectorizer.encode(kg.entity_text(eid)) for eid in kg.entities
        }
        self.edge_vecs: Dict[Tuple[str, str, str], Dict[str, float]] = {
            e.key(): self.vectorizer.encode(
                f"{kg.entity_text(e.head)} {e.relation} {kg.entity_text(e.tail)} {e.desc}"
            )
            for e in kg.relations
        }

    def query_vec(self, query: str) -> Dict[str, float]:
        return self.vectorizer.encode(query)

    def node_similarity(self, q_vec: Dict[str, float], entity_id: str) -> float:
        return self.vectorizer.cosine(q_vec, self.entity_vecs.get(entity_id, {}))

    def rerank(
        self,
        query: str,
        paths: List[ReasoningPath],
        linked_entities: Sequence[Tuple[str, float, str]],
        target_intents: Sequence[str],
    ) -> List[ReasoningPath]:
        if not paths:
            return []
        q_vec = self.query_vec(query)
        linked_ids = {eid for eid, _, _ in linked_entities}

        # 构造查询核心语义原型与各路径得分
        raw_sims: List[float] = []
        for p in paths:
            path_text = " ".join(
                f"{self.kg.entity_text(e.head)} {e.relation} {self.kg.entity_text(e.tail)} {e.desc}"
                for e in p.edges
            )
            p_vec = self.vectorizer.encode(path_text)
            sim = self.vectorizer.cosine(q_vec, p_vec)
            raw_sims.append(sim)

        # 对比式归一化（温度系数 tau = 0.25）
        max_sim = max(raw_sims) if raw_sims else 0.0
        mean_sim = sum(raw_sims) / max(1, len(raw_sims))

        for p, sim in zip(paths, raw_sims):
            # 1. 语义校准项
            centered = sim - mean_sim
            contrastive_term = 1.0 / (1.0 + math.exp(-centered / 0.12))

            # 2. 实体覆盖与意图命中奖励
            path_node_set = set(p.nodes)
            ent_overlap = len(path_node_set & linked_ids) / max(1, len(linked_ids))
            type_set = {self.kg.entities[n].type for n in p.nodes}
            intent_cov = sum(1 for t in target_intents if t in type_set) / max(1, len(target_intents))

            # 3. 跨作物无关实体惩罚（难负例抑制）
            query_crops = {e for e in linked_ids if self.kg.entities[e].type == "作物"}
            path_crops = {e for e in path_node_set if self.kg.entities[e].type == "作物"}
            mismatch_penalty = 0.22 if (query_crops and path_crops and not (query_crops & path_crops)) else 0.0

            # 4. 算法共识加权
            consensus_bonus = 0.06 if p.source == "hybrid" else 0.0

            # 5. 相对主路径相似度保持
            rel_sim = sim / max(0.05, max_sim) if max_sim > 0 else 0.0

            score = (
                0.30 * p.raw_score
                + 0.24 * contrastive_term
                + 0.18 * rel_sim
                + 0.16 * intent_cov
                + 0.12 * ent_overlap
                + consensus_bonus
                - mismatch_penalty
            )
            p.calibrated_score = round(max(0.0, min(1.0, score)), 4)

        # MMR 多样性重排：抑制同节点集合的不同排列重复占用 Top-K 名额
        pool = sorted(paths, key=lambda x: -x.calibrated_score)
        selected: List[ReasoningPath] = []
        while pool:
            if not selected:
                selected.append(pool.pop(0))
                continue
            covered_nodes = {n for sp in selected for n in sp.nodes}
            best_idx = 0
            best_mmr = -1e9
            for i, cand in enumerate(pool):
                cand_set = set(cand.nodes)
                new_ratio = len(cand_set - covered_nodes) / max(1, len(cand_set))
                # 偏好能补全尚未覆盖的意图类型（如防治措施/症状）的新路径
                covered_types = {self.kg.entities[n].type for n in covered_nodes}
                uncovered_intents = [t for t in target_intents if t not in covered_types]
                intent_gain = sum(
                    0.18 for t in uncovered_intents if any(self.kg.entities[n].type == t for n in cand_set)
                )
                mmr_score = 0.62 * cand.calibrated_score + 0.30 * new_ratio + intent_gain
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = i
            selected.append(pool.pop(best_idx))
        return selected

    def assess_hallucination_risk(
        self,
        query: str,
        linked_entities: Sequence[Tuple[str, float, str]],
        ranked_paths: Sequence[ReasoningPath],
    ) -> Dict:
        """
        幻觉风险与证据一致性校验：
        识别 (1) 图谱未收录概念 (2) 跨实体无连通路径 (3) 问句提及错误防治措施 (4) 低置信证据。
        """
        reasons: List[str] = []
        risk = 0.10

        # 检查未收录概念
        unknown_hits = [c for c in self.UNSUPPORTED_CONCEPTS if c in query]
        if unknown_hits:
            risk += 0.65
            reasons.append(f"问题涉及知识图谱未收录概念：{', '.join(unknown_hits)}")

        # 检查是否未链接到任何核心实体
        if not linked_entities:
            risk += 0.72
            reasons.append("未在知识图谱中匹配到相关农业实体")
            return {
                "is_unsupported": True,
                "risk_score": round(min(1.0, risk), 3),
                "confidence": round(max(0.0, 1.0 - min(1.0, risk)), 3),
                "reasons": reasons,
            }

        linked_ids = [eid for eid, sc, _ in linked_entities if sc >= 0.72]

        # 检查问句是否包含病害/虫害与“防治措施”不匹配的强断言（如“用平腹小蜂治香蕉枯萎病”）
        disease_or_pest = [e for e in linked_ids if self.kg.entities[e].type in ("病害", "虫害")]
        mentioned_ctrls = [e for e in linked_ids if self.kg.entities[e].type == "防治措施"]
        if disease_or_pest and mentioned_ctrls:
            connected = any(
                self.kg.has_direct_or_short_path(d, c, max_hops=2)
                for d in disease_or_pest
                for c in mentioned_ctrls
            )
            if not connected:
                d_names = "、".join(self.kg.entities[d].name for d in disease_or_pest)
                c_names = "、".join(self.kg.entities[c].name for c in mentioned_ctrls)
                risk += 0.68
                reasons.append(f"知识图谱中【{d_names}】与【{c_names}】无直接推荐防治关联，存在张冠李戴风险")

        # 检查两个不同病虫害/作物间是否存在“传播/诱发”问句但无连通路径
        if len(disease_or_pest) >= 2 and any(k in query for k in ("传播", "引发", "是不是由", "会不会")):
            connected = any(
                self.kg.has_direct_or_short_path(disease_or_pest[i], disease_or_pest[j], max_hops=2)
                for i in range(len(disease_or_pest))
                for j in range(i + 1, len(disease_or_pest))
            )
            if not connected:
                names = "、".join(self.kg.entities[e].name for e in disease_or_pest[:2])
                risk += 0.65
                reasons.append(f"【{names}】之间在知识图谱中无直接传播或诱发路径")

        # 特殊强约束：黄龙病“能否根治/彻底治疗”提示无特效药
        if "dis_citrus_hlb" in linked_ids and any(k in query for k in ("根治", "治愈", "彻底治")):
            risk += 0.55
            reasons.append("柑橘黄龙病目前无特效根治药剂，不可轻信偏方或抗生素灌根")

        # 最高校准得分过低
        if not ranked_paths:
            risk += 0.60
            reasons.append("未能搜索到有效的多跳证据路径")
        elif ranked_paths[0].calibrated_score < 0.35:
            risk += 0.35
            reasons.append("最佳路径校准置信度偏低，证据支持不足")

        risk = round(min(1.0, max(0.0, risk)), 3)
        is_unsupported = risk >= 0.58
        return {
            "is_unsupported": is_unsupported,
            "risk_score": risk,
            "confidence": round(1.0 - risk, 3),
            "reasons": reasons,
        }
