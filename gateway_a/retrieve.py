from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None

try:
    from rank_bm25 import BM25Okapi  # type: ignore
except Exception:  # pragma: no cover
    BM25Okapi = None

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:  # pragma: no cover
    SentenceTransformer = None

from .security import can_access


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())


def _query_profile(query: str) -> Dict[str, str]:
    q = query.lower()
    topic = "claims" if any(k in q for k in ["claim", "accident", "incident", "report", "payout"]) else "policy"
    if any(k in q for k in ["steps", "step by step", "how", "process", "procedure", "documents"]):
        doc_type = "procedure"
    elif any(k in q for k in ["deductible", "exclusion", "limit", "coverage"]):
        doc_type = "policy"
    else:
        doc_type = ""
    return {"topic": topic, "document_type": doc_type}


def _semantic_boost(row: Dict[str, Any], profile: Dict[str, str]) -> float:
    boost = 0.0
    if profile.get("topic") and row.get("topic") == profile["topic"]:
        boost += 0.06
    if profile.get("document_type") and row.get("document_type") == profile["document_type"]:
        boost += 0.05
    return boost


def _minmax_norm(scores: List[float]) -> List[float]:
    if not scores:
        return []
    mn = min(scores)
    mx = max(scores)
    if mx - mn < 1e-9:
        return [1.0 for _ in scores]
    return [(s - mn) / (mx - mn) for s in scores]


def merge_and_dedupe(
    dense_hits: List[Dict[str, Any]],
    sparse_hits: List[Dict[str, Any]],
    dense_weight: float = 0.60,
    sparse_weight: float = 0.40,
    max_items: int = 20,
) -> List[Dict[str, Any]]:
    dense_scores = _minmax_norm([float(x.get("score", 0.0)) for x in dense_hits])
    sparse_scores = _minmax_norm([float(x.get("score", 0.0)) for x in sparse_hits])

    merged: Dict[str, Dict[str, Any]] = {}
    for idx, hit in enumerate(dense_hits):
        cid = hit["chunk_id"]
        merged[cid] = {**hit, "score": dense_weight * dense_scores[idx], "hit_sources": ["dense"]}
    for idx, hit in enumerate(sparse_hits):
        cid = hit["chunk_id"]
        score = sparse_weight * sparse_scores[idx]
        if cid in merged:
            merged[cid]["score"] += score
            merged[cid]["hit_sources"] = sorted(set(merged[cid]["hit_sources"] + ["sparse"]))
        else:
            merged[cid] = {**hit, "score": score, "hit_sources": ["sparse"]}
    out = list(merged.values())
    out.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
    return out[:max_items]


class HybridRetriever:
    def __init__(self, index_dir: Path, embedding_model_name: str):
        self.index_dir = index_dir
        self.embedding_model_name = embedding_model_name
        self.chunks = self._load_chunks()
        self.id_to_chunk = {c["chunk_id"]: c for c in self.chunks}
        self.bm25 = self._load_bm25()
        self.embedder = self._load_embedder()
        self.faiss_index = self._load_faiss()
        self.embeddings = self._load_embeddings()

    def _load_chunks(self) -> List[Dict[str, Any]]:
        path = self.index_dir / "chunks.jsonl"
        if not path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def _load_bm25(self):
        if BM25Okapi is None or not self.chunks:
            return None
        token_path = self.index_dir / "bm25_tokens.json"
        if token_path.exists():
            with token_path.open("r", encoding="utf-8") as f:
                tokens = json.load(f)
        else:
            tokens = [_tokenize(c.get("text", "")) for c in self.chunks]
        return BM25Okapi(tokens)

    def _load_embedder(self):
        if SentenceTransformer is None:
            return None
        try:
            return SentenceTransformer(self.embedding_model_name)
        except Exception:
            return None

    def _load_faiss(self):
        path = self.index_dir / "faiss.index"
        if faiss is None or not path.exists():
            return None
        try:
            return faiss.read_index(str(path))
        except Exception:
            return None

    def _load_embeddings(self) -> Optional[np.ndarray]:
        path = self.index_dir / "chunk_embeddings.npy"
        if not path.exists():
            return None
        try:
            return np.load(path)
        except Exception:
            return None

    @staticmethod
    def _freshness_boost(chunk: Dict[str, Any], as_of_date: str) -> float:
        raw = chunk.get("effective_date")
        version = int(chunk.get("version", 1))
        if not raw:
            return 0.0
        try:
            eff = datetime.fromisoformat(str(raw)[:10]).date()
            as_of = datetime.fromisoformat(as_of_date[:10]).date()
        except ValueError:
            return 0.0
        if eff > as_of:
            return -0.12
        age_days = max(0, (as_of - eff).days)
        recency = max(0.0, 1.0 - (age_days / 3650.0))
        return 0.08 * recency + min(0.08, 0.01 * version)

    @staticmethod
    def _allowed(chunk: Dict[str, Any], department: str, access_level: str) -> bool:
        chunk_dept = chunk.get("department", "claims")
        chunk_level = chunk.get("access_level", "public")
        return chunk_dept == department and can_access(chunk_level, access_level)

    def _embed(self, query: str) -> Optional[np.ndarray]:
        if self.embedder is None:
            return None
        try:
            vec = self.embedder.encode([query], normalize_embeddings=True)
            return np.asarray(vec, dtype=np.float32)
        except Exception:
            return None

    def dense_search(self, query: str, top_k: int, department: str, access_level: str, as_of_date: str) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []
        candidates: List[Dict[str, Any]] = []
        profile = _query_profile(query)
        q_vec = self._embed(query)
        if self.faiss_index is not None and q_vec is not None:
            distances, indices = self.faiss_index.search(q_vec, min(top_k * 5, len(self.chunks)))
            for dist, idx in zip(distances[0], indices[0]):
                if idx < 0 or idx >= len(self.chunks):
                    continue
                row = self.chunks[idx]
                if not self._allowed(row, department, access_level):
                    continue
                score = (
                    float(1.0 / (1.0 + max(0.0, dist)))
                    + self._freshness_boost(row, as_of_date)
                    + _semantic_boost(row, profile)
                )
                candidates.append({**row, "score": max(0.0, min(1.0, score))})
            candidates.sort(key=lambda x: x["score"], reverse=True)
            return candidates[:top_k]

        # Dense fallback: cosine over precomputed embeddings or lexical overlap.
        if self.embeddings is not None and q_vec is not None and len(self.embeddings) == len(self.chunks):
            q = q_vec[0]
            norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(q)
            sims = (self.embeddings @ q) / np.maximum(norms, 1e-9)
            order = np.argsort(-sims)[: min(top_k * 5, len(sims))]
            for idx in order:
                row = self.chunks[int(idx)]
                if not self._allowed(row, department, access_level):
                    continue
                base = float((sims[idx] + 1.0) / 2.0)
                score = base + self._freshness_boost(row, as_of_date) + _semantic_boost(row, profile)
                candidates.append({**row, "score": max(0.0, min(1.0, score))})
            return sorted(candidates, key=lambda x: x["score"], reverse=True)[:top_k]

        q_tokens = set(_tokenize(query))
        for row in self.chunks:
            if not self._allowed(row, department, access_level):
                continue
            c_tokens = set(_tokenize(row.get("text", "")))
            if not c_tokens:
                continue
            overlap = len(q_tokens.intersection(c_tokens)) / max(1, len(q_tokens))
            score = overlap + self._freshness_boost(row, as_of_date) + _semantic_boost(row, profile)
            if score > 0:
                candidates.append({**row, "score": max(0.0, min(1.0, score))})
        return sorted(candidates, key=lambda x: x["score"], reverse=True)[:top_k]

    def sparse_search(self, query: str, top_k: int, department: str, access_level: str, as_of_date: str) -> List[Dict[str, Any]]:
        if self.bm25 is None or not self.chunks:
            return []
        profile = _query_profile(query)
        tokens = _tokenize(query)
        scores = self.bm25.get_scores(tokens)
        order = np.argsort(-scores)[: min(top_k * 8, len(scores))]
        rows: List[Dict[str, Any]] = []
        for idx in order:
            row = self.chunks[int(idx)]
            if not self._allowed(row, department, access_level):
                continue
            raw = float(scores[idx])
            score = (
                (1.0 - math.exp(-max(0.0, raw) / 8.0))
                + self._freshness_boost(row, as_of_date)
                + _semantic_boost(row, profile)
            )
            rows.append({**row, "score": max(0.0, min(1.0, score))})
        rows.sort(key=lambda x: x["score"], reverse=True)
        return rows[:top_k]

    def hybrid_search(
        self,
        queries: Iterable[str],
        top_k: int,
        department: str,
        access_level: str,
        as_of_date: str,
    ) -> List[Dict[str, Any]]:
        all_dense: List[Dict[str, Any]] = []
        all_sparse: List[Dict[str, Any]] = []
        for query in queries:
            all_dense.extend(self.dense_search(query, top_k=top_k, department=department, access_level=access_level, as_of_date=as_of_date))
            all_sparse.extend(self.sparse_search(query, top_k=top_k, department=department, access_level=access_level, as_of_date=as_of_date))
        return merge_and_dedupe(all_dense, all_sparse, max_items=top_k * 2)
