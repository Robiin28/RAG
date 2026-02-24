from __future__ import annotations

import re
from typing import Any, Dict, List

try:
    from sentence_transformers import CrossEncoder  # type: ignore
except Exception:  # pragma: no cover
    CrossEncoder = None


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9_]+", (text or "").lower()))


class Reranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = self._load_model(model_name)

    @staticmethod
    def _load_model(model_name: str):
        if CrossEncoder is None:
            return None
        try:
            return CrossEncoder(model_name, max_length=512)
        except Exception:
            return None

    def rerank(self, query: str, chunks: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        if not chunks:
            return []
        rows = [dict(c) for c in chunks]
        if self.model is not None:
            pairs = [(query, c.get("text", "")) for c in rows]
            try:
                scores = self.model.predict(pairs).tolist()
            except Exception:
                scores = [0.0 for _ in rows]
            mn = min(scores)
            mx = max(scores)
            span = (mx - mn) if (mx - mn) > 1e-9 else 1.0
            for i, row in enumerate(rows):
                model_score = (scores[i] - mn) / span
                row["rerank_score"] = float(max(0.0, min(1.0, (0.75 * model_score) + (0.25 * row.get("score", 0.0)))))
        else:
            q_tokens = _tokenize(query)
            for row in rows:
                c_tokens = _tokenize(row.get("text", ""))
                overlap = len(q_tokens.intersection(c_tokens)) / max(1, len(q_tokens))
                row["rerank_score"] = float(max(0.0, min(1.0, (0.55 * overlap) + (0.45 * row.get("score", 0.0)))))

        rows.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
        return rows[:top_k]

