from __future__ import annotations

from typing import Any, Dict, List, Tuple

try:
    import tiktoken  # type: ignore
except Exception:  # pragma: no cover
    tiktoken = None


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    if tiktoken is None:
        return max(1, len(text) // 4)
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def build_context(chunks: List[Dict[str, Any]], token_budget: int) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    parts: List[str] = []
    citations: List[Dict[str, Any]] = []
    used: List[Dict[str, Any]] = []
    running = 0
    for chunk in chunks:
        section = chunk.get("section_title") or chunk.get("heading") or "General"
        snippet = (
            f"Source: {chunk.get('source', 'unknown')} | "
            f"Section: {section} | "
            f"Page: {chunk.get('page', 0)}\n{chunk.get('text', '')}\n"
        )
        tok = estimate_tokens(snippet)
        if running + tok > token_budget:
            break
        running += tok
        parts.append(snippet)
        citations.append(
            {
                "chunk_id": chunk["chunk_id"],
                "source": chunk.get("source", "unknown"),
                "section": section,
                "page": int(chunk.get("page", 0)),
            }
        )
        used.append(chunk)
    return "\n".join(parts), citations, used
