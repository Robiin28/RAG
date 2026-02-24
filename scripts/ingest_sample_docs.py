from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None

try:
    from pypdf import PdfReader  # type: ignore
except Exception:  # pragma: no cover
    PdfReader = None

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:  # pragma: no cover
    SentenceTransformer = None


def parse_front_matter(text: str) -> Tuple[Dict[str, str], str]:
    lines = text.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        return {}, text
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, text
    meta: Dict[str, str] = {}
    for line in lines[1:end]:
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, "\n".join(lines[end + 1 :]).strip()


HEADING_RE = re.compile(r"^\s*(#{1,6}\s+.+|[A-Z][A-Za-z0-9 \-/&,]{2,90}:)\s*$")


def split_sections(text: str) -> List[Tuple[str, List[str]]]:
    lines = text.splitlines()
    sections: List[Tuple[str, List[str]]] = []
    current_title = "General"
    current_body: List[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if HEADING_RE.match(line):
            if current_body:
                sections.append((current_title, current_body))
            current_title = line.lstrip("#").strip().rstrip(":")
            current_body = []
        else:
            current_body.append(line)
    if current_body:
        sections.append((current_title, current_body))
    if not sections and text.strip():
        sections.append(("General", [ln.strip() for ln in text.splitlines() if ln.strip()]))
    return sections


def chunk_text_by_section(text: str, target_size: int = 760) -> List[Dict[str, str]]:
    sections = split_sections(text)
    out: List[Dict[str, str]] = []
    for title, body_lines in sections:
        current: List[str] = []
        running = 0
        for line in body_lines:
            length = len(line) + 1
            if current and running + length > target_size:
                out.append({"section_title": title, "text": "\n".join(current).strip()})
                current = []
                running = 0
            current.append(line)
            running += length
        if current:
            out.append({"section_title": title, "text": "\n".join(current).strip()})
    return out


def infer_topic_and_type(meta: Dict[str, str], source_name: str, body: str) -> Tuple[str, str]:
    lowered = f"{source_name.lower()} {body.lower()}"
    topic = meta.get("topic", "").strip().lower()
    if not topic:
        if any(k in lowered for k in ["claim", "accident", "incident", "process", "reporting"]):
            topic = "claims"
        elif any(k in lowered for k in ["underwrit", "risk acceptance"]):
            topic = "underwriting"
        else:
            topic = "policy"
    document_type = meta.get("document_type", "").strip().lower()
    if not document_type:
        if any(k in lowered for k in ["guide", "process", "steps", "how to", "required documents"]):
            document_type = "procedure"
        else:
            document_type = "policy"
    return topic, document_type


def stable_hash_vector(text: str, dim: int = 384) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    for token in tokens:
        idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def read_txt_doc(path: Path) -> List[Dict[str, Any]]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    meta, body = parse_front_matter(raw)
    chunks = chunk_text_by_section(body)
    topic, document_type = infer_topic_and_type(meta, path.name, body)
    out: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        out.append(
            {
                "chunk_id": f"{path.stem}_p1_c{idx+1}",
                "source": path.name,
                "page": 1,
                "text": chunk["text"],
                "section_title": chunk.get("section_title", "General"),
                "topic": topic,
                "document_type": document_type,
                "department": meta.get("department", "claims"),
                "access_level": meta.get("access_level", "public"),
                "effective_date": meta.get("effective_date", "2025-01-01"),
                "version": int(meta.get("version", "1")),
            }
        )
    return out


def read_pdf_doc(path: Path) -> List[Dict[str, Any]]:
    if PdfReader is None:
        return []
    try:
        reader = PdfReader(str(path))
    except Exception:
        return []
    out: List[Dict[str, Any]] = []
    for page_idx, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        chunks = chunk_text_by_section(text)
        topic, document_type = infer_topic_and_type({}, path.name, text)
        for idx, chunk in enumerate(chunks):
            out.append(
                {
                    "chunk_id": f"{path.stem}_p{page_idx+1}_c{idx+1}",
                    "source": path.name,
                    "page": page_idx + 1,
                    "text": chunk["text"],
                    "section_title": chunk.get("section_title", "General"),
                    "topic": topic,
                    "document_type": document_type,
                    "department": "claims",
                    "access_level": "public",
                    "effective_date": "2025-01-01",
                    "version": 1,
                }
            )
    return out


def ingest_documents(docs_dirs: Sequence[Path], out_dir: Path, embedding_model: str) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks: List[Dict[str, Any]] = []
    for docs_dir in docs_dirs:
        if not docs_dir.exists():
            continue
        for path in sorted(docs_dir.glob("*")):
            if path.suffix.lower() == ".txt":
                chunks.extend(read_txt_doc(path))
            elif path.suffix.lower() == ".pdf":
                chunks.extend(read_pdf_doc(path))

    if not chunks:
        raise SystemExit("No chunks found. Add sample docs first.")

    texts = [c["text"] for c in chunks]
    tokens = [re.findall(r"[a-zA-Z0-9_]+", t.lower()) for t in texts]

    embedder = None
    if SentenceTransformer is not None:
        try:
            embedder = SentenceTransformer(embedding_model)
        except Exception:
            embedder = None

    if embedder is not None:
        emb = np.asarray(embedder.encode(texts, normalize_embeddings=True), dtype=np.float32)
    else:
        emb = np.vstack([stable_hash_vector(t) for t in texts]).astype(np.float32)

    if faiss is not None:
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        faiss.write_index(index, str(out_dir / "faiss.index"))

    np.save(out_dir / "chunk_embeddings.npy", emb)
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for row in chunks:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    with (out_dir / "bm25_tokens.json").open("w", encoding="utf-8") as f:
        json.dump(tokens, f)
    manifest = {
        "chunk_count": len(chunks),
        "embedding_model": embedding_model,
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest sample policy/process docs into local index.")
    parser.add_argument("--docs", action="append")
    parser.add_argument("--out", default="data/index")
    parser.add_argument("--embedding-model", default=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    args = parser.parse_args()

    docs_input = args.docs or ["sample_docs"]
    docs_dirs = [Path(d) for d in docs_input]
    out_dir = Path(args.out)
    count = ingest_documents(docs_dirs=docs_dirs, out_dir=out_dir, embedding_model=args.embedding_model)
    print(f"Ingested {count} chunks into {out_dir}")


if __name__ == "__main__":
    main()
