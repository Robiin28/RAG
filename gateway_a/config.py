from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class Settings:
    gateway_b_url: str = os.getenv("GATEWAY_B_URL", "http://127.0.0.1:8102")
    data_service_url: str = os.getenv("DATA_SERVICE_URL", "http://127.0.0.1:8103")
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")
    llm_model: str = os.getenv("LLM_MODEL", "llama3.1:8b-instruct")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:11434")
    fast_model: str = os.getenv("FAST_MODEL", os.getenv("LLM_MODEL", "llama3.1:8b-instruct"))
    strong_model: str = os.getenv("STRONG_MODEL", os.getenv("LLM_MODEL", "llama3.1:8b-instruct"))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
    max_input_chars: int = int(os.getenv("MAX_INPUT_CHARS", "3000"))
    top_k_retrieval: int = int(os.getenv("TOP_K_RETRIEVAL", "14"))
    top_k_rerank: int = int(os.getenv("TOP_K_RERANK", "8"))
    token_budget: int = int(os.getenv("TOKEN_BUDGET", "1800"))
    reporting_deadline_days: int = int(os.getenv("REPORTING_DEADLINE_DAYS", "30"))
    evidence_grounded_threshold: float = float(os.getenv("EVIDENCE_GROUNDED_THRESHOLD", "0.66"))
    evidence_hybrid_threshold: float = float(os.getenv("EVIDENCE_HYBRID_THRESHOLD", "0.40"))
    admin_token: str = os.getenv("ADMIN_TOKEN", "change-me-admin-token")
    admin_docs_subdir: str = os.getenv("ADMIN_DOCS_SUBDIR", "admin_docs")
    duckling_url: str = os.getenv("DUCKLING_URL", "").strip()
    enforce_customer_auth: bool = os.getenv("ENFORCE_CUSTOMER_AUTH", "false").lower() == "true"
    cors_origins_raw: str = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")

    @property
    def base_dir(self) -> Path:
        return Path(__file__).resolve().parents[1]

    @property
    def data_dir(self) -> Path:
        return Path(os.getenv("DATA_DIR", str(self.base_dir / "data")))

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def docs_dir(self) -> Path:
        return self.base_dir / "sample_docs"

    @property
    def admin_docs_dir(self) -> Path:
        return self.data_dir / self.admin_docs_subdir

    @property
    def audit_log_path(self) -> Path:
        return self.data_dir / "audit.log"

    @property
    def escalation_log_path(self) -> Path:
        return self.data_dir / "escalation_tickets.jsonl"

    @property
    def feedback_log_path(self) -> Path:
        return self.data_dir / "feedback.jsonl"

    @property
    def session_memory_path(self) -> Path:
        return self.data_dir / "session_memory.json"

    @property
    def cors_origins(self) -> List[str]:
        return [item.strip() for item in self.cors_origins_raw.split(",") if item.strip()]


settings = Settings()
