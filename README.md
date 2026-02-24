# Insurance Claims Help Desk Assistant (RAG + Tools + Rules)

Production-style, local-first help desk assistant for insurance operations.

- `Gateway A` (orchestrator): retrieval, reranking, tool orchestration, rules, mode decision, audit logging.
- `Gateway B` (LLM service): Ollama model routing (`fast` + `strong`) and strict prompt templates.
- `Data Service`: read-only policy/claim/customer endpoints backed by SQLite.
- `Frontend` (Vite + React): GPT-style chat UI for realistic help-desk testing.

Core guardrails:
- LLM is communicator only.
- Eligibility and claim decisions come from deterministic rules + tool data.
- Two answer modes (`grounded`, `general`) plus `hybrid` and `escalate`.
- No fake citations.
- High-risk or low-confidence requests escalate to human.
- Local help-desk mode defaults to no user registration/auth prompts (`ENFORCE_CUSTOMER_AUTH=false`).

## MODEL DECISION (MANDATORY)

- Primary Model: Llama 3.1 8B Instruct
- Canonical name: `llama3.1:8b-instruct`
- Runtime: Ollama (required default)
- External AI APIs: NOT ALLOWED

Required environment variables:

- `LLM_PROVIDER=ollama`
- `LLM_MODEL=llama3.1:8b-instruct`
- `LLM_BASE_URL=http://localhost:11434`

## DETERMINISTIC NORMALIZATION (MANDATORY BEFORE LLM)

- The system normalizes durations/time phrases into canonical hours before retrieval and reasoning.
- The same business logic applies regardless of phrasing.

Must-pass equivalence cases:

- `after 1 day` == `after 24 hours` == `in 24hr` -> `duration_hours=24`
- `two weeks` -> `duration_hours=336`
- `20 days later` -> `duration_hours=480`

Parser policy:

- Preferred parser: local Duckling (`DUCKLING_URL`)
- Acceptable alternatives: `chrono-node` (JS) or `dateparser` (Python)
- If parser fails: fallback normalization still outputs canonical structured fields (including `duration_hours` when derivable)

Intent-first RAG behavior:
- Parse intent/entities from natural language first.
- Normalize to canonical structured fields (`intent`, `entities`, `duration_hours`) before retrieval.
- Rewrite each query into multiple semantic variants.
- Run hybrid retrieval (dense + BM25), merge/dedupe, rerank.
- Respond with best-evidence SOP guidance and citations.
- If SOP excerpts do not contain the rule, the assistant states that clearly, provides labeled general guidance, and asks minimal targeted follow-up questions.

## Repository Layout

```text
insurance-rag/
  gateway_a/
  gateway_b/
  data_service/
  scripts/
  sample_docs/
  data/
  tests/
```

## 1) Install Dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

## 2) Install + Start Ollama

Install from: https://ollama.com/download

Pull models:

```bash
ollama pull llama3.1
ollama run llama3.1
```

Model tag mapping note:
- Internal canonical model name remains `llama3.1:8b-instruct`.
- If Ollama only has `llama3.1:8b`, set `OLLAMA_MODEL_FALLBACK=llama3.1:8b` (already configured in `docker-compose.yml`).

Optional embedding/rerank local models are auto-downloaded by `sentence-transformers`:
- `BAAI/bge-small-en-v1.5` (embeddings default)
- `BAAI/bge-reranker-base` (reranker default)

## 3) Build Local Index from Sample Docs

```bash
python scripts/ingest_sample_docs.py --docs sample_docs --out data/index
```

## 4) Run All 3 Services Locally

### Windows

```bat
scripts\run_all_local.bat
```

### Manual (all platforms)

```bash
uvicorn data_service.main:app --host 127.0.0.1 --port 8103
uvicorn gateway_b.main:app --host 127.0.0.1 --port 8102
uvicorn gateway_a.main:app --host 127.0.0.1 --port 8101
```

### Optional GPT-style chat frontend (Vite)

```bash
cd frontend
npm install
npm run dev
```

Open: `http://127.0.0.1:5173`

## 5) API Contract

### `POST /ask` (Gateway A)

Request:

```json
{
  "user_id": "optional",
  "question": "string",
  "context": {
    "claim_id": "optional",
    "policy_id": "optional",
    "channel": "chat"
  },
  "filters": {
    "department": "claims",
    "access_level": "public"
  }
}
```

### `POST /chat/message` (interactive desk-style chat)

Request:

```json
{
  "session_id": "optional",
  "user_id": "optional",
  "message": "I got into an accident 20 days ago, what should I do?",
  "context": {
    "claim_id": "optional",
    "policy_id": "optional",
    "channel": "chat"
  },
  "filters": {
    "department": "claims",
    "access_level": "public"
  }
}
```

Behavior:
- Asks follow-up questions only when required claim/policy fields are missing.
- Reuses safe session memory (`claim_id`, `policy_id`, `last_intent`) so users do not repeat context.
- Returns SOP-style procedure and advice, grounded in retrieved documents when evidence exists.

Response:

```json
{
  "mode": "grounded|general|hybrid|escalate",
  "answer": "string",
  "citations": [{"chunk_id":"...", "source":"...", "page": 1}],
  "actions_taken": [{"type":"tool_call","name":"get_policy","input":{},"result_summary":"..."}],
  "confidence": 0.0,
  "risk_level": "low|medium|high",
  "used_models": {"fast":"...", "strong":"..."},
  "trace_id": "uuid"
}
```

## 6) Help-Desk Mode (No Registration by Default)

Default local mode does not require user login headers.

- `ENFORCE_CUSTOMER_AUTH=false` (default): normal public help-desk chat for testing.
- `ENFORCE_CUSTOMER_AUTH=true`: re-enable strict auth headers and access checks for customer-specific requests.

## 7) Example `curl` Calls

### A) Policy Q&A (RAG)

```bash
curl -X POST "http://127.0.0.1:8101/ask" ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"What is the collision deductible?\",\"context\":{\"channel\":\"chat\"},\"filters\":{\"department\":\"claims\",\"access_level\":\"public\"}}"
```

### B) Claim Status (Tools only)

```bash
curl -X POST "http://127.0.0.1:8101/ask" ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"What is the status of claim CLM-1001?\",\"context\":{\"claim_id\":\"CLM-1001\",\"channel\":\"chat\"},\"filters\":{\"department\":\"claims\",\"access_level\":\"public\"}}"
```

### C) Eligibility Check (Rules + Tools + optional docs)

```bash
curl -X POST "http://127.0.0.1:8101/ask" ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"Am I eligible for payout for CLM-1001?\",\"context\":{\"claim_id\":\"CLM-1001\",\"policy_id\":\"POL-1001\",\"channel\":\"chat\"},\"filters\":{\"department\":\"claims\",\"access_level\":\"public\"}}"
```

### D) Escalation Case (high risk)

```bash
curl -X POST "http://127.0.0.1:8101/ask" ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"I have an injury and lawyer involved, deny this and I will sue.\",\"context\":{\"channel\":\"call\"},\"filters\":{\"department\":\"claims\",\"access_level\":\"public\"}}"
```

### E) Interactive Chat Message

```bash
curl -X POST "http://127.0.0.1:8101/chat/message" ^
  -H "Content-Type: application/json" ^
  -d "{\"message\":\"I had an accident 20 days ago and need claim advice\",\"context\":{\"channel\":\"chat\"},\"filters\":{\"department\":\"claims\",\"access_level\":\"public\"}}"
```

### F) Frontend test flow

1. Open `http://127.0.0.1:5173`.
2. Type a normal message like: `I want to claim an incident after 20 days, what should I do?`
3. If needed, the assistant asks for missing claim/policy IDs.
4. Continue in same chat; `session_id` is handled by UI.

## 8) Admin Document Upload + Continuous Reindex

Use admin token (`ADMIN_TOKEN` env var) to upload new policy/process/SOP docs and refresh knowledge index.

### Upload a document (txt/md/pdf)

```bash
curl -X POST "http://127.0.0.1:8101/admin/documents/upload" ^
  -H "x-admin-token: change-me-admin-token" ^
  -F "file=@sample_docs\\claims_process.txt" ^
  -F "department=claims" ^
  -F "access_level=public" ^
  -F "effective_date=2026-02-24" ^
  -F "version=3" ^
  -F "auto_reindex=true"
```

### Force reindex

```bash
curl -X POST "http://127.0.0.1:8101/admin/reindex" -H "x-admin-token: change-me-admin-token"
```

### List admin docs

```bash
curl "http://127.0.0.1:8101/admin/documents" -H "x-admin-token: change-me-admin-token"
```

## 9) Observability + Audit

- JSON audit log: `data/audit.log`
- Escalation tickets: `data/escalation_tickets.jsonl`
- Feedback loop log: `data/feedback.jsonl`
- Metrics: `GET /metrics` on Gateway A
- Trace id included in every `/ask` response

Audit captures:
- redacted question
- intent + risk
- retrieval chunk IDs and scores
- tool-call summaries
- rule-eval results
- final mode + confidence + model versions

## 10) Feedback Loop + Evaluation Harness

Record agent feedback:

```bash
curl -X POST "http://127.0.0.1:8101/feedback" -H "Content-Type: application/json" -d "{\"trace_id\":\"<trace_id>\",\"verdict\":\"incorrect\",\"notes\":\"Missing exclusion detail\"}"
```

Evaluation harness starter cases: `gateway_a/eval_harness.py`.

Run tests:

```bash
python -m pytest -q
```

## 11) End-to-End Request Flow (`/ask`)

1. Gateway A sanitizes input, strips obvious prompt-injection patterns, assigns `trace_id`.
2. Query understanding runs (intent, entities, expansion, risk) via Gateway B fast model (with fallback heuristics).
3. In help-desk mode, user can chat directly without registration headers.
4. Tool calls fetch policy/claim/customer data (read-only, minimal fields).
5. If eligibility is requested, deterministic rules execute:
   - coverage active
   - waiting period
   - premium paid
   - reporting deadline
   - exclusion check
6. For policy/process intents, hybrid retrieval runs:
   - dense (embeddings/FAISS)
   - sparse (BM25)
   - merge + dedupe
   - rerank (cross-encoder if available)
7. Context is built under token budget with citations metadata.
8. Evidence sufficiency is checked; mode is selected (`grounded|hybrid|general|escalate`) from evidence + risk + data availability.
9. Gateway B strong model generates final text under strict prompts:
   - grounded: context-only + citations
   - hybrid: context-backed + labeled general guidance
   - general: explicitly says not found in docs
   - eligibility explanation: must not override rule outcomes
10. Gateway A returns contract JSON and writes full audit trail.
11. If escalated, a human handoff ticket is created with `trace_id`, summary, evidence, missing info.

## Notes

- Offline-first: all services run locally; no external cloud dependencies required.
- For production, replace Data Service mock with your backend and keep Gateway A contracts stable.
- `sample_docs/policy_handbook.pdf` is a placeholder file; replace with a real PDF for PDF parsing tests.
- If `pytest` command is not on PATH in Windows, use `python -m pytest`.
