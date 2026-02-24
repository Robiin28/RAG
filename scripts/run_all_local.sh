#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

uvicorn data_service.main:app --host 127.0.0.1 --port 8103 --reload &
uvicorn gateway_b.main:app --host 127.0.0.1 --port 8102 --reload &
uvicorn gateway_a.main:app --host 127.0.0.1 --port 8101 --reload &

wait

