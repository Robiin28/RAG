@echo off
setlocal
cd /d %~dp0\..

echo Starting Data Service on :8103
start "data_service" cmd /k "uvicorn data_service.main:app --host 127.0.0.1 --port 8103 --reload"

echo Starting Gateway B on :8102
start "gateway_b" cmd /k "uvicorn gateway_b.main:app --host 127.0.0.1 --port 8102 --reload"

echo Starting Gateway A on :8101
start "gateway_a" cmd /k "uvicorn gateway_a.main:app --host 127.0.0.1 --port 8101 --reload"

echo All services launched.

