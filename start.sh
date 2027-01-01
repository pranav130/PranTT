#!/usr/bin/env bash
set -euo pipefail

export STREAMLIT_INTERNAL_HOST="${STREAMLIT_INTERNAL_HOST:-127.0.0.1}"
export STREAMLIT_INTERNAL_PORT="${STREAMLIT_INTERNAL_PORT:-8501}"
PUBLIC_PORT="${PORT:-10000}"

# Start Streamlit dashboard internally on 127.0.0.1:8501 under baseUrlPath=/dashboard
# FastAPI reverse-proxies HTTP + WebSocket traffic at /dashboard -> 127.0.0.1:8501
streamlit run app.py \
  --server.port "${STREAMLIT_INTERNAL_PORT}" \
  --server.address "${STREAMLIT_INTERNAL_HOST}" \
  --server.headless true \
  --server.baseUrlPath dashboard \
  --server.enableCORS false \
  --server.enableXsrfProtection false &
STREAMLIT_PID=$!

cleanup() {
  if kill -0 "${STREAMLIT_PID}" 2>/dev/null; then
    kill "${STREAMLIT_PID}" 2>/dev/null || true
    wait "${STREAMLIT_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Launch FastAPI webhook/scanner/proxy server as the primary public process
exec uvicorn webhook_tracker:app --host 0.0.0.0 --port "${PUBLIC_PORT}"
