#!/usr/bin/env bash
set -euo pipefail

API_PORT=8001
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-180}"

uvicorn api:app --host 0.0.0.0 --port "$API_PORT" &
API_PID=$!

echo "Waiting for API on port $API_PORT (timeout ${HEALTH_TIMEOUT}s)..."
for ((i = 0; i < HEALTH_TIMEOUT; i++)); do
    if ! kill -0 "$API_PID" 2>/dev/null; then
        echo "API process exited during startup" >&2
        exit 1
    fi
    if python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:$API_PORT/health', timeout=2).status == 200 else 1)" 2>/dev/null; then
        echo "API is up after ${i}s"
        break
    fi
    sleep 1
done

if ((i >= HEALTH_TIMEOUT)); then
    echo "API did not become healthy within ${HEALTH_TIMEOUT}s" >&2
    kill "$API_PID" 2>/dev/null || true
    exit 1
fi

export API_URL="http://localhost:$API_PORT"
exec streamlit run app.py \
    --server.port 7860 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false
