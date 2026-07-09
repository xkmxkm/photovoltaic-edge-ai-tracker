#!/usr/bin/env bash
set -euo pipefail

HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8080/healthz}"
SERVICE_NAME="${SERVICE_NAME:-photovoltaic-edge-ai.service}"

python3 - "$HEALTH_URL" <<'PY'
import json
import sys
from urllib.error import URLError
from urllib.request import urlopen

url = sys.argv[1]
try:
    with urlopen(url, timeout=4.0) as resp:
        if resp.status != 200:
            raise RuntimeError(f"unexpected status {resp.status}")
        data = json.loads(resp.read().decode("utf-8"))
        if data.get("status") != "ok":
            raise RuntimeError("health payload not ok")
except (URLError, RuntimeError, json.JSONDecodeError) as exc:
    print(f"healthcheck failed: {exc}", file=sys.stderr)
    sys.exit(2)
PY

exit 0
