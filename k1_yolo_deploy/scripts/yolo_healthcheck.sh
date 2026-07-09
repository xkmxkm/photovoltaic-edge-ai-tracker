#!/usr/bin/env bash
set -euo pipefail

SERVICE_NAME="${1:-k1-yolo.service}"
APP_DIR="/home/xkm/k1_yolo_deploy"
LOG_FILE="$APP_DIR/logs/yolo_service.log"
STATUS_FILE="${YOLO_STATUS_FILE:-$APP_DIR/run/yolo_status.json}"
MAX_STATUS_AGE_SEC="${YOLO_MAX_STATUS_AGE_SEC:-20}"

systemctl is-active --quiet "$SERVICE_NAME"
test -s "$LOG_FILE"
test -s "$STATUS_FILE"

python3 - "$STATUS_FILE" "$MAX_STATUS_AGE_SEC" <<'PY'
import json
import sys
import time
from pathlib import Path

status_path = Path(sys.argv[1])
max_age = float(sys.argv[2])
data = json.loads(status_path.read_text(encoding="utf-8"))
age = time.time() - float(data.get("status_written_at", 0))
if age > max_age:
    raise SystemExit(f"stale status file: age={age:.1f}s")
if data.get("camera_ok") is not True:
    raise SystemExit(f"camera not ok: {data}")
if "infer_ms" not in data:
    raise SystemExit(f"missing infer_ms: {data}")
PY

echo "ok"
