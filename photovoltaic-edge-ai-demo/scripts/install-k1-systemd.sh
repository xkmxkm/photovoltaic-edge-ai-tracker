#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="${APP_ROOT:-/home/xkm/photovoltaic-edge-ai-demo}"
SERVICE_NAME="photovoltaic-edge-ai.service"
HEALTHCHECK_SERVICE="photovoltaic-edge-ai-healthcheck.service"
HEALTHCHECK_TIMER="photovoltaic-edge-ai-healthcheck.timer"
SYSTEMD_DIR="/etc/systemd/system"
TMP_DIR="/tmp/photovoltaic-edge-ai-systemd"

if [ "${EUID:-$(id -u)}" -ne 0 ]; then
  exec sudo APP_ROOT="$APP_ROOT" bash "$0"
fi

mkdir -p "$APP_ROOT/runtime/logs"
mkdir -p "$TMP_DIR"

chmod 0755 "$APP_ROOT/scripts/k1-start-demo.sh" "$APP_ROOT/scripts/k1-healthcheck.sh"

cp "$APP_ROOT/deploy/systemd/$SERVICE_NAME" "$TMP_DIR/$SERVICE_NAME"
cp "$APP_ROOT/deploy/systemd/$HEALTHCHECK_SERVICE" "$TMP_DIR/$HEALTHCHECK_SERVICE"
cp "$APP_ROOT/deploy/systemd/$HEALTHCHECK_TIMER" "$TMP_DIR/$HEALTHCHECK_TIMER"

install -m 0644 "$TMP_DIR/$SERVICE_NAME" "$SYSTEMD_DIR/$SERVICE_NAME"
install -m 0644 "$TMP_DIR/$HEALTHCHECK_SERVICE" "$SYSTEMD_DIR/$HEALTHCHECK_SERVICE"
install -m 0644 "$TMP_DIR/$HEALTHCHECK_TIMER" "$SYSTEMD_DIR/$HEALTHCHECK_TIMER"

systemctl daemon-reload
systemctl enable "$SERVICE_NAME" "$HEALTHCHECK_TIMER"
systemctl restart "$SERVICE_NAME"
systemctl restart "$HEALTHCHECK_TIMER"

echo "Installed and started $SERVICE_NAME with healthcheck timer."
