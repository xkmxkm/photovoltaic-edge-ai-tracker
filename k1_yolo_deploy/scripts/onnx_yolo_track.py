from __future__ import annotations

import argparse
import json
import os
import select
import sys
import time
import glob
import errno
import re
from pathlib import Path

try:
    import termios
except ImportError:  # pragma: no cover - Windows fallback
    termios = None

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from photovoltaic_edge.vision import VisionConfig, open_camera  # noqa: E402

CLASS_NAMES = ["sun", "solar_panel", "reflection"]
PAN_TILT_RE = re.compile(r"pan=(\d+),tilt=(\d+)")
STAT_FIELD_RE = re.compile(r"([a-z_]+)=([^,\r\n]+)")
PAIR_COMMAND_RE = re.compile(r"^(TRACK|SERVO|STEP),(-?\d+),(-?\d+)$")
AXIS_COMMAND_RE = re.compile(r"^(PAN|TILT),(-?\d+)$")
SIMPLE_COMMANDS = {"GET", "PING", "CAM", "AUTO", "MANUAL", "MODE,CAM", "MODE,MANUAL", "HOLD", "PARK", "STOP"}


class STM32GimbalBridge:
    def __init__(
        self,
        port: str,
        baud: int,
        command_min_interval_sec: float,
        keepalive_interval_sec: float,
        deadband_px: int,
        scale_x: float,
        scale_y: float,
        max_abs_dx: int,
        max_abs_dy: int,
        center_deadband_px: int,
        center_window_px: int,
        center_scale: float,
        center_min_command_px: int,
        control_file: str,
        control_ttl_sec: float,
        search_enable: bool,
        search_pan_min: int,
        search_pan_max: int,
        search_tilt: int,
        search_step_deg: int,
        search_interval_sec: float,
        flip_x: bool,
        flip_y: bool,
        keepalive_command: str,
        park_on_lost: bool,
    ) -> None:
        self._port = port.strip()
        self._baud = int(baud)
        self._command_min_interval_sec = max(0.0, float(command_min_interval_sec))
        self._keepalive_interval_sec = max(self._command_min_interval_sec, float(keepalive_interval_sec))
        self._deadband_px = max(0, int(deadband_px))
        self._scale_x = max(0.1, float(scale_x))
        self._scale_y = max(0.1, float(scale_y))
        self._max_abs_dx = max(1, int(max_abs_dx))
        self._max_abs_dy = max(1, int(max_abs_dy))
        self._center_deadband_px = max(0, int(center_deadband_px))
        self._center_window_px = max(self._center_deadband_px + 1, int(center_window_px))
        self._center_scale = max(1.0, float(center_scale))
        self._center_min_command_px = max(0, int(center_min_command_px))
        self._control_path = Path(control_file) if control_file.strip() else None
        self._control_ttl_sec = max(0.05, float(control_ttl_sec))
        self._search_enable = bool(search_enable)
        self._search_pan_min = max(0, min(180, int(search_pan_min)))
        self._search_pan_max = max(self._search_pan_min + 1, min(180, int(search_pan_max)))
        self._search_tilt = max(0, min(180, int(search_tilt)))
        self._search_step_deg = max(1, int(search_step_deg))
        self._search_interval_sec = max(self._command_min_interval_sec, float(search_interval_sec))
        self._flip_x = bool(flip_x)
        self._flip_y = bool(flip_y)
        self._keepalive_command = _normalize_manual_command(keepalive_command) or "GET"
        self._park_on_lost = bool(park_on_lost)
        self._fd: int | None = None
        self._resolved_port = ""
        self._last_sent_at = 0.0
        self._last_command = ""
        self._last_frame_count: int | None = None
        self._last_pan_angle = 90
        self._last_tilt_angle = 90
        self._search_direction = 1
        self._search_last_sent_at = 0.0
        self._search_active = False
        self._search_target_pan = 90
        self._last_reply = ""
        self._last_lower_state: dict = {
            "connected": False,
            "port": "",
            "mode": "",
            "pan": self._last_pan_angle,
            "tilt": self._last_tilt_angle,
            "flags": None,
            "last_reply": "",
            "last_reply_at": 0.0,
            "last_command": "",
        }

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None
        self._last_lower_state["connected"] = False

    def maybe_send(self, status: dict, frame_width: int, frame_height: int, control_payload: dict | None = None) -> None:
        if not status:
            return
        frame_count = status.get("frame_count")
        if frame_count is None:
            return

        command = self._build_command(status, frame_width, frame_height, control_payload)
        if command is None:
            return

        now = time.monotonic()
        if command == self._last_command:
            interval = self._keepalive_interval_sec if self._is_idle_command(command) else self._command_min_interval_sec
            if now - self._last_sent_at < interval:
                return
        elif now - self._last_sent_at < self._command_min_interval_sec:
            return

        self._ensure_open()
        if self._fd is None:
            return

        self._last_command = command
        self._send_line(command)
        self._last_frame_count = int(frame_count)
        self._last_sent_at = now

    def _build_command(self, status: dict, frame_width: int, frame_height: int, control_payload: dict | None) -> str | None:
        manual_command = self._command_from_dashboard_control(control_payload)
        if manual_command is not None:
            self._search_active = False
            return manual_command

        control_mode = str(status.get("control_mode", "")).lower()
        target_stable = bool(status.get("target_stable"))
        lost_protection = bool(status.get("lost_protection"))
        target = status.get("target") or {}

        if control_mode == "track" and target_stable and not lost_protection:
            self._search_active = False
            try:
                tracking_target = status.get("raw_target") or target
                center_x = float(tracking_target["center_x"])
                center_y = float(tracking_target["center_y"])
            except Exception:
                return None
            raw_dx = int(round(center_x - frame_width / 2.0))
            raw_dy = int(round(center_y - frame_height / 2.0))
            dx = self._shape_axis_command(raw_dx, self._scale_x, self._max_abs_dx)
            dy = self._shape_axis_command(raw_dy, self._scale_y, self._max_abs_dy)
            if self._flip_x:
                dx = -dx
            if self._flip_y:
                dy = -dy
            return f"TRACK,{dx},{dy}"

        search_command = self._search_command(status)
        if search_command is not None:
            return search_command

        if self._park_on_lost and lost_protection:
            self._search_active = False
            return "PARK"

        self._search_active = False
        return self._keepalive_command

    def _command_from_dashboard_control(self, control_payload: dict | None) -> str | None:
        if not control_payload:
            return None
        mode = str(control_payload.get("mode", "auto")).lower()
        command = str(control_payload.get("command", "")).strip().upper()
        active = bool(control_payload.get("active"))
        if mode == "park":
            self._last_lower_state.pop("rejected_command", None)
            return "PARK"
        if mode == "manual" and active and command:
            normalized = _normalize_manual_command(command)
            if normalized:
                self._last_lower_state.pop("rejected_command", None)
                return normalized
            self._last_lower_state["rejected_command"] = command
        return None

    def _is_idle_command(self, command: str) -> bool:
        return command == self._keepalive_command or command in {"PARK", "STOP"}

    def _shape_axis_command(self, raw_delta: int, base_scale: float, max_abs: int) -> int:
        magnitude = abs(int(raw_delta))
        if magnitude <= self._center_deadband_px:
            return 0

        scale = base_scale
        min_command = 0
        if magnitude <= self._center_window_px:
            scale *= self._center_scale
            min_command = self._center_min_command_px

        command = int(round(raw_delta * scale))
        if command == 0:
            command = 1 if raw_delta > 0 else -1

        if min_command > 0 and abs(command) < min_command:
            command = min_command if raw_delta > 0 else -min_command

        return max(-max_abs, min(max_abs, command))

    def _search_command(self, status: dict) -> str | None:
        if not self._search_enable:
            return None
        raw_found = bool(status.get("raw_found"))
        target_stable = bool(status.get("target_stable"))
        control_mode = str(status.get("control_mode", "")).lower()
        if raw_found or target_stable or control_mode == "track":
            self._search_active = False
            return None

        now = time.monotonic()
        if now - self._search_last_sent_at < self._search_interval_sec:
            return None

        current_pan = int(self._last_pan_angle)
        if current_pan >= self._search_pan_max - 1:
            self._search_direction = -1
        elif current_pan <= self._search_pan_min + 1:
            self._search_direction = 1

        next_pan = current_pan + self._search_direction * self._search_step_deg
        if next_pan >= self._search_pan_max:
            next_pan = self._search_pan_max
            self._search_direction = -1
        elif next_pan <= self._search_pan_min:
            next_pan = self._search_pan_min
            self._search_direction = 1

        self._search_last_sent_at = now
        self._search_active = True
        self._search_target_pan = next_pan
        return f"SERVO,{next_pan},{self._search_tilt}"

    def search_state(self) -> dict:
        return {
            "enabled": self._search_enable,
            "active": self._search_active,
            "pan_min": self._search_pan_min,
            "pan_max": self._search_pan_max,
            "target_pan": self._search_target_pan,
            "tilt": self._search_tilt,
            "step_deg": self._search_step_deg,
            "interval_sec": round(self._search_interval_sec, 3),
            "last_pan": self._last_pan_angle,
            "last_tilt": self._last_tilt_angle,
        }

    def lower_state(self) -> dict:
        state = dict(self._last_lower_state)
        state["connected"] = self._fd is not None
        state["port"] = self._resolved_port or self._port
        state["last_command"] = self._last_command
        state["pan"] = self._last_pan_angle
        state["tilt"] = self._last_tilt_angle
        return state

    def _ensure_open(self) -> None:
        if self._fd is not None:
            return
        if not self._port:
            self._port = _auto_detect_serial_port()
        if not self._port:
            return
        fd = os.open(self._port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        _configure_raw_serial(fd, self._baud)
        self._fd = fd
        self._resolved_port = self._port
        self._last_lower_state["connected"] = True
        self._last_lower_state["port"] = self._resolved_port
        print(f"STM32 bridge open port={self._resolved_port} baud={self._baud}", flush=True)

    def _send_line(self, command: str) -> None:
        if self._fd is None:
            return
        payload = (command.rstrip("\r\n") + "\r\n").encode("ascii", "replace")
        os.write(self._fd, payload)
        reply = _read_for(self._fd, 0.12)
        if reply:
            text = reply.decode("utf-8", errors="replace").strip()
            if text:
                self._last_reply = text
                self._update_servo_state_from_reply(text)
                print(f"STM32 bridge cmd={command} reply={text}", flush=True)
        else:
            print(f"STM32 bridge cmd={command}", flush=True)

    def _update_servo_state_from_reply(self, text: str) -> None:
        state = dict(self._last_lower_state)
        state["last_reply"] = text
        state["last_reply_at"] = round(time.time(), 4)
        state["port"] = self._resolved_port or self._port
        state["connected"] = self._fd is not None

        match = PAN_TILT_RE.search(text)
        if match is not None:
            self._last_pan_angle = int(match.group(1))
            self._last_tilt_angle = int(match.group(2))
            state["pan"] = self._last_pan_angle
            state["tilt"] = self._last_tilt_angle

        fields = dict(STAT_FIELD_RE.findall(text))
        if fields:
            mode = str(fields.get("mode", "")).strip().lower()
            if mode:
                state["mode"] = mode
            for key in ("dx", "dy", "flags", "pv_mv", "pv_ma", "pv_mw", "ms"):
                if key not in fields:
                    continue
                raw_value = str(fields[key]).strip()
                try:
                    if raw_value.lower().startswith("0x"):
                        state[key] = int(raw_value, 16)
                    else:
                        state[key] = int(raw_value)
                except ValueError:
                    state[key] = raw_value
            if "ina_addr" in fields:
                state["ina_addr"] = str(fields["ina_addr"]).strip()

        if text.startswith("OK,HOLD") or text.startswith("OK,SERVO") or text.startswith("OK,STEP") or text.startswith("OK,PAN") or text.startswith("OK,TILT") or text.startswith("OK,MODE,MANUAL"):
            state["mode"] = "manual"
        elif text.startswith("OK,PARK"):
            state["mode"] = "park"
        elif text.startswith("OK,TRACK") or text.startswith("OK,MODE,CAM"):
            state["mode"] = "cam"

        self._last_lower_state = state


def _configure_raw_serial(fd: int, baud: int) -> None:
    if termios is None:
        raise RuntimeError("STM32 serial bridge requires a POSIX-like environment")
    speed = _baud_constant(baud)
    attrs = termios.tcgetattr(fd)
    attrs[0] = termios.IGNPAR
    attrs[1] = 0
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0
    attrs[4] = speed
    attrs[5] = speed
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 1
    termios.tcsetattr(fd, termios.TCSANOW, attrs)


def _baud_constant(baud: int) -> int:
    if termios is None:
        raise RuntimeError("STM32 serial bridge requires a POSIX-like environment")
    name = f"B{baud}"
    if not hasattr(termios, name):
        raise ValueError(f"unsupported baud rate: {baud}")
    return getattr(termios, name)


def _read_for(fd: int, seconds: float) -> bytes:
    deadline = time.monotonic() + seconds
    chunks: list[bytes] = []
    while time.monotonic() < deadline:
        timeout = min(0.05, max(0.0, deadline - time.monotonic()))
        ready, _, _ = select.select([fd], [], [], timeout)
        if not ready:
            continue
        try:
            data = os.read(fd, 4096)
        except BlockingIOError:
            continue
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                continue
            raise
        if data:
            chunks.append(data)
    return b"".join(chunks)


def _load_dashboard_control(path: Path | None, default_ttl_sec: float) -> dict:
    if path is None:
        return _dashboard_control_summary({}, active=False, age_sec=None)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _dashboard_control_summary({}, active=False, age_sec=None)
    except Exception:
        return _dashboard_control_summary({"mode": "error"}, active=False, age_sec=None)

    now = time.time()
    updated_at = _safe_float(raw.get("updated_at"), 0.0)
    hold_sec = max(0.0, _safe_float(raw.get("hold_sec"), default_ttl_sec))
    age_sec = now - updated_at if updated_at > 0 else None
    mode = str(raw.get("mode", "auto")).lower()
    active = False
    if mode == "park":
        active = True
    elif mode == "manual" and updated_at > 0:
        active = now <= (updated_at + hold_sec)
    return _dashboard_control_summary(raw, active=active, age_sec=age_sec)


def _dashboard_control_summary(raw: dict, active: bool, age_sec: float | None) -> dict:
    command = str(raw.get("command", "")).strip().upper()
    normalized_command = _normalize_manual_command(command)
    return {
        "mode": str(raw.get("mode", "auto")).lower(),
        "command": normalized_command or command,
        "command_valid": bool(not command or normalized_command),
        "label": str(raw.get("label", "")).strip(),
        "request_id": str(raw.get("request_id", "")).strip(),
        "updated_at": _safe_float(raw.get("updated_at"), 0.0),
        "hold_sec": max(0.0, _safe_float(raw.get("hold_sec"), 0.0)),
        "active": active,
        "age_sec": round(age_sec, 3) if age_sec is not None else None,
    }


def _safe_float(value, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _normalize_manual_command(command: str) -> str:
    command = re.sub(r"\s+", "", str(command).strip().upper())
    if not command:
        return ""
    if command in SIMPLE_COMMANDS:
        return command

    pair = PAIR_COMMAND_RE.fullmatch(command)
    if pair is not None:
        name = pair.group(1)
        first = int(pair.group(2))
        second = int(pair.group(3))
        if name == "TRACK" and abs(first) <= 1000 and abs(second) <= 1000:
            return f"{name},{first},{second}"
        if name == "SERVO" and 0 <= first <= 180 and 0 <= second <= 180:
            return f"{name},{first},{second}"
        if name == "STEP" and abs(first) <= 90 and abs(second) <= 90:
            return f"{name},{first},{second}"
        return ""

    axis = AXIS_COMMAND_RE.fullmatch(command)
    if axis is not None:
        name = axis.group(1)
        value = int(axis.group(2))
        if 0 <= value <= 180:
            return f"{name},{value}"
    return ""


def _auto_detect_serial_port() -> str:
    preferred = []
    for path in sorted(glob.glob("/dev/serial/by-id/*")):
        name = path.lower()
        if "ch340" in name or "usb-serial" in name or "1a86" in name or "7523" in name:
            return path
        preferred.append(path)
    tty_usb = sorted(glob.glob("/dev/ttyUSB*"))
    if len(tty_usb) == 1:
        return tty_usb[0]
    return preferred[0] if len(preferred) == 1 else ""


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX Runtime YOLO tracker for K1 deployment")
    parser.add_argument("--model", default="runs/detect/runs/solar_tracker/yolov8n_320_autolabel_e30/weights/best.onnx")
    parser.add_argument("--camera-index", type=int, default=1)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--camera-fps", type=float, default=0.0)
    parser.add_argument("--camera-backend", choices=("auto", "v4l2", "dshow", "any"), default="auto")
    parser.add_argument("--camera-fourcc", default="")
    parser.add_argument("--camera-buffer-size", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--sun-conf", type=float, default=0.22)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--provider", choices=("cpu", "auto"), default="cpu")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--detections-limit", type=int, default=8)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--status-file", default="")
    parser.add_argument("--snapshot-file", default="")
    parser.add_argument("--snapshot-every", type=int, default=0)
    parser.add_argument("--snapshot-quality", type=int, default=82)
    parser.add_argument("--reconnect-delay", type=float, default=2.0)
    parser.add_argument("--max-read-failures", type=int, default=10)
    parser.add_argument("--target-confirm-frames", type=int, default=1)
    parser.add_argument("--lost-protection-frames", type=int, default=5)
    parser.add_argument("--smooth-alpha", type=float, default=0.75)
    parser.add_argument("--bright-fallback", action="store_true")
    parser.add_argument("--bright-fallback-value", type=int, default=235)
    parser.add_argument("--bright-fallback-min-area-ratio", type=float, default=0.0008)
    parser.add_argument("--bright-fallback-max-area-ratio", type=float, default=0.22)
    parser.add_argument("--bright-fallback-confidence", type=float, default=0.24)
    parser.add_argument("--bright-fallback-prefer-below", type=float, default=0.30)
    parser.add_argument("--bright-fallback-min-fill-ratio", type=float, default=0.25)
    parser.add_argument("--bright-fallback-max-aspect-ratio", type=float, default=2.2)
    parser.add_argument("--bright-fallback-min-circularity", type=float, default=0.12)
    parser.add_argument("--bright-fallback-max-edge-touch-ratio", type=float, default=0.0)
    parser.add_argument("--sun-max-detections", type=int, default=2)
    parser.add_argument("--sun-merge-distance-ratio", type=float, default=0.32)
    parser.add_argument("--sun-brightness-weight", type=float, default=2.2)
    parser.add_argument("--sun-candidate-min-brightness-max", type=float, default=228.0)
    parser.add_argument("--sun-candidate-min-brightness-contrast", type=float, default=22.0)
    parser.add_argument("--sun-candidate-min-hotspot-ratio", type=float, default=0.018)
    parser.add_argument("--sun-candidate-min-brightness-std", type=float, default=18.0)
    parser.add_argument("--target-lock-distance-ratio", type=float, default=0.30)
    parser.add_argument("--target-switch-margin", type=float, default=0.22)
    parser.add_argument("--search-lock-min-frames", type=int, default=4)
    parser.add_argument("--search-lock-max-offset-ratio", type=float, default=0.32)
    parser.add_argument("--deadband-x", type=float, default=0.06)
    parser.add_argument("--deadband-y", type=float, default=0.06)
    parser.add_argument("--max-step-deg", type=float, default=3.0)
    parser.add_argument("--stm32-enable", action="store_true")
    parser.add_argument("--stm32-port", default="")
    parser.add_argument("--stm32-baud", type=int, default=115200)
    parser.add_argument("--stm32-command-min-interval-sec", type=float, default=0.10)
    parser.add_argument("--stm32-keepalive-interval-sec", type=float, default=1.0)
    parser.add_argument("--stm32-deadband-px", type=int, default=12)
    parser.add_argument("--stm32-scale-x", type=float, default=1.0)
    parser.add_argument("--stm32-scale-y", type=float, default=1.0)
    parser.add_argument("--stm32-max-abs-dx", type=int, default=320)
    parser.add_argument("--stm32-max-abs-dy", type=int, default=240)
    parser.add_argument("--stm32-center-deadband-px", type=int, default=4)
    parser.add_argument("--stm32-center-window-px", type=int, default=56)
    parser.add_argument("--stm32-center-scale", type=float, default=1.85)
    parser.add_argument("--stm32-center-min-command-px", type=int, default=24)
    parser.add_argument("--control-file", default="")
    parser.add_argument("--control-ttl-sec", type=float, default=0.45)
    parser.add_argument("--stm32-search-enable", action="store_true")
    parser.add_argument("--stm32-search-pan-min", type=int, default=45)
    parser.add_argument("--stm32-search-pan-max", type=int, default=135)
    parser.add_argument("--stm32-search-tilt", type=int, default=95)
    parser.add_argument("--stm32-search-step-deg", type=int, default=8)
    parser.add_argument("--stm32-search-interval-sec", type=float, default=0.35)
    parser.add_argument("--stm32-flip-x", action="store_true")
    parser.add_argument("--stm32-flip-y", action="store_true")
    parser.add_argument("--stm32-keepalive-command", default="GET")
    parser.add_argument("--stm32-park-on-lost", action="store_true")
    args = parser.parse_args()

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit("Install onnxruntime first.") from exc
    try:
        import spacemit_ort  # noqa: F401
    except ImportError:
        pass

    providers = _providers(ort, args.provider)
    print(json.dumps({"onnx_providers": providers}, ensure_ascii=False), flush=True)
    session_options = ort.SessionOptions()
    if args.threads > 0:
        session_options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(args.model, sess_options=session_options, providers=providers)
    input_name = session.get_inputs()[0].name

    config = VisionConfig(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        camera_fps=args.camera_fps,
        camera_backend=args.camera_backend,
        camera_fourcc=args.camera_fourcc,
        camera_buffer_size=args.camera_buffer_size,
    )
    cap = _open_camera_with_retry(config, args.reconnect_delay)
    bridge = None
    if args.stm32_enable:
        bridge = STM32GimbalBridge(
            port=args.stm32_port,
            baud=args.stm32_baud,
            command_min_interval_sec=args.stm32_command_min_interval_sec,
            keepalive_interval_sec=args.stm32_keepalive_interval_sec,
            deadband_px=args.stm32_deadband_px,
            scale_x=args.stm32_scale_x,
            scale_y=args.stm32_scale_y,
            max_abs_dx=args.stm32_max_abs_dx,
            max_abs_dy=args.stm32_max_abs_dy,
            center_deadband_px=args.stm32_center_deadband_px,
            center_window_px=args.stm32_center_window_px,
            center_scale=args.stm32_center_scale,
            center_min_command_px=args.stm32_center_min_command_px,
            control_file=args.control_file,
            control_ttl_sec=args.control_ttl_sec,
            search_enable=args.stm32_search_enable,
            search_pan_min=args.stm32_search_pan_min,
            search_pan_max=args.stm32_search_pan_max,
            search_tilt=args.stm32_search_tilt,
            search_step_deg=args.stm32_search_step_deg,
            search_interval_sec=args.stm32_search_interval_sec,
            flip_x=args.stm32_flip_x,
            flip_y=args.stm32_flip_y,
            keepalive_command=args.stm32_keepalive_command,
            park_on_lost=args.stm32_park_on_lost,
        )
    count = 0
    failed_reads = 0
    status_path = Path(args.status_file) if args.status_file else None
    snapshot_path = Path(args.snapshot_file) if args.snapshot_file else None
    control_path = Path(args.control_file) if args.control_file else None
    target_hits = 0
    target_misses = 0
    smoothed_target: dict | None = None
    selected_target: dict | None = None

    try:
        while True:
            loop_started = time.time()
            capture_started = time.time()
            ok, frame = cap.read()
            capture_ms = (time.time() - capture_started) * 1000.0
            if not ok or frame is None:
                failed_reads += 1
                event = {
                    "timestamp": round(time.time(), 4),
                    "frame_count": count,
                    "camera_ok": False,
                    "failed_reads": failed_reads,
                    "message": "Failed to read frame",
                }
                _write_status(status_path, event)
                if failed_reads >= args.max_read_failures:
                    print(json.dumps({**event, "action": "reconnect_camera"}, ensure_ascii=False), flush=True)
                    cap.release()
                    time.sleep(args.reconnect_delay)
                    cap = _open_camera_with_retry(config, args.reconnect_delay)
                    failed_reads = 0
                else:
                    print(json.dumps(event, ensure_ascii=False), flush=True)
                    time.sleep(0.1)
                continue
            failed_reads = 0
            preprocess_started = time.time()
            tensor, meta = _preprocess(frame, args.imgsz)
            preprocess_ms = (time.time() - preprocess_started) * 1000.0
            started = time.time()
            raw = session.run(None, {input_name: tensor})[0]
            infer_ms = (time.time() - started) * 1000.0
            postprocess_started = time.time()
            detections = _postprocess(raw, meta, frame.shape[1], frame.shape[0], args.conf, args.sun_conf, args.iou)
            sun_detections = [item for item in detections if item["class_name"] == "sun"]
            best_yolo_sun_conf = max((item["confidence"] for item in sun_detections), default=0.0)
            if args.bright_fallback and best_yolo_sun_conf < args.bright_fallback_prefer_below:
                fallback = _bright_fallback(frame, args)
                if fallback is not None:
                    detections.append(fallback)
                    detections.sort(key=lambda item: item["confidence"], reverse=True)
            _annotate_brightness(detections, frame)
            detections = _filter_sun_candidates(detections, args)
            detections = _dedupe_sun_detections(detections, frame.shape[1], frame.shape[0], args)
            postprocess_ms = (time.time() - postprocess_started) * 1000.0
            target = _choose_target(detections, frame.shape[1], frame.shape[0], args, selected_target)
            if target is None:
                selected_target = None
                target_hits = 0
                target_misses += 1
                smoothed_target = None
                target_for_control = None
            else:
                selected_target = dict(target)
                target_hits += 1
                target_misses = 0
                smoothed_target = _smooth_target(smoothed_target, target, args.smooth_alpha)
                target_for_control = smoothed_target if target_hits >= args.target_confirm_frames else None

            output = _tracking_output(target_for_control, frame.shape[1], frame.shape[0], args)
            lost_protection = target_misses >= args.lost_protection_frames
            dashboard_control = _load_dashboard_control(control_path, args.control_ttl_sec)
            if lost_protection:
                output["command_pan_delta"] = 0.0
                output["command_tilt_delta"] = 0.0
            output["frame_count"] = count
            output["frame_width"] = frame.shape[1]
            output["frame_height"] = frame.shape[0]
            output["camera_fps_requested"] = round(float(args.camera_fps), 2) if float(args.camera_fps) > 0 else 0.0
            output["camera_fps_reported"] = round(float(cap.get(cv2.CAP_PROP_FPS) or 0.0), 2)
            output["camera_fourcc"] = args.camera_fourcc or ""
            output["camera_ok"] = True
            output["raw_found"] = target is not None
            output["target_stable"] = target_for_control is not None
            output["target_hits"] = target_hits
            output["target_misses"] = target_misses
            output["lost_protection"] = lost_protection
            output["control_mode"] = "hold" if lost_protection else ("track" if target_for_control is not None else "search")
            output["dashboard_control"] = dashboard_control
            output["raw_target"] = _compact_target(target)
            output["infer_ms"] = round(infer_ms, 2)
            output["detections"] = [
                {
                    "class_name": item["class_name"],
                    "confidence": round(item["confidence"], 3),
                    "center_x": round(item["center_x"], 1),
                    "center_y": round(item["center_y"], 1),
                    "source": item.get("source", "yolo"),
                    "brightness": round(item.get("brightness_mean", 0.0), 1),
                }
                for item in detections[:args.detections_limit]
            ]
            if args.profile:
                output["timing_ms"] = {
                    "capture": round(capture_ms, 2),
                    "preprocess": round(preprocess_ms, 2),
                    "postprocess": round(postprocess_ms, 2),
                    "total": round((time.time() - loop_started) * 1000.0, 2),
                }
            if bridge is not None:
                bridge.maybe_send(output, frame.shape[1], frame.shape[0], dashboard_control)
                output["gimbal_search"] = bridge.search_state()
                output["stm32_state"] = bridge.lower_state()
            _write_status(status_path, output)
            _write_snapshot(snapshot_path, frame, detections, target_for_control, output, count, args)
            if _should_log(count, target, args.log_every):
                print(json.dumps(output, ensure_ascii=False), flush=True)

            if not args.headless:
                cv2.imshow("ONNX YOLO solar tracker", _draw(frame.copy(), detections, target, output))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            count += 1
            if args.frames and count >= args.frames:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if bridge is not None:
            bridge.close()


def _open_camera_with_retry(config: VisionConfig, reconnect_delay: float):
    while True:
        try:
            return open_camera(config)
        except RuntimeError as exc:
            print(
                json.dumps(
                    {
                        "timestamp": round(time.time(), 4),
                        "camera_ok": False,
                        "message": str(exc),
                        "action": "retry_open_camera",
                        "retry_delay_sec": reconnect_delay,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            time.sleep(reconnect_delay)


def _write_status(path: Path | None, data: dict) -> None:
    if path is None:
        return
    payload = {**data, "status_written_at": round(time.time(), 4)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _write_snapshot(
    path: Path | None,
    frame: np.ndarray,
    detections: list[dict],
    target: dict | None,
    output: dict,
    count: int,
    args: argparse.Namespace,
) -> None:
    if path is None or args.snapshot_every <= 0 or count % args.snapshot_every != 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    annotated = _draw(frame.copy(), detections, target, output)
    tmp_path = path.with_name(f"{path.name}.tmp.jpg")
    quality = max(30, min(95, int(args.snapshot_quality)))
    cv2.imwrite(str(tmp_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    tmp_path.replace(path)


def _providers(ort, provider: str) -> list[str]:
    available = ort.get_available_providers()
    if provider == "cpu":
        return ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else available

    providers: list[str] = []
    if "SpaceMITExecutionProvider" in available:
        providers.append("SpaceMITExecutionProvider")
    if "CPUExecutionProvider" in available:
        providers.append("CPUExecutionProvider")
    return providers or available


def _preprocess(frame: np.ndarray, imgsz: int) -> tuple[np.ndarray, dict[str, float]]:
    h, w = frame.shape[:2]
    scale = min(imgsz / w, imgsz / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    pad_x = (imgsz - new_w) // 2
    pad_y = (imgsz - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, :, :, :]
    return tensor, {"scale": scale, "pad_x": float(pad_x), "pad_y": float(pad_y)}


def _postprocess(
    raw: np.ndarray,
    meta: dict[str, float],
    width: int,
    height: int,
    conf_threshold: float,
    sun_conf_threshold: float,
    iou_threshold: float,
) -> list[dict]:
    predictions = raw[0]
    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T
    boxes_xywh = predictions[:, :4]
    scores = predictions[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    confidences = scores[np.arange(scores.shape[0]), class_ids]

    thresholds = np.full_like(confidences, conf_threshold, dtype=np.float32)
    thresholds[class_ids == 0] = min(conf_threshold, sun_conf_threshold)
    mask = confidences >= thresholds
    if not np.any(mask):
        return []

    filtered_boxes = boxes_xywh[mask].astype(np.float32, copy=False)
    kept_scores_arr = confidences[mask].astype(np.float32, copy=False)
    kept_classes_arr = class_ids[mask].astype(np.int32, copy=False)

    cx = filtered_boxes[:, 0]
    cy = filtered_boxes[:, 1]
    bw = filtered_boxes[:, 2]
    bh = filtered_boxes[:, 3]
    x0 = np.clip((cx - bw / 2.0 - meta["pad_x"]) / meta["scale"], 0.0, width - 1.0)
    y0 = np.clip((cy - bh / 2.0 - meta["pad_y"]) / meta["scale"], 0.0, height - 1.0)
    x1 = np.clip((cx + bw / 2.0 - meta["pad_x"]) / meta["scale"], 0.0, width - 1.0)
    y1 = np.clip((cy + bh / 2.0 - meta["pad_y"]) / meta["scale"], 0.0, height - 1.0)
    valid = (x1 > x0) & (y1 > y0)
    if not np.any(valid):
        return []

    x0 = x0[valid]
    y0 = y0[valid]
    x1 = x1[valid]
    y1 = y1[valid]
    kept_scores_arr = kept_scores_arr[valid]
    kept_classes_arr = kept_classes_arr[valid]
    widths = x1 - x0
    heights = y1 - y0
    boxes_arr = np.stack([x0, y0, widths, heights], axis=1).astype(np.int32)
    boxes = boxes_arr.tolist()
    kept_scores = kept_scores_arr.tolist()

    indices = cv2.dnn.NMSBoxes(boxes, kept_scores, min(conf_threshold, sun_conf_threshold), iou_threshold)
    detections: list[dict] = []
    if len(indices) == 0:
        return detections
    for idx in np.array(indices).reshape(-1):
        x, y, w, h = boxes[int(idx)]
        class_id = int(kept_classes_arr[int(idx)])
        detections.append(
            {
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id),
                "confidence": float(kept_scores_arr[int(idx)]),
                "x0": float(x),
                "y0": float(y),
                "x1": float(x + w),
                "y1": float(y + h),
                "area": float(w * h),
                "center_x": float(x + w / 2.0),
                "center_y": float(y + h / 2.0),
                "source": "yolo",
            }
        )
    detections.sort(key=lambda item: item["confidence"], reverse=True)
    return detections


def _bright_fallback(frame: np.ndarray, args: argparse.Namespace) -> dict | None:
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2]
    threshold = max(0, min(255, int(args.bright_fallback_value)))
    mask = (value >= threshold).astype(np.uint8) * 255
    mask = cv2.medianBlur(mask, 5)
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return None

    image_area = float(width * height)
    min_area = max(1.0, args.bright_fallback_min_area_ratio * image_area)
    max_area = max(min_area, args.bright_fallback_max_area_ratio * image_area)
    candidates: list[tuple[float, int, dict[str, float]]] = []
    for label in range(1, count):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if not (min_area <= area <= max_area):
            continue
        metrics = _bright_fallback_shape_metrics(labels, stats, label, width, height)
        if not _passes_bright_fallback_shape(metrics, args):
            continue
        candidates.append((area, label, metrics))
    if not candidates:
        return None

    area, label, metrics = max(candidates, key=lambda item: item[0])
    x = float(stats[label, cv2.CC_STAT_LEFT])
    y = float(stats[label, cv2.CC_STAT_TOP])
    w = float(stats[label, cv2.CC_STAT_WIDTH])
    h = float(stats[label, cv2.CC_STAT_HEIGHT])
    cx, cy = centroids[label]
    confidence = max(0.01, min(0.99, float(args.bright_fallback_confidence)))
    component_values = value[labels == label]
    return {
        "class_id": 0,
        "class_name": "sun",
        "confidence": confidence,
        "x0": x,
        "y0": y,
        "x1": x + w,
        "y1": y + h,
        "area": area,
        "center_x": float(cx),
        "center_y": float(cy),
        "brightness_mean": float(component_values.mean()) if component_values.size else 0.0,
        "brightness_max": float(component_values.max()) if component_values.size else 0.0,
        "fill_ratio": metrics["fill_ratio"],
        "aspect_ratio": metrics["aspect_ratio"],
        "circularity": metrics["circularity"],
        "edge_touch_ratio": metrics["edge_touch_ratio"],
        "source": "bright_fallback",
    }


def _bright_fallback_shape_metrics(
    labels: np.ndarray,
    stats: np.ndarray,
    label: int,
    frame_width: int,
    frame_height: int,
) -> dict[str, float]:
    area = float(stats[label, cv2.CC_STAT_AREA])
    x = int(stats[label, cv2.CC_STAT_LEFT])
    y = int(stats[label, cv2.CC_STAT_TOP])
    w = max(1, int(stats[label, cv2.CC_STAT_WIDTH]))
    h = max(1, int(stats[label, cv2.CC_STAT_HEIGHT]))
    bbox_area = float(w * h)
    component_mask = (labels[y:y + h, x:x + w] == label).astype(np.uint8) * 255
    contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = max((float(cv2.arcLength(contour, True)) for contour in contours), default=0.0)
    circularity = 0.0 if perimeter <= 0 else float(4.0 * np.pi * area / (perimeter * perimeter))
    aspect_ratio = max(w / max(1.0, float(h)), h / max(1.0, float(w)))
    fill_ratio = area / max(1.0, bbox_area)
    edge_touch_ratio = float(
        (1 if x <= 2 else 0)
        + (1 if y <= 2 else 0)
        + (1 if x + w >= frame_width - 2 else 0)
        + (1 if y + h >= frame_height - 2 else 0)
    ) / 4.0
    return {
        "fill_ratio": float(fill_ratio),
        "aspect_ratio": float(aspect_ratio),
        "circularity": float(circularity),
        "edge_touch_ratio": edge_touch_ratio,
    }


def _passes_bright_fallback_shape(metrics: dict[str, float], args: argparse.Namespace) -> bool:
    if metrics["fill_ratio"] < float(args.bright_fallback_min_fill_ratio):
        return False
    if metrics["aspect_ratio"] > float(args.bright_fallback_max_aspect_ratio):
        return False
    if metrics["circularity"] < float(args.bright_fallback_min_circularity):
        return False
    if metrics.get("edge_touch_ratio", 0.0) > float(args.bright_fallback_max_edge_touch_ratio):
        return False
    return True


def _annotate_brightness(detections: list[dict], frame: np.ndarray) -> None:
    if not detections:
        return
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2]
    saturation = hsv[:, :, 1]
    height, width = value.shape[:2]
    for item in detections:
        x0 = max(0, min(width - 1, int(item["x0"])))
        y0 = max(0, min(height - 1, int(item["y0"])))
        x1 = max(x0 + 1, min(width, int(item["x1"])))
        y1 = max(y0 + 1, min(height, int(item["y1"])))
        roi = value[y0:y1, x0:x1]
        sat_roi = saturation[y0:y1, x0:x1]
        if roi.size == 0:
            item["brightness_mean"] = 0.0
            item["brightness_max"] = 0.0
            item["brightness_std"] = 0.0
            item["hotspot_ratio"] = 0.0
            item["saturation_mean"] = 0.0
            continue
        high = roi[roi >= max(180, np.percentile(roi, 85))]
        item["brightness_mean"] = float(high.mean() if high.size else roi.mean())
        item["brightness_max"] = float(roi.max())
        item["brightness_std"] = float(roi.std())
        item["hotspot_ratio"] = float(np.mean(roi >= 245))
        item["saturation_mean"] = float(sat_roi.mean()) if sat_roi.size else 0.0


def _filter_sun_candidates(detections: list[dict], args: argparse.Namespace) -> list[dict]:
    filtered: list[dict] = []
    for item in detections:
        if item["class_name"] != "sun":
            filtered.append(item)
            continue
        if _is_valid_sun_candidate(item, args):
            filtered.append(item)
    return filtered


def _is_valid_sun_candidate(item: dict, args: argparse.Namespace) -> bool:
    if item.get("source") == "bright_fallback":
        metrics = {
            "fill_ratio": float(item.get("fill_ratio", 1.0)),
            "aspect_ratio": float(item.get("aspect_ratio", 1.0)),
            "circularity": float(item.get("circularity", 1.0)),
            "edge_touch_ratio": float(item.get("edge_touch_ratio", 0.0)),
        }
        return _passes_bright_fallback_shape(metrics, args)

    brightness_max = float(item.get("brightness_max", 0.0))
    brightness_mean = float(item.get("brightness_mean", 0.0))
    brightness_std = float(item.get("brightness_std", 0.0))
    hotspot_ratio = float(item.get("hotspot_ratio", 0.0))
    contrast = brightness_max - brightness_mean

    if brightness_max >= float(args.sun_candidate_min_brightness_max):
        return True

    if hotspot_ratio >= float(args.sun_candidate_min_hotspot_ratio):
        return True

    if contrast >= float(args.sun_candidate_min_brightness_contrast) and brightness_std >= float(args.sun_candidate_min_brightness_std):
        return True

    return False


def _dedupe_sun_detections(detections: list[dict], width: int, height: int, args: argparse.Namespace) -> list[dict]:
    suns = [item for item in detections if item["class_name"] == "sun"]
    others = [item for item in detections if item["class_name"] != "sun"]
    if len(suns) <= 1:
        return detections

    merge_distance = max(1.0, min(width, height) * args.sun_merge_distance_ratio)
    clusters: list[list[dict]] = []
    for item in sorted(suns, key=_sun_rank, reverse=True):
        for cluster in clusters:
            if _distance(item, _cluster_center(cluster)) <= merge_distance:
                cluster.append(item)
                break
        else:
            clusters.append([item])

    merged = [_best_sun(cluster) for cluster in clusters]
    merged.sort(key=_sun_rank, reverse=True)
    if args.sun_max_detections > 0:
        merged = merged[: args.sun_max_detections]
    return sorted(merged + others, key=lambda item: item["confidence"], reverse=True)


def _sun_rank(item: dict) -> float:
    brightness = max(float(item.get("brightness_mean", 0.0)), float(item.get("brightness_max", 0.0)) * 0.92) / 255.0
    return (brightness ** 2.2) * (0.45 + float(item["confidence"])) * (float(item["area"]) ** 0.18) * _source_weight(item)


def _best_sun(items: list[dict]) -> dict:
    return max(items, key=_sun_rank)


def _cluster_center(items: list[dict]) -> dict:
    total = sum(max(1.0, float(item.get("area", 1.0))) for item in items)
    return {
        "center_x": sum(float(item["center_x"]) * max(1.0, float(item.get("area", 1.0))) for item in items) / total,
        "center_y": sum(float(item["center_y"]) * max(1.0, float(item.get("area", 1.0))) for item in items) / total,
    }


def _distance(item: dict, center: dict) -> float:
    dx = float(item["center_x"]) - float(center["center_x"])
    dy = float(item["center_y"]) - float(center["center_y"])
    return float((dx * dx + dy * dy) ** 0.5)


def _should_log(count: int, target: dict | None, log_every: int) -> bool:
    if target is not None:
        return True
    return log_every <= 1 or count % log_every == 0


def _smooth_target(previous: dict | None, current: dict, alpha: float) -> dict:
    if previous is None:
        return dict(current)
    alpha = max(0.0, min(1.0, alpha))
    smoothed = dict(current)
    smoothed["center_x"] = alpha * current["center_x"] + (1.0 - alpha) * previous["center_x"]
    smoothed["center_y"] = alpha * current["center_y"] + (1.0 - alpha) * previous["center_y"]
    return smoothed


def _compact_target(target: dict | None) -> dict | None:
    if target is None:
        return None
    return {
        "class_name": target["class_name"],
        "confidence": round(float(target["confidence"]), 4),
        "center_x": round(float(target["center_x"]), 2),
        "center_y": round(float(target["center_y"]), 2),
        "brightness": round(float(target.get("brightness_mean", 0.0)), 2),
        "source": target.get("source", "yolo"),
    }


def _choose_target(
    detections: list[dict],
    width: int,
    height: int,
    args: argparse.Namespace,
    previous_target: dict | None,
) -> dict | None:
    suns = [item for item in detections if item["class_name"] == "sun"]
    if not suns:
        return None
    fallback_suns = [item for item in suns if item.get("source") == "bright_fallback"]
    yolo_suns = [item for item in suns if item.get("source") != "bright_fallback"]
    best_yolo_conf = max((item["confidence"] for item in yolo_suns), default=0.0)
    candidates = fallback_suns if fallback_suns and best_yolo_conf < args.bright_fallback_prefer_below else suns
    return _pick_sticky_target(candidates, width, height, args, previous_target)


def _target_rank(item: dict, args: argparse.Namespace) -> float:
    brightness = max(float(item.get("brightness_mean", 0.0)), float(item.get("brightness_max", 0.0)) * 0.92) / 255.0
    brightness_weight = max(0.0, float(args.sun_brightness_weight))
    return (brightness ** brightness_weight) * (0.35 + float(item["confidence"])) * (float(item["area"]) ** 0.12) * _source_weight(item)


def _source_weight(item: dict) -> float:
    if item.get("source") == "bright_fallback":
        return 1.18
    return 1.0


def _pick_sticky_target(
    candidates: list[dict],
    width: int,
    height: int,
    args: argparse.Namespace,
    previous_target: dict | None,
) -> dict:
    ranked = sorted(
        ((_target_rank(item, args), item) for item in candidates),
        key=lambda pair: pair[0],
        reverse=True,
    )
    best_score, best_item = ranked[0]
    if previous_target is None:
        return best_item

    lock_distance = max(18.0, min(width, height) * max(0.05, float(args.target_lock_distance_ratio)))
    switch_margin = max(0.0, min(0.9, float(args.target_switch_margin)))
    previous_x = float(previous_target.get("center_x", -9999.0))
    previous_y = float(previous_target.get("center_y", -9999.0))

    nearest_match: dict | None = None
    nearest_score = 0.0
    nearest_distance = float("inf")
    for score, item in ranked:
        distance = ((float(item["center_x"]) - previous_x) ** 2 + (float(item["center_y"]) - previous_y) ** 2) ** 0.5
        if distance < nearest_distance:
            nearest_distance = distance
            nearest_match = item
            nearest_score = score

    if nearest_match is None or nearest_distance > lock_distance:
        return best_item

    if nearest_score >= best_score * (1.0 - switch_margin):
        return nearest_match
    return best_item


def _tracking_output(target: dict | None, width: int, height: int, args: argparse.Namespace) -> dict:
    if target is None:
        return {
            "timestamp": round(time.time(), 4),
            "found": False,
            "target": None,
            "offset_x": 0.0,
            "offset_y": 0.0,
            "command_pan_delta": 0.0,
            "command_tilt_delta": 0.0,
        }
    offset_x = (target["center_x"] - width / 2.0) / (width / 2.0)
    offset_y = (target["center_y"] - height / 2.0) / (height / 2.0)
    pan_delta = _offset_to_step(offset_x, args.deadband_x, args.max_step_deg)
    tilt_delta = -_offset_to_step(offset_y, args.deadband_y, args.max_step_deg)
    return {
        "timestamp": round(time.time(), 4),
        "found": True,
        "target": {
            "class_name": target["class_name"],
            "confidence": round(target["confidence"], 4),
            "center_x": round(target["center_x"], 2),
            "center_y": round(target["center_y"], 2),
            "brightness": round(float(target.get("brightness_mean", 0.0)), 2),
            "source": target.get("source", "yolo"),
        },
        "offset_x": round(offset_x, 4),
        "offset_y": round(offset_y, 4),
        "command_pan_delta": round(pan_delta, 4),
        "command_tilt_delta": round(tilt_delta, 4),
    }


def _offset_to_step(offset: float, deadband: float, max_step_deg: float) -> float:
    if abs(offset) < deadband:
        return 0.0
    normalized = (abs(offset) - deadband) / max(1e-6, 1.0 - deadband)
    step = min(max_step_deg, max_step_deg * normalized)
    return -step if offset < 0 else step


def _draw(frame: np.ndarray, detections: list[dict], target: dict | None, output: dict) -> np.ndarray:
    colors = {"sun": (0, 255, 255), "solar_panel": (0, 220, 0), "reflection": (0, 80, 255)}
    for item in detections:
        color = colors.get(item["class_name"], (255, 255, 255))
        if item.get("source") == "bright_fallback":
            color = (0, 180, 255)
        x0, y0, x1, y1 = int(item["x0"]), int(item["y0"]), int(item["x1"]), int(item["y1"])
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
        suffix = " fallback" if item.get("source") == "bright_fallback" else ""
        cv2.putText(
            frame,
            f"{item['class_name']} {item['confidence']:.2f}{suffix}",
            (x0, max(18, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
    h, w = frame.shape[:2]
    cv2.line(frame, (w // 2, 0), (w // 2, h), (120, 120, 120), 1)
    cv2.line(frame, (0, h // 2), (w, h // 2), (120, 120, 120), 1)
    status = "not found"
    color = (0, 0, 255)
    if target is not None:
        color = (0, 255, 0)
        cv2.line(frame, (w // 2, h // 2), (int(target["center_x"]), int(target["center_y"])), (0, 255, 255), 2)
        status = (
            f"sun dx={output['offset_x']:+.2f} dy={output['offset_y']:+.2f} "
            f"pan={output['command_pan_delta']:+.1f} tilt={output['command_tilt_delta']:+.1f}"
        )
    cv2.putText(frame, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    return frame


if __name__ == "__main__":
    main()
