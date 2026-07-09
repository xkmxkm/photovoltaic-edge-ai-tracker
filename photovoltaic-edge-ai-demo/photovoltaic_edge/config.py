from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8080


@dataclass(frozen=True)
class SensorConfig:
    mode: str = "simulated"
    i2c_bus: int = 4
    i2c_address: int = 0x40
    serial_port: str = ""
    serial_baud: int = 115200
    serial_timeout_sec: float = 0.4
    serial_request: str = "GET"
    serial_battery_voltage_hint: float = 12.0
    serial_temperature_hint: float = 30.0


@dataclass(frozen=True)
class ControlConfig:
    mode: str = "mock"
    relay_pin: int = 70
    fan_pin: int = 71
    buzzer_pin: int = 72


@dataclass(frozen=True)
class AIConfig:
    model: str = "qwen3:0.6b"
    provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    llama_cpp_base_url: str = "http://127.0.0.1:18080"
    onnx_model_path: str = ""
    abnormal_threshold: float = 0.62
    critical_threshold: float = 0.82
    prompt_history_limit: int = 1
    similar_qa_limit: int = 1
    summary_history_limit: int = 4
    max_output_tokens: int = 48
    llm_timeout_sec: float = 12.0
    enable_llm_cache: bool = True


@dataclass(frozen=True)
class AppConfig:
    sample_interval_sec: float = 1.0
    history_size: int = 300
    server: ServerConfig = ServerConfig()
    sensor: SensorConfig = SensorConfig()
    control: ControlConfig = ControlConfig()
    ai: AIConfig = AIConfig()


def _parse_int(value: Any, default: int = 0) -> int:
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clamp_float(value: Any, default: float, min_value: float, max_value: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = default
    if not math.isfinite(parsed):
        parsed = default
    return max(min_value, min(max_value, parsed))


def _clamp_int(value: Any, default: int, min_value: int, max_value: int) -> int:
    return int(_clamp_float(value, float(default), float(min_value), float(max_value)))


def _parse_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "y"}:
        return True
    if text in {"0", "false", "no", "off", "n"}:
        return False
    return default


def load_config(path: str | Path = "config.json") -> AppConfig:
    config_path = Path(path)
    if not config_path.exists():
        return AppConfig()

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    server = raw.get("server", {})
    sensor = raw.get("sensor", {})
    control = raw.get("control", {})
    ai = raw.get("ai", {})
    abnormal_threshold = _clamp_float(ai.get("abnormal_threshold", 0.62), 0.62, 0.0, 1.0)
    critical_threshold = max(
        abnormal_threshold,
        _clamp_float(ai.get("critical_threshold", 0.82), 0.82, 0.0, 1.0),
    )

    return AppConfig(
        sample_interval_sec=_clamp_float(raw.get("sample_interval_sec", 1.0), 1.0, 0.2, 60.0),
        history_size=_clamp_int(raw.get("history_size", 300), 300, 10, 5000),
        server=ServerConfig(
            host=str(server.get("host", "127.0.0.1")).strip() or "127.0.0.1",
            port=_clamp_int(server.get("port", 8080), 8080, 1, 65535),
        ),
        sensor=SensorConfig(
            mode=str(sensor.get("mode", "simulated")).strip().lower() or "simulated",
            i2c_bus=_clamp_int(sensor.get("i2c_bus", 4), 4, 0, 16),
            i2c_address=_clamp_int(_parse_int(sensor.get("i2c_address", 0x40), 0x40), 0x40, 0x03, 0x77),
            serial_port=str(sensor.get("serial_port", "")),
            serial_baud=_clamp_int(sensor.get("serial_baud", 115200), 115200, 1200, 1000000),
            serial_timeout_sec=_clamp_float(sensor.get("serial_timeout_sec", 0.4), 0.4, 0.05, 5.0),
            serial_request=str(sensor.get("serial_request", "GET")),
            serial_battery_voltage_hint=_clamp_float(sensor.get("serial_battery_voltage_hint", 12.0), 12.0, 0.0, 80.0),
            serial_temperature_hint=_clamp_float(sensor.get("serial_temperature_hint", 30.0), 30.0, -40.0, 125.0),
        ),
        control=ControlConfig(
            mode=str(control.get("mode", "mock")).strip().lower() or "mock",
            relay_pin=_clamp_int(control.get("relay_pin", 70), 70, 0, 512),
            fan_pin=_clamp_int(control.get("fan_pin", 71), 71, 0, 512),
            buzzer_pin=_clamp_int(control.get("buzzer_pin", 72), 72, 0, 512),
        ),
        ai=AIConfig(
            model=str(ai.get("model", "qwen3:0.6b")),
            provider=str(ai.get("provider", "ollama")).strip().lower() or "ollama",
            ollama_base_url=str(ai.get("ollama_base_url", "http://127.0.0.1:11434")),
            llama_cpp_base_url=str(ai.get("llama_cpp_base_url", "http://127.0.0.1:18080")),
            onnx_model_path=str(ai.get("onnx_model_path", "")),
            abnormal_threshold=abnormal_threshold,
            critical_threshold=critical_threshold,
            prompt_history_limit=_clamp_int(ai.get("prompt_history_limit", 1), 1, 0, 8),
            similar_qa_limit=_clamp_int(ai.get("similar_qa_limit", 1), 1, 0, 8),
            summary_history_limit=_clamp_int(ai.get("summary_history_limit", 4), 4, 0, 20),
            max_output_tokens=_clamp_int(ai.get("max_output_tokens", 48), 48, 16, 512),
            llm_timeout_sec=_clamp_float(ai.get("llm_timeout_sec", 12.0), 12.0, 1.0, 120.0),
            enable_llm_cache=_parse_bool(ai.get("enable_llm_cache", True), True),
        ),
    )
