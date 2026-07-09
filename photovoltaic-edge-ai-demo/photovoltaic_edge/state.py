from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from threading import Lock
from typing import Any, Deque


@dataclass
class SensorSample:
    timestamp: float
    pv_voltage: float
    pv_current: float
    battery_voltage: float
    battery_current: float
    temperature: float
    load_current: float

    @property
    def pv_power(self) -> float:
        return self.pv_voltage * self.pv_current

    @property
    def load_power(self) -> float:
        return self.battery_voltage * self.load_current

    @property
    def estimated_soc(self) -> float:
        # 3S lithium pack rough estimate. Replace with BMS SOC when available.
        soc = (self.battery_voltage - 9.6) / (12.6 - 9.6)
        return max(0.0, min(1.0, soc))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["pv_power"] = round(self.pv_power, 3)
        data["load_power"] = round(self.load_power, 3)
        data["estimated_soc"] = round(self.estimated_soc, 3)
        data["time_text"] = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        return data


@dataclass
class Diagnosis:
    abnormal_score: float
    level: str
    fault_type: str
    reason: str
    action: str
    trend_power_60s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ControlState:
    relay_on: bool = True
    fan_on: bool = False
    buzzer_on: bool = False
    mode: str = "auto"
    last_action: str = "初始化"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def clone(self) -> "ControlState":
        return replace(self)


class RuntimeState:
    def __init__(self, history_size: int) -> None:
        self._lock = Lock()
        self._history: Deque[dict[str, Any]] = deque(maxlen=history_size)
        self._latest_sample: SensorSample | None = None
        self._latest_diagnosis: Diagnosis | None = None
        self._control = ControlState()
        self.started_at = time.time()

    def update_sample(self, sample: SensorSample, diagnosis: Diagnosis, control: ControlState) -> None:
        record = {
            "sample": sample.to_dict(),
            "diagnosis": diagnosis.to_dict(),
            "control": control.to_dict(),
        }
        with self._lock:
            self._latest_sample = sample
            self._latest_diagnosis = diagnosis
            self._control = control
            self._history.append(record)

    def set_mode(self, mode: str) -> ControlState:
        with self._lock:
            self._control.mode = mode
            self._control.last_action = f"切换到 {mode} 模式"
            return self._control.clone()

    def current_control(self) -> ControlState:
        with self._lock:
            return self._control.clone()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "uptime_sec": round(time.time() - self.started_at, 1),
                "sample": self._latest_sample.to_dict() if self._latest_sample else None,
                "diagnosis": self._latest_diagnosis.to_dict() if self._latest_diagnosis else None,
                "control": self._control.clone().to_dict(),
            }

    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history)

    def latest_fault_type(self) -> str:
        with self._lock:
            if self._latest_diagnosis is None:
                return ""
            return self._latest_diagnosis.fault_type

    def latest_level(self) -> str:
        with self._lock:
            if self._latest_diagnosis is None:
                return ""
            return self._latest_diagnosis.level
