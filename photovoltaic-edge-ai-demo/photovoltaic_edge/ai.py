from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Deque

from .config import AIConfig
from .state import Diagnosis, SensorSample


class EdgeAIDiagnoser:
    def __init__(self, config: AIConfig) -> None:
        self._config = config
        self._power_window: Deque[tuple[float, float]] = deque(maxlen=90)
        self._onnx = None
        if config.onnx_model_path:
            self._onnx = self._try_load_onnx(config.onnx_model_path)

    def predict(self, sample: SensorSample) -> Diagnosis:
        self._power_window.append((sample.timestamp, sample.pv_power))
        if self._onnx is not None:
            score = self._predict_onnx(sample)
        else:
            score = self._predict_local_linear(sample)

        trend = self._power_trend()
        fault_type, reason = self._classify_fault(sample, trend)
        level = self._level(score)
        action = self._action_for(level, fault_type)
        return Diagnosis(
            abnormal_score=round(score, 3),
            level=level,
            fault_type=fault_type,
            reason=reason,
            action=action,
            trend_power_60s=round(trend, 3),
        )

    def _try_load_onnx(self, model_path: str):
        path = Path(model_path)
        if not path.exists():
            return None
        try:
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            if "SpaceMITExecutionProvider" in ort.get_available_providers():
                providers.insert(0, "SpaceMITExecutionProvider")
            return ort.InferenceSession(str(path), providers=providers)
        except Exception:
            return None

    def _predict_onnx(self, sample: SensorSample) -> float:
        import numpy as np

        features = np.array([self._feature_vector(sample)], dtype=np.float32)
        input_name = self._onnx.get_inputs()[0].name
        result = self._onnx.run(None, {input_name: features})[0]
        return float(max(0.0, min(1.0, result.reshape(-1)[0])))

    def _predict_local_linear(self, sample: SensorSample) -> float:
        # Lightweight local model for the first demo. Later replace by a
        # trained/quantized ONNX model using SpaceMITExecutionProvider.
        f = self._feature_vector(sample)
        weights = [0.55, -0.35, 0.65, 0.72, 0.5, 0.45, 0.38]
        bias = -0.72
        z = bias + sum(w * x for w, x in zip(weights, f))
        return 1.0 / (1.0 + math.exp(-z))

    def _feature_vector(self, sample: SensorSample) -> list[float]:
        pv_power = sample.pv_power
        temp_norm = (sample.temperature - 35.0) / 18.0
        low_power = (28.0 - pv_power) / 28.0
        low_soc = (0.35 - sample.estimated_soc) / 0.35
        load_ratio = sample.load_power / max(1.0, pv_power)
        voltage_drop = (10.8 - sample.battery_voltage) / 1.2
        current_drop = (0.6 - sample.pv_current) / 0.6
        trend_down = -self._power_trend() / 10.0
        raw = [low_power, sample.estimated_soc, low_soc, temp_norm, load_ratio, voltage_drop, current_drop + trend_down]
        return [max(-2.0, min(2.0, x)) for x in raw]

    def _power_trend(self) -> float:
        points = list(self._power_window)
        if len(points) < 8:
            return 0.0
        recent = points[-min(len(points), 60) :]
        t0 = recent[0][0]
        xs = [p[0] - t0 for p in recent]
        ys = [p[1] for p in recent]
        x_mean = sum(xs) / len(xs)
        y_mean = sum(ys) / len(ys)
        denom = sum((x - x_mean) ** 2 for x in xs)
        if denom == 0:
            return 0.0
        slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom
        return slope * 60.0

    def _classify_fault(self, sample: SensorSample, trend: float) -> tuple[str, str]:
        if sample.temperature >= 48.0:
            return "over_temperature", "温度过高，疑似散热不足或环境温升"
        if sample.battery_voltage <= 10.8 or sample.estimated_soc <= 0.25:
            return "low_battery", "储能电池电压或 SOC 偏低"
        if sample.load_power > max(12.0, sample.pv_power * 1.25):
            return "load_surge", "负载功率超过当前光伏输入能力"
        if sample.pv_current < 0.45 and sample.pv_voltage > 16.0:
            return "pv_low_current", "光伏电流偏低，疑似遮挡、接线异常或光照不足"
        if trend < -8.0:
            return "efficiency_drop", "光伏输出功率持续下降，建议检查遮挡与 MPPT 状态"
        return "normal", "运行状态正常"

    def _level(self, score: float) -> str:
        if score >= self._config.critical_threshold:
            return "critical"
        if score >= self._config.abnormal_threshold:
            return "warning"
        return "normal"

    def _action_for(self, level: str, fault_type: str) -> str:
        if level == "critical" and fault_type in {"low_battery", "load_surge"}:
            return "切断非关键负载并触发声光告警"
        if fault_type == "over_temperature":
            return "开启散热风扇并提示检查散热"
        if level == "warning":
            return "保持供电，记录异常并提示人工复核"
        return "维持自动运行"
