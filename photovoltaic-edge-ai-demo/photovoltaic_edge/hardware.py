from __future__ import annotations

import math
import random
import time
from abc import ABC, abstractmethod

from .config import SensorConfig
from .state import SensorSample


class SensorReader(ABC):
    @abstractmethod
    def read(self) -> SensorSample:
        raise NotImplementedError


class SimulatedSensorReader(SensorReader):
    def __init__(self) -> None:
        self._start = time.time()

    def read(self) -> SensorSample:
        elapsed = time.time() - self._start
        daylight = max(0.05, math.sin(elapsed / 90.0) * 0.55 + 0.45)
        cloud_shadow = 0.7 if int(elapsed) % 47 in range(12, 20) else 1.0
        heat_event = 9.0 if int(elapsed) % 83 in range(45, 56) else 0.0
        load_surge = 0.9 if int(elapsed) % 67 in range(22, 31) else 0.0

        pv_voltage = 17.5 + random.uniform(-0.35, 0.35)
        pv_current = max(0.0, 2.1 * daylight * cloud_shadow + random.uniform(-0.08, 0.08))
        battery_voltage = 11.7 + 0.45 * math.sin(elapsed / 120.0) + random.uniform(-0.04, 0.04)
        battery_current = pv_current * 0.45 - 0.35 - load_surge * 0.2
        temperature = 31.0 + 8.0 * daylight + heat_event + random.uniform(-0.5, 0.5)
        load_current = 0.55 + load_surge + random.uniform(-0.05, 0.05)

        return SensorSample(
            timestamp=time.time(),
            pv_voltage=round(pv_voltage, 3),
            pv_current=round(pv_current, 3),
            battery_voltage=round(battery_voltage, 3),
            battery_current=round(battery_current, 3),
            temperature=round(temperature, 3),
            load_current=round(load_current, 3),
        )


class I2CSensorReader(SensorReader):
    """I2C smoke reader used during K1/Bianbu board bring-up.

    K1 does not expose ADC directly through Python. In the real build, use an
    I2C power monitor or ADC module, then map its registers to SensorSample.
    """

    def __init__(self, config: SensorConfig) -> None:
        try:
            from smbus2 import SMBus
        except ImportError as exc:
            raise RuntimeError("I2C mode requires smbus2: python3 -m pip install smbus2") from exc

        self._bus = SMBus(config.i2c_bus)
        self._address = config.i2c_address

    def read(self) -> SensorSample:
        raw = self._bus.read_byte_data(self._address, 0x00)
        voltage_hint = 10.0 + raw / 255.0 * 4.0
        return SensorSample(
            timestamp=time.time(),
            pv_voltage=18.0,
            pv_current=1.0,
            battery_voltage=voltage_hint,
            battery_current=0.2,
            temperature=30.0,
            load_current=0.4,
        )


class SerialSensorReader(SensorReader):
    """Read STM32 status frames over CH340/USB serial.

    The lower controller already emits `STAT,...` lines and accepts `GET`.
    This reader polls the serial port, requests one fresh status frame, and
    maps the available fields into the upper AI's SensorSample structure.
    """

    def __init__(self, config: SensorConfig) -> None:
        try:
            import serial
            from serial.tools import list_ports
        except ImportError as exc:
            raise RuntimeError("serial mode requires pyserial: python -m pip install pyserial") from exc

        port = config.serial_port.strip() or _auto_detect_serial_port(list_ports)
        if not port:
            raise RuntimeError("serial mode requires sensor.serial_port or a detectable CH340/USB-SERIAL port")

        self._serial = serial.Serial(
            port=port,
            baudrate=config.serial_baud,
            timeout=config.serial_timeout_sec,
            write_timeout=config.serial_timeout_sec,
        )
        self._serial.reset_input_buffer()
        self._serial.reset_output_buffer()
        self._request = config.serial_request.strip()
        self._battery_voltage_hint = config.serial_battery_voltage_hint
        self._temperature_hint = config.serial_temperature_hint
        self._last_sample: SensorSample | None = None

    def read(self) -> SensorSample:
        if self._request:
            try:
                self._serial.write((self._request + "\r\n").encode("utf-8"))
                self._serial.flush()
            except Exception:
                return self._last_sample or self._fallback_sample()

        deadline = time.time() + max(0.2, self._serial.timeout or 0.4) + 0.6
        while time.time() < deadline:
            try:
                line = self._serial.readline().decode("utf-8", errors="replace").strip()
            except Exception:
                break
            if not line:
                continue
            sample = self._parse_line(line)
            if sample is not None:
                self._last_sample = sample
                return sample

        return self._last_sample or self._fallback_sample()

    def _fallback_sample(self) -> SensorSample:
        sample = SensorSample(
            timestamp=time.time(),
            pv_voltage=0.0,
            pv_current=0.0,
            battery_voltage=self._battery_voltage_hint,
            battery_current=0.0,
            temperature=self._temperature_hint,
            load_current=0.0,
        )
        self._last_sample = sample
        return sample

    def _parse_line(self, line: str) -> SensorSample | None:
        if not line.startswith("STAT,"):
            return None

        fields = _parse_key_value_frame(line)
        if not fields:
            return None

        now = time.time()
        pv_mv = _float_field_any(fields, ("pv_mv", "bus_mv", "voltage_mv"))
        pv_ma = _float_field_any(fields, ("pv_ma", "current_ma"))
        pv_mw = _float_field_any(fields, ("pv_mw", "power_mw"))
        battery_mv = _float_field_any(fields, ("battery_mv", "bat_mv", "vbatt_mv"))
        battery_ma = _float_field_any(fields, ("battery_ma", "bat_ma", "ibatt_ma"), 0.0)
        temp_c = _float_field_any(fields, ("temp_c", "temperature_c"), self._temperature_hint)
        load_ma = _float_field_any(fields, ("load_ma", "load_current_ma"), 0.0)

        pv_voltage = _bounded(pv_mv / 1000.0 if pv_mv is not None else 0.0, 0.0, 80.0)
        pv_current = 0.0
        if pv_ma is not None:
            pv_current = _bounded(abs(pv_ma) / 1000.0, 0.0, 40.0)
        elif pv_mw is not None and pv_voltage > 0.001:
            pv_current = _bounded(abs(pv_mw / pv_voltage) / 1000.0, 0.0, 40.0)

        if battery_mv is None:
            battery_mv = self._battery_voltage_hint * 1000.0

        return SensorSample(
            timestamp=now,
            pv_voltage=round(pv_voltage, 3),
            pv_current=round(pv_current, 3),
            battery_voltage=round(_bounded(battery_mv / 1000.0, 0.0, 80.0), 3),
            battery_current=round(_bounded(battery_ma / 1000.0, -40.0, 40.0), 3),
            temperature=round(_bounded(temp_c, -40.0, 125.0), 3),
            load_current=round(_bounded(load_ma / 1000.0, 0.0, 40.0), 3),
        )


def create_sensor_reader(config: SensorConfig) -> SensorReader:
    mode = config.mode.strip().lower()
    if mode in {"serial", "stm32_serial", "uart"}:
        return SerialSensorReader(config)
    if mode == "i2c":
        return I2CSensorReader(config)
    return SimulatedSensorReader()


def _parse_key_value_frame(line: str) -> dict[str, str]:
    parts = line.split(",")
    fields: dict[str, str] = {}
    for part in parts[1:]:
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        fields[key.strip().lower()] = value.strip()
    return fields


def _float_field(fields: dict[str, str], key: str, default: float | None = None) -> float | None:
    raw = fields.get(key)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        try:
            return float(int(raw, 0))
        except (TypeError, ValueError):
            return default


def _float_field_any(
    fields: dict[str, str],
    keys: tuple[str, ...],
    default: float | None = None,
) -> float | None:
    for key in keys:
        value = _float_field(fields, key)
        if value is not None:
            return value
    return default


def _bounded(value: float, min_value: float, max_value: float) -> float:
    if not math.isfinite(value):
        return min_value
    return max(min_value, min(max_value, value))


def _auto_detect_serial_port(list_ports_module) -> str:
    candidates = []
    for port in list_ports_module.comports():
        desc = f"{getattr(port, 'description', '')} {getattr(port, 'hwid', '')}".lower()
        if any(keyword in desc for keyword in ("ch340", "usb-serial", "1a86", "7523")):
            return port.device
        candidates.append(port.device)
    return candidates[0] if len(candidates) == 1 else ""
