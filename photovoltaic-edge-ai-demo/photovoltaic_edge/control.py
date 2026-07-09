from __future__ import annotations

from .config import ControlConfig
from .state import ControlState, Diagnosis


class ActuatorController:
    def __init__(self, config: ControlConfig) -> None:
        self._config = config
        self._relay = None
        self._fan = None
        self._buzzer = None
        if config.mode == "gpiozero":
            self._init_gpiozero(config)

    def apply(self, diagnosis: Diagnosis, previous: ControlState) -> ControlState:
        state = ControlState(mode=previous.mode)

        if state.mode == "manual_off":
            state.relay_on = False
            state.fan_on = False
            state.buzzer_on = False
            state.last_action = "手动关闭输出"
        elif state.mode == "eco":
            state.relay_on = diagnosis.level != "critical"
            state.fan_on = diagnosis.fault_type == "over_temperature"
            state.buzzer_on = False
            state.last_action = "节能模式：降低告警与执行强度"
        else:
            state.relay_on = not (diagnosis.level == "critical" and diagnosis.fault_type in {"low_battery", "load_surge"})
            state.fan_on = diagnosis.fault_type == "over_temperature" or diagnosis.level == "critical"
            state.buzzer_on = diagnosis.level == "critical"
            state.last_action = diagnosis.action

        self._write_outputs(state)
        return state

    def _init_gpiozero(self, config: ControlConfig) -> None:
        try:
            from gpiozero import Device, LED
            from gpiozero.pins.lgpio import LGPIOFactory

            Device.pin_factory = LGPIOFactory(chip=0)
            self._relay = LED(config.relay_pin)
            self._fan = LED(config.fan_pin)
            self._buzzer = LED(config.buzzer_pin)
        except ImportError as exc:
            raise RuntimeError("GPIO mode requires gpiozero and lgpio") from exc

    def _write_outputs(self, state: ControlState) -> None:
        if self._config.mode != "gpiozero":
            return
        self._set_output(self._relay, state.relay_on)
        self._set_output(self._fan, state.fan_on)
        self._set_output(self._buzzer, state.buzzer_on)

    @staticmethod
    def _set_output(device, enabled: bool) -> None:
        if device is None:
            return
        if enabled:
            device.on()
        else:
            device.off()
