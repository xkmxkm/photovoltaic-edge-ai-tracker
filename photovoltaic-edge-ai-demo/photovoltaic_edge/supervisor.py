from __future__ import annotations

import time
from dataclasses import dataclass

from .ai import EdgeAIDiagnoser
from .control import ActuatorController
from .hardware import SensorReader
from .memory import MemoryStore
from .state import ControlState, Diagnosis, RuntimeState, SensorSample


@dataclass(frozen=True)
class CycleResult:
    sample: SensorSample
    diagnosis: Diagnosis
    control: ControlState
    loop_started_at: float

    @property
    def duration_ms(self) -> int:
        return int((time.time() - self.loop_started_at) * 1000)

    def log_line(self) -> str:
        time_text = time.strftime("%H:%M:%S", time.localtime(self.sample.timestamp))
        return (
            f"{time_text} "
            f"PV={self.sample.pv_power:.1f}W SOC={self.sample.estimated_soc:.0%} "
            f"AI={self.diagnosis.level}/{self.diagnosis.fault_type} score={self.diagnosis.abnormal_score:.2f} "
            f"action={self.control.last_action} loop={self.duration_ms}ms"
        )


class EdgeAISupervisor:
    def __init__(
        self,
        sensor: SensorReader,
        diagnoser: EdgeAIDiagnoser,
        controller: ActuatorController,
        state: RuntimeState,
        memory: MemoryStore,
    ) -> None:
        self._sensor = sensor
        self._diagnoser = diagnoser
        self._controller = controller
        self._state = state
        self._memory = memory

    def run_cycle(self) -> CycleResult:
        started_at = time.time()
        sample = self._sensor.read()
        diagnosis = self._diagnoser.predict(sample)
        previous_control = self._state.current_control()
        control_state = self._controller.apply(diagnosis, previous_control)
        self._state.update_sample(sample, diagnosis, control_state)
        self._memory.add_cycle(
            sample.timestamp,
            sample.to_dict(),
            diagnosis.to_dict(),
            control_state.to_dict(),
        )
        return CycleResult(
            sample=sample,
            diagnosis=diagnosis,
            control=control_state,
            loop_started_at=started_at,
        )
