# Photovoltaic Edge AI Solar Tracker

This repository contains the key source code for **光伏智瞳：基于 K1 的边缘 AI 追日系统**.

The project combines edge vision, local status monitoring, and a lower-level STM32 controller:

- K1 edge service: camera capture, ONNX inference, target selection, dashboard status, and serial bridge.
- STM32 lower controller: serial protocol parsing, PWM gimbal control, INA226 power sampling, OLED status display, and link protection.
- Local demo service: photovoltaic sensor abstraction, edge diagnosis, local Web API, and runtime state history.

## Repository Layout

```text
k1_yolo_deploy/
  photovoltaic_edge/vision.py       Camera opening and frame capture helpers
  scripts/onnx_yolo_track.py        ONNX target tracking and STM32 serial bridge
  scripts/yolo_dashboard.py         Local dashboard service
  deploy/systemd/                   K1 service unit files

photovoltaic-edge-ai-demo/
  photovoltaic_edge/                Edge diagnosis demo and Web API
  config*.json                      Local, K1, and STM32 serial configurations
  scripts/                          K1 deployment and health-check scripts

STM32_C8T6_Lower/
  Src/Inc                           STM32 application source and headers
  MDK-ARM                           Keil project entry files
  STM32_C8T6_Lower.ioc              CubeMX configuration
```

## What Is Included

This repository is a focused competition code package. It keeps the code paths needed for review and reproduction, while excluding generated or oversized artifacts:

- Excluded: model weights, runtime databases, `__pycache__`, screenshots, logs, and Keil build outputs.
- Included: K1 vision service, dashboard service, edge diagnosis demo, STM32 source, configuration files, and systemd service files.

## Quick Checks

Run the simulated edge diagnosis once:

```bash
cd photovoltaic-edge-ai-demo
python run_demo.py --once
```

Run with STM32 serial status frames:

```bash
python run_demo.py --config config.stm32.json
```

The STM32 serial protocol defaults to `115200` baud. Common commands are:

```text
GET
TRACK,dx,dy
SERVO,pan,tilt
STEP,dpan,dtilt
PARK
```

STM32 status frames start with `STAT,` and include fields such as `pan`, `tilt`, `pv_mv`, `pv_ma`, `pv_mw`, `flags`, and `ina_addr`.

## Notes

The full original STM32 project includes vendor HAL/CMSIS driver files. This focused repository keeps the application-level STM32 source and project entry files; use the original complete project if a full firmware rebuild requires generated driver directories.
