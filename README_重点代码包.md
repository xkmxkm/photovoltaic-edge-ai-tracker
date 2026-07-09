# 光伏智瞳重点代码包

本包只保留作品评审需要查看的关键源码、配置和服务文件。

## 主要目录

- `k1_yolo_deploy/`: K1 视觉追踪、Web 控制台、串口云台桥接和 systemd 服务。
- `photovoltaic-edge-ai-demo/`: 边缘诊断 demo、本地状态页、串口/模拟传感器读取和配置。
- `STM32_C8T6_Lower/`: STM32F103C8T6 下位机主控、外设初始化、Keil 工程入口和 CubeMX 配置。

## 未放入的内容

- 模型权重、截图、运行数据库、`__pycache__`、Keil 编译中间产物和本机部署缓存。
- 完整 HAL/CMSIS 驱动库未重复打入本重点包；如需重新编译固件，请使用原始完整工程中的 Drivers 目录。

## 快速检查

```bash
python run_demo.py --once
python run_demo.py --config config.stm32.json
```

STM32 串口默认 115200 bps，状态帧以 `STAT,` 开头，常用控制指令包括 `GET`、`TRACK,dx,dy`、`SERVO,pan,tilt`、`STEP,dpan,dtilt` 和 `PARK`。

生成时间：2026-07-09 01:12:29