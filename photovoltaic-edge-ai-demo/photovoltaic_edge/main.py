from __future__ import annotations

import argparse
import time
from threading import Thread

from .ai import EdgeAIDiagnoser
from .config import load_config
from .control import ActuatorController
from .hardware import create_sensor_reader
from .memory import MemoryStore
from .qa import warmup_provider
from .server import DemoServer
from .state import RuntimeState
from .supervisor import EdgeAISupervisor


def main() -> None:
    parser = argparse.ArgumentParser(description="光储智枢 K1 边缘 AI demo")
    parser.add_argument("--config", default="config.json", help="配置文件路径")
    parser.add_argument("--once", action="store_true", help="只采集并诊断一次")
    args = parser.parse_args()

    config = load_config(args.config)
    state = RuntimeState(config.history_size)
    memory = MemoryStore()
    sensor = create_sensor_reader(config.sensor)
    diagnoser = EdgeAIDiagnoser(config.ai)
    controller = ActuatorController(config.control)
    supervisor = EdgeAISupervisor(sensor, diagnoser, controller, state, memory)
    server = DemoServer(config.server, config.ai, state, memory)

    if not args.once:
        server.start()
        Thread(target=warmup_provider, args=(config.ai,), daemon=True).start()
        print(f"光储智枢 demo 已启动: http://{config.server.host}:{config.server.port}")
        print("按 Ctrl+C 停止。")

    try:
        while True:
            result = supervisor.run_cycle()
            print(result.log_line())
            if args.once:
                break
            time.sleep(config.sample_interval_sec)
    except KeyboardInterrupt:
        print("已停止。")
    finally:
        server.stop()
        memory.close()
