from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from photovoltaic_edge.vision import VisionConfig, open_camera  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture camera frames for YOLO dataset improvement.")
    parser.add_argument("--camera-index", type=int, default=20)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--camera-backend", choices=("auto", "v4l2", "dshow", "any"), default="v4l2")
    parser.add_argument("--out-dir", default="data/captures")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--prefix", default="k1_scene")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = VisionConfig(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        camera_backend=args.camera_backend,
        camera_buffer_size=1,
    )
    cap = open_camera(config)
    manifest = out_dir / "manifest.jsonl"
    saved = 0

    try:
        while saved < args.count:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Failed to read frame", flush=True)
                time.sleep(args.interval)
                continue
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"{args.prefix}_{timestamp}_{saved:04d}.jpg"
            path = out_dir / filename
            cv2.imwrite(str(path), frame)
            record = {
                "file": filename,
                "timestamp": time.time(),
                "camera_index": args.camera_index,
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
            }
            with manifest.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False), flush=True)
            saved += 1
            time.sleep(args.interval)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
