#!/usr/bin/env python3
"""Small STM32 serial diagnostic tool for K1 YOLO deployment.

It intentionally uses only Python stdlib so it can run on the board without
installing pyserial.
"""

from __future__ import annotations

import argparse
import errno
import os
import select
import sys
import termios
import time


DEFAULT_COMMANDS = ("PING", "GET")


def _baud_constant(baud: int) -> int:
    name = f"B{baud}"
    if not hasattr(termios, name):
        raise ValueError(f"unsupported baud rate: {baud}")
    return getattr(termios, name)


def configure_raw_serial(fd: int, baud: int) -> None:
    speed = _baud_constant(baud)
    attrs = termios.tcgetattr(fd)
    attrs[0] = termios.IGNPAR
    attrs[1] = 0
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0
    attrs[4] = speed
    attrs[5] = speed
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 1
    termios.tcsetattr(fd, termios.TCSANOW, attrs)


def read_for(fd: int, seconds: float) -> bytes:
    deadline = time.monotonic() + seconds
    chunks: list[bytes] = []
    while time.monotonic() < deadline:
        timeout = min(0.2, max(0.0, deadline - time.monotonic()))
        ready, _, _ = select.select([fd], [], [], timeout)
        if not ready:
            continue
        try:
            data = os.read(fd, 4096)
        except BlockingIOError:
            continue
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                continue
            raise
        if data:
            chunks.append(data)
    return b"".join(chunks)


def print_capture(label: str, data: bytes) -> None:
    print(f"--- {label} bytes={len(data)} ---")
    if not data:
        return
    print("TEXT:")
    print(data.decode("utf-8", "replace"), end="" if data.endswith(b"\n") else "\n")
    print("HEX:")
    print(" ".join(f"{byte:02X}" for byte in data[:256]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe STM32 USART output.")
    parser.add_argument("--device", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--listen-seconds", type=float, default=8.0)
    parser.add_argument("--reply-seconds", type=float, default=2.0)
    parser.add_argument(
        "--command",
        action="append",
        default=[],
        help="Command to send after passive listen. Can be repeated.",
    )
    parser.add_argument(
        "--track-zero",
        action="store_true",
        help="Also send TRACK,0,0 to verify the STM32 command parser.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    commands = args.command or list(DEFAULT_COMMANDS)
    if args.track_zero:
        commands.append("TRACK,0,0")

    fd = os.open(args.device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        configure_raw_serial(fd, args.baud)
        print(f"OPEN ok device={args.device} baud={args.baud}")
        print_capture(f"passive_{args.listen_seconds:g}s", read_for(fd, args.listen_seconds))
        for command in commands:
            payload = (command.rstrip("\r\n") + "\r\n").encode("ascii", "replace")
            os.write(fd, payload)
            print(f"SENT {payload!r}")
            print_capture(f"after_{command}_{args.reply_seconds:g}s", read_for(fd, args.reply_seconds))
    finally:
        os.close(fd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
