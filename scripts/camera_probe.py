"""Measure camera FPS for several OpenCV backends and resolutions.

This does not load the model, display a window, or save frames.  Run it to see
whether a low measured FPS comes from the camera mode/backend or from the
realtime application.
"""

from __future__ import annotations

import argparse
import time

import cv2


def probe(index: int, backend: int, width: int, height: int, frames: int) -> dict | None:
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        capture.release()
        return None

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    capture.set(cv2.CAP_PROP_FPS, 30.0)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    for _ in range(8):
        capture.read()

    started = time.perf_counter()
    count = 0
    while count < frames and time.perf_counter() - started < 4.0:
        ok, _ = capture.read()
        if not ok:
            break
        count += 1
    elapsed = time.perf_counter() - started

    actual_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()

    return {
        "resolution": f"{actual_width}x{actual_height}",
        "reported_fps": reported_fps,
        "measured_fps": count / elapsed if elapsed > 0 else 0.0,
        "frames": count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe camera FPS by backend and resolution")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--frames", type=int, default=60)
    args = parser.parse_args()

    backends = [("default", cv2.CAP_ANY), ("dshow", cv2.CAP_DSHOW)]
    if hasattr(cv2, "CAP_MSMF"):
        backends.append(("msmf", cv2.CAP_MSMF))
    resolutions = [(640, 360), (640, 480), (1280, 720), (320, 240)]

    print(f"Camera {args.camera}: {args.frames} frames per probe, no model loaded")
    print(f"{'backend':<10} {'requested':<12} {'actual':<12} {'reported':>9} {'measured':>9}")
    for name, backend in backends:
        for width, height in resolutions:
            result = probe(args.camera, backend, width, height, args.frames)
            if result is None:
                print(f"{name:<10} {width}x{height:<7} open failed")
                continue
            print(
                f"{name:<10} {width}x{height:<7} {result['resolution']:<12} "
                f"{result['reported_fps']:>9.1f} {result['measured_fps']:>9.1f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
