"""Run live gesture recognition and Windows page control.

The capture thread only reads frames and cuts motion segments.  A second thread
runs GestureFormer on one complete segment at a time, and a third thread sends
the accepted action with SendInput.  Capture never waits for the model or for
Windows input.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_control.data.catalog import JesterCatalog
from gesture_control.realtime import (
    CLASS_NAMES,
    Action,
    GestureRecognizer,
    MotionSegmenter,
    Prediction,
    Segment,
    TriggerPolicy,
    WindowsInput,
)
from gesture_control.realtime.motion import vertical_motion
from gesture_control.realtime.stream import CameraStream


def save_montage(directory: Path, frames, label: str) -> None:
    """Save a 4x4 diagnostic montage of the 16 model-input frames."""
    tiles = []
    for index, frame in enumerate(frames):
        tile = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
        cv2.putText(
            tile,
            str(index + 1),
            (6, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        tiles.append(tile)
    grid = np.vstack([np.hstack(tiles[row * 4:(row + 1) * 4]) for row in range(4)])
    cv2.putText(
        grid,
        label,
        (6, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
    )
    path = directory / f"{time.time_ns()}_{label}.jpg"
    # cv2.imwrite can fail on non-ASCII Windows paths; imencode/tofile is safe.
    ok, encoded = cv2.imencode(".jpg", grid)
    if not ok:
        raise RuntimeError(f"Cannot encode debug montage: {path}")
    encoded.tofile(str(path))


@dataclass
class Stats:
    frames: int = 0
    segments: int = 0
    triggers: int = 0
    dropped_segments: int = 0
    dropped_triggers: int = 0
    input_errors: int = 0
    last_prediction: Prediction | None = None


def print_mapping(policy: TriggerPolicy) -> None:
    groups = {name: originals for name, originals, _ in JesterCatalog.GROUPS}
    print("Class -> action -> Windows event:")
    for class_id, name in enumerate(CLASS_NAMES):
        action = policy.action_for(class_id)
        originals = ", ".join(groups.get(name, ()))
        if action is None:
            target = "ignore"
        else:
            delta = "+120" if action in (Action.SCROLL_UP, Action.ZOOM_IN) else "-120"
            prefix = "Ctrl+" if action in (Action.ZOOM_IN, Action.ZOOM_OUT) else ""
            target = f"{action.value} ({prefix}wheel {delta})"
        print(f"  {class_id} {name:<10} Jester: {originals:<58} -> {target}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Live GestureFormer recognition and Windows page control",
    )
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument(
        "--checkpoint",
        default="artifacts/results/gesture_former_0_0/best.pth",
        help="Path to the trained GestureFormer checkpoint",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--width", type=int, default=1280, help="Requested camera width")
    parser.add_argument("--height", type=int, default=720, help="Requested camera height")
    parser.add_argument("--fps", type=float, default=30.0, help="Requested camera FPS")
    parser.add_argument(
        "--scroll-threshold",
        type=float,
        default=0.50,
        help="Minimum confidence for up/down scrolling",
    )
    parser.add_argument(
        "--zoom-threshold",
        type=float,
        default=0.55,
        help="Minimum confidence for zoom in/out",
    )
    parser.add_argument("--scroll-steps", type=int, default=4, help="Wheel notches per scroll")
    parser.add_argument("--zoom-steps", type=int, default=2, help="Wheel notches per zoom")
    parser.add_argument("--cooldown", type=float, default=0.60, help="Seconds between triggers")
    parser.add_argument(
        "--confirm-strokes",
        type=int,
        choices=(1, 2),
        default=1,
        help="Require two same-direction strokes before triggering",
    )
    parser.add_argument(
        "--confirm-window",
        type=float,
        default=2.50,
        help="Seconds allowed between confirmation strokes",
    )
    parser.add_argument(
        "--active-window",
        type=float,
        default=1.10,
        help="Seconds from segment start used for classification",
    )
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=0.008,
        help="Minimum changed-pixel fraction that starts a segment",
    )
    parser.add_argument(
        "--start-frames",
        type=int,
        default=2,
        help="Consecutive moving frames required to start a segment",
    )
    parser.add_argument(
        "--end-silence",
        type=float,
        default=0.35,
        help="Seconds of stillness that ends a segment",
    )
    parser.add_argument(
        "--startup-grace",
        type=float,
        default=2.0,
        help="Seconds to ignore after the camera opens (auto-exposure settling)",
    )
    parser.add_argument(
        "--invert-scroll",
        action="store_true",
        help="Map hand-up to wheel-up instead of the trained class name",
    )
    parser.add_argument(
        "--invert-zoom",
        action="store_true",
        help="Swap zoom_in/zoom_out control actions without changing classes",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Recognize and log actions but do not send Windows input",
    )
    parser.add_argument("--verbose", action="store_true", help="Print every prediction")
    parser.add_argument(
        "--debug-dir",
        help="Optional directory for 16-frame diagnostic montages (no video)",
    )
    args = parser.parse_args()

    if args.scroll_steps < 1 or args.zoom_steps < 1:
        parser.error("scroll/zoom steps must be positive")
    if not 0 < args.scroll_threshold <= 1 or not 0 < args.zoom_threshold <= 1:
        parser.error("thresholds must be in (0, 1]")
    if args.cooldown < 0 or args.end_silence <= 0 or args.motion_threshold <= 0:
        parser.error("cooldown, end-silence and motion threshold must be positive")
    if args.active_window <= 0:
        parser.error("active-window must be positive")
    if args.confirm_window <= 0:
        parser.error("confirm-window must be positive")
    if args.start_frames < 1:
        parser.error("start-frames must be at least one")
    if args.startup_grace < 0:
        parser.error("startup-grace must not be negative")

    debug_dir = Path(args.debug_dir) if args.debug_dir else None
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        print(f"Debug montages: {debug_dir}")

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = PROJECT / checkpoint

    policy = TriggerPolicy(
        scroll_threshold=args.scroll_threshold,
        zoom_threshold=args.zoom_threshold,
        cooldown=args.cooldown,
        invert_scroll=args.invert_scroll,
        invert_zoom=args.invert_zoom,
        confirm_strokes=args.confirm_strokes,
        confirm_window=args.confirm_window,
    )
    print_mapping(policy)
    print(
        f"Thresholds: scroll >= {args.scroll_threshold:.2f}, "
        f"zoom >= {args.zoom_threshold:.2f}; cooldown {args.cooldown:.2f}s"
    )
    print(
        f"Segment: pre-roll 0.35s, end-silence {args.end_silence:.2f}s, "
        f"max 2.20s; classify the first {args.active_window:.2f}s of each segment"
    )
    if args.invert_scroll:
        print("Scroll inversion is ON: hand-up now sends wheel-up.")
    if args.invert_zoom:
        print("Zoom inversion is ON: model zoom_in now sends zoom_out and vice versa.")
    if args.confirm_strokes == 2:
        print(
            f"Two-stroke confirmation is ON: two same-direction strokes within "
            f"{args.confirm_window:.2f}s are required."
        )
    if not args.invert_scroll:
        print(
            "Default follows the trained labels: Jester 'Swiping Up' (hand up) "
            "-> scroll_down/wheel-down. Use --invert-scroll to reverse."
        )
    if args.dry_run:
        print("Dry run: Windows input events are logged, not sent.")

    print(f"Loading {checkpoint} ...", flush=True)
    try:
        recognizer = GestureRecognizer(checkpoint, device=args.device)
    except Exception as error:
        print(f"error: cannot load checkpoint: {error}", flush=True)
        return 1
    print(
        f"Model epoch {recognizer.epoch}, validation macro-F1 "
        f"{recognizer.best_f1:.4f}, device {recognizer.device}",
        flush=True,
    )
    started = time.perf_counter()
    recognizer.warmup()
    print(f"Model warmed up in {time.perf_counter() - started:.2f}s", flush=True)

    try:
        camera = CameraStream(
            index=args.camera,
            width=args.width,
            height=args.height,
            fps=args.fps,
        ).open()
    except RuntimeError as error:
        print(f"error: {error}", flush=True)
        return 1
    print(f"Camera ready: {camera.describe()} (reported; measured rate appears in [status])", flush=True)
    if args.startup_grace > 0:
        print(f"Startup grace: ignoring first {args.startup_grace:.1f}s for auto-exposure.", flush=True)
    if camera.actual_width and camera.actual_height:
        aspect = camera.actual_width / camera.actual_height
        if abs(aspect - 16 / 9) > 0.08:
            print(
                "[warn] Camera is not 16:9; vertical gestures may be cropped by the "
                "model's center crop. Try --width 1280 --height 720.",
                flush=True,
            )
    print("Keep the browser focused and the pointer over the page. Ctrl+C to stop.", flush=True)

    camera_fps = camera.actual_fps if camera.actual_fps > 1 else args.fps
    segmenter = MotionSegmenter(
        fps=camera_fps,
        area_floor=args.motion_threshold,
        start_frames=args.start_frames,
        end_silence=args.end_silence,
    )
    print(f"Segmenter buffer configured for {camera_fps:.1f} fps (reported).", flush=True)
    windows = WindowsInput(
        scroll_steps=args.scroll_steps,
        zoom_steps=args.zoom_steps,
        dry_run=args.dry_run,
        verbose=args.verbose or args.dry_run,
    )

    stats = Stats()
    stop = threading.Event()
    errors: list[str] = []
    segment_queue: queue.Queue[Segment] = queue.Queue(maxsize=2)
    trigger_queue: queue.Queue = queue.Queue(maxsize=4)

    def capture_loop() -> None:
        failures = 0
        started_at = time.perf_counter()
        while not stop.is_set():
            frame = camera.read()
            if frame is None:
                failures += 1
                if failures >= 30:
                    raise RuntimeError("Camera stopped returning frames")
                time.sleep(0.01)
                continue
            failures = 0
            timestamp = time.perf_counter()
            if timestamp - started_at < args.startup_grace:
                continue
            stats.frames += 1
            segment = segmenter.add(timestamp, frame)
            if segment is None:
                continue
            stats.segments += 1
            if args.verbose:
                print(
                    f"[segment] {segment.duration:.2f}s, {len(segment.frames)} frames, "
                    f"{segment.reason}",
                    flush=True,
                )
            try:
                segment_queue.put_nowait(segment)
            except queue.Full:
                stats.dropped_segments += 1
                print("[warn] segment queue full; dropped one segment", flush=True)

    def inference_loop() -> None:
        while not stop.is_set() or not segment_queue.empty():
            try:
                segment = segment_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            frames, _ = segment.sample(16, max_seconds=args.active_window)
            motion, slope = vertical_motion(frames)
            prediction = recognizer.predict(frames)
            if debug_dir is not None:
                save_montage(
                    debug_dir,
                    frames,
                    f"{prediction.class_name}_{prediction.confidence:.2f}"
                    f"_{motion}_{slope:+.2f}_{segment.duration:.2f}s",
                )
            stats.last_prediction = prediction
            trigger = policy.decide(prediction, segment.timestamps[-1])

            if trigger is not None:
                stats.triggers += 1
                print(
                    f"[trigger] model={prediction.class_name} "
                    f"p={prediction.confidence:.3f} -> action={trigger.action.value} "
                    f"motion={motion} slope={slope:+.2f} "
                    f"(segment={segment.duration:.2f}s)",
                    flush=True,
                )
                try:
                    trigger_queue.put_nowait(trigger)
                except queue.Full:
                    stats.dropped_triggers += 1
                    print("[warn] trigger queue full; dropped one action", flush=True)
            elif args.verbose:
                action = policy.action_for(prediction.class_id)
                reason = "no action class" if action is None else "below threshold or cooldown"
                print(
                    f"[predict] {prediction.class_name} p={prediction.confidence:.3f} "
                    f"motion={motion} slope={slope:+.2f} "
                    f"segment={segment.duration:.2f}s -> ignored ({reason})",
                    flush=True,
                )

    def control_loop() -> None:
        while not stop.is_set() or not trigger_queue.empty():
            try:
                trigger = trigger_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            steps = (
                windows.zoom_steps
                if trigger.action in (Action.ZOOM_IN, Action.ZOOM_OUT)
                else windows.scroll_steps
            )
            try:
                windows.emit(trigger.action)
            except OSError as error:
                stats.input_errors += 1
                print(f"[input-error] {error}", flush=True)
            else:
                if not args.dry_run:
                    print(f"[input] {trigger.action.value} sent ({steps} notches)", flush=True)

    def guarded(name: str, target) -> None:
        try:
            target()
        except Exception as error:
            errors.append(f"{name}: {error}")
            traceback.print_exc()
            stop.set()

    threads = [
        threading.Thread(target=guarded, args=("capture", capture_loop), name="capture", daemon=True),
        threading.Thread(target=guarded, args=("inference", inference_loop), name="inference", daemon=True),
        threading.Thread(target=guarded, args=("control", control_loop), name="control", daemon=True),
    ]
    for thread in threads:
        thread.start()

    last_time = time.perf_counter()
    last_frames = 0
    low_fps_warned = False
    try:
        while not stop.wait(0.5):
            now = time.perf_counter()
            if now - last_time < 2.0:
                continue
            fps = (stats.frames - last_frames) / (now - last_time)
            last_time = now
            last_frames = stats.frames
            if fps < 20 and not low_fps_warned:
                print(
                    f"[warn] Measured camera rate is {fps:.1f} fps. GestureFormer was "
                    "trained at about 30 fps; use --width 640 --height 360 or improve "
                    "lighting for a better temporal match.",
                    flush=True,
                )
                low_fps_warned = True
            prediction = stats.last_prediction
            last = (
                f"{prediction.class_name}={prediction.confidence:.2f}"
                if prediction is not None
                else "-"
            )
            print(
                f"[status] fps={fps:.1f} motion={segmenter.last_area:.3f}/"
                f"{segmenter.last_threshold:.3f} segments={stats.segments} "
                f"triggers={stats.triggers} last={last}",
                flush=True,
            )
    except KeyboardInterrupt:
        print("\nStopping ...", flush=True)
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=2.0)
            if thread.is_alive():
                print(f"[warn] {thread.name} thread did not stop", flush=True)
        camera.release()
        windows.close()

    if errors:
        print("[error] " + errors[0], flush=True)
    print(
        f"[summary] frames={stats.frames} segments={stats.segments} "
        f"triggers={stats.triggers} dropped_segments={stats.dropped_segments} "
        f"dropped_triggers={stats.dropped_triggers} input_errors={stats.input_errors}",
        flush=True,
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
