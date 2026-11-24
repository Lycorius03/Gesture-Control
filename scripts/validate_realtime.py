"""Offline checks for the realtime gesture pipeline.

This script separates the four questions that must not be conflated:

1. Does GestureFormer classify an action?  (16-frame clip evaluation)
2. Does the control policy accept that prediction?  (threshold/cooldown tests)
3. Is a Windows event constructed and sent?  (dry-run mapping + optional probe)
4. Does the page respond to a real hand?  (operator camera test only)

It never opens a camera and never sends a scrolling or zooming event.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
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
    TriggerPolicy,
    WindowsInput,
)


def read_rows(data_root: Path, split: str) -> list[dict]:
    path = data_root / "labels" / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_frames(directory: Path) -> list[np.ndarray]:
    paths = sorted(directory.glob("*.jpg"), key=lambda path: int(path.stem))
    frames = [cv2.imread(str(path)) for path in paths]
    if not frames or any(frame is None for frame in frames):
        raise ValueError(f"Cannot read JPEG frames: {directory}")
    return frames


def fake_prediction(class_id: int, confidence: float) -> Prediction:
    return Prediction(
        class_id=class_id,
        class_name=CLASS_NAMES[class_id],
        confidence=confidence,
        probabilities=tuple(1.0 if index == class_id else 0.0 for index in range(6)),
    )


def check_mapping(invert_scroll: bool, invert_zoom: bool) -> None:
    print("[1] class -> action -> native event mapping")
    policy = TriggerPolicy(invert_scroll=invert_scroll, invert_zoom=invert_zoom)
    groups = {name: originals for name, originals, _ in JesterCatalog.GROUPS}
    for class_id, name in enumerate(CLASS_NAMES):
        action = policy.action_for(class_id)
        target = action.value if action is not None else "ignore"
        print(f"    {class_id} {name:<10} -> {target:<12} ({groups.get(name, ())})")

    windows = WindowsInput(dry_run=True, scroll_steps=2, zoom_steps=1, verbose=False)
    expected = {
        Action.SCROLL_UP: [("wheel", 120), ("wheel", 120)],
        Action.SCROLL_DOWN: [("wheel", -120), ("wheel", -120)],
        Action.ZOOM_IN: [("key", 0x11, True), ("wheel", 120), ("key", 0x11, False)],
        Action.ZOOM_OUT: [("key", 0x11, True), ("wheel", -120), ("key", 0x11, False)],
    }
    for action, events in expected.items():
        windows.sent.clear()
        windows.emit(action)
        if windows.sent != events:
            raise AssertionError(f"{action}: {windows.sent} != {events}")
        print(f"    {action.value:<12} -> {windows.sent}")
    windows.close()
    print("    PASS")


def check_segmenter() -> None:
    print("[2] motion segmentation and uniform temporal sampling")

    def frame_at(x: int) -> np.ndarray:
        image = np.zeros((90, 160, 3), dtype=np.uint8)
        cv2.rectangle(image, (x, 30), (x + 30, 60), (255, 255, 255), -1)
        return image

    sequence = [frame_at(20) for _ in range(12)]
    sequence += [frame_at(x) for x in range(20, 121, 4)]
    sequence += [frame_at(120) for _ in range(18)]

    segmenter = MotionSegmenter(fps=30.0)
    segments = []
    for index, frame in enumerate(sequence):
        segment = segmenter.add(index / 30.0, frame)
        if segment is not None:
            segments.append(segment)

    if len(segments) != 1:
        raise AssertionError(f"Expected one segment, got {len(segments)}")
    segment = segments[0]
    if not 1.0 <= segment.duration <= 2.0:
        raise AssertionError(f"Unexpected duration: {segment.duration:.2f}s")
    frames, indices = segment.sample(16)
    if len(frames) != 16 or indices[0] != 0 or indices[-1] != len(segment.frames) - 1:
        raise AssertionError(f"Bad sampling: {indices}")
    print(
        f"    one segment, {segment.duration:.2f}s, {len(segment.frames)} frames, "
        f"sampled indices {indices[0]}..{indices[-1]}"
    )
    print("    PASS")


def check_policy(invert_scroll: bool, invert_zoom: bool) -> None:
    print("[3] confidence, cooldown and no permanent direction lock")
    policy = TriggerPolicy(
        scroll_threshold=0.50,
        zoom_threshold=0.55,
        cooldown=0.60,
        invert_scroll=invert_scroll,
        invert_zoom=invert_zoom,
    )
    scroll_down = CLASS_NAMES.index("scroll_down")
    scroll_up = CLASS_NAMES.index("scroll_up")
    zoom_in = CLASS_NAMES.index("zoom_in")
    no_gesture = CLASS_NAMES.index("no_gesture")

    first = policy.decide(fake_prediction(scroll_down, 0.90), 10.0)
    if first is None:
        raise AssertionError("First scroll was not accepted")
    expected_first = Action.SCROLL_UP if invert_scroll else Action.SCROLL_DOWN
    if first.action != expected_first:
        raise AssertionError(f"Unexpected first action: {first.action}")

    if policy.decide(fake_prediction(scroll_up, 0.90), 10.2) is not None:
        raise AssertionError("Cooldown did not suppress an immediate opposite action")

    opposite = policy.decide(fake_prediction(scroll_up, 0.90), 10.7)
    if opposite is None:
        raise AssertionError("Opposite action was blocked after cooldown")
    expected_opposite = Action.SCROLL_DOWN if invert_scroll else Action.SCROLL_UP
    if opposite.action != expected_opposite:
        raise AssertionError(f"Unexpected opposite action: {opposite.action}")

    if policy.decide(fake_prediction(zoom_in, 0.54), 11.5) is not None:
        raise AssertionError("Zoom threshold did not reject 0.54")
    if policy.decide(fake_prediction(zoom_in, 0.56), 11.6) is None:
        raise AssertionError("Zoom threshold rejected 0.56")
    if policy.decide(fake_prediction(no_gesture, 0.99), 12.5) is not None:
        raise AssertionError("No-gesture class produced a trigger")

    print("    one scroll, immediate opposite suppressed, opposite accepted after cooldown")
    print("    PASS")


def check_probe() -> None:
    print("[4] native SendInput probe (zero-delta wheel + Ctrl press/release)")
    try:
        windows = WindowsInput(dry_run=False, scroll_steps=1, zoom_steps=1)
        try:
            sent = windows.probe()
        finally:
            # The probe should release Ctrl itself; close() retries if it did not.
            windows.close()
    except (OSError, RuntimeError) as error:
        print(f"    FAIL: {error}")
        return
    print(f"    SendInput accepted {sent}/3 events; no page movement was requested")
    print("    PASS")


def evaluate_clips(
    recognizer: GestureRecognizer,
    data_root: Path,
    split: str,
    per_class: int,
    policy: TriggerPolicy,
) -> None:
    print(f"\n[5] GestureFormer on {split} subset clips (training-style 16 frames)")
    rows = read_rows(data_root, split)
    grouped: dict[int, list[str]] = defaultdict(list)
    for row in rows:
        grouped[int(row["class_id"])].append(row["video_id"])

    print(f"    {'class':<12} {'n':>4} {'top1':>6} {'accept':>7} {'correct':>8} {'wrong':>6} {'ignore':>7}")
    total = correct_top1 = accepted_total = 0
    clock = 0.0
    for class_id, name in enumerate(CLASS_NAMES):
        ids = grouped.get(class_id, [])[:per_class]
        if not ids:
            continue
        top1 = accepted = correct = wrong = evaluated = 0
        for video_id in ids:
            frames = load_frames(data_root / split / video_id)
            if len(frames) != 16:
                continue
            prediction = recognizer.predict(frames)
            evaluated += 1
            total += 1
            if prediction.class_id == class_id:
                top1 += 1
                correct_top1 += 1
            trigger = policy.decide(prediction, clock)
            clock += policy.cooldown + 0.1
            if trigger is not None:
                accepted += 1
                accepted_total += 1
                if prediction.class_id == class_id:
                    correct += 1
                else:
                    wrong += 1
        if evaluated == 0:
            continue
        ignored = evaluated - accepted
        print(
            f"    {name:<12} {evaluated:>4} {top1 / evaluated:>6.2f} {accepted:>7} "
            f"{correct:>8} {wrong:>6} {ignored:>7}"
        )
    accuracy = correct_top1 / total if total else 0.0
    print(f"    overall top-1={accuracy:.4f} ({correct_top1}/{total}), accepted={accepted_total}")


def evaluate_full_rate(
    recognizer: GestureRecognizer,
    data_root: Path,
    frames_root: Path,
    split: str,
    per_class: int,
    policy: TriggerPolicy,
    source_fps: float,
    active_window: float,
    verbose: bool,
) -> None:
    print(f"\n[6] segmenter + GestureFormer on full-rate {split} frames")
    print("    (simulated camera stream at %.1f fps; trailing still frames flush the segment)" % source_fps)
    rows = read_rows(data_root, split)
    grouped: dict[int, list[str]] = defaultdict(list)
    for row in rows:
        grouped[int(row["class_id"])].append(row["video_id"])

    print(
        f"    {'class':<12} {'clips':>5} {'segs':>5} {'1seg':>5} {'accept':>7} "
        f"{'correct':>8} {'wrong':>6} {'ignore':>7} {'dur':>6}"
    )
    total_clips = total_segments = one_segment = accepted_total = correct_total = 0
    clip_clock = 0.0
    distribution: Counter[int] = Counter()

    for class_id, name in enumerate(CLASS_NAMES):
        ids = grouped.get(class_id, [])[:per_class]
        if not ids:
            continue
        clips = segments_count = one = accepted = correct = wrong = 0
        durations: list[float] = []
        for video_id in ids:
            full_frames = load_frames(frames_root / video_id)
            if len(full_frames) < 16:
                continue
            segmenter = MotionSegmenter(fps=source_fps)
            segments = []
            for index, frame in enumerate(full_frames):
                segment = segmenter.add(index / source_fps, frame)
                if segment is not None:
                    segments.append(segment)
            flush_start = len(full_frames) / source_fps
            for offset in range(1, int(0.8 * source_fps) + 1):
                segment = segmenter.add(flush_start + offset / source_fps, full_frames[-1])
                if segment is not None:
                    segments.append(segment)

            clips += 1
            total_clips += 1
            segments_count += len(segments)
            total_segments += len(segments)
            distribution[len(segments)] += 1
            if len(segments) == 1:
                one += 1
                one_segment += 1

            for segment in segments:
                durations.append(segment.duration)
                frames, _ = segment.sample(16, max_seconds=active_window)
                prediction = recognizer.predict(frames)
                trigger = policy.decide(prediction, clip_clock + segment.timestamps[-1])
                if trigger is not None:
                    accepted += 1
                    accepted_total += 1
                    if prediction.class_id == class_id:
                        correct += 1
                        correct_total += 1
                    else:
                        wrong += 1
                if verbose:
                    print(
                        f"      {video_id} {segment.duration:.2f}s -> "
                        f"{prediction.class_name} {prediction.confidence:.3f}"
                    )
            clip_clock += 10.0

        mean_duration = float(np.mean(durations)) if durations else 0.0
        print(
            f"    {name:<12} {clips:>5} {segments_count:>5} {one:>5} {accepted:>7} "
            f"{correct:>8} {wrong:>6} {segments_count - accepted:>7} {mean_duration:>6.2f}"
        )

    print(
        f"    clips={total_clips}, one-segment={one_segment}/{total_clips}, "
        f"segments={total_segments}, accepted={accepted_total}, "
        f"correct={correct_total}"
    )
    print(f"    segments per clip: {dict(sorted(distribution.items()))}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline checks for live gesture control")
    parser.add_argument(
        "--checkpoint",
        default="artifacts/results/gesture_former_0_0/best.pth",
        help="GestureFormer checkpoint",
    )
    parser.add_argument("--data-root", help="Subset root with labels and split frames")
    parser.add_argument("--frames-root", help="Original 20BN-Jester frame root for full-rate test")
    parser.add_argument("--split", default="validation", choices=("validation", "test"))
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--source-fps", type=float, default=30.0)
    parser.add_argument(
        "--active-window",
        type=float,
        default=1.10,
        help="Seconds from segment start used for classification",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--scroll-threshold", type=float, default=0.50)
    parser.add_argument("--zoom-threshold", type=float, default=0.55)
    parser.add_argument("--invert-scroll", action="store_true")
    parser.add_argument("--invert-zoom", action="store_true")
    parser.add_argument("--probe-input", action="store_true", help="Send a harmless zero-delta SendInput probe")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.per_class < 1:
        parser.error("per-class must be positive")
    if args.source_fps <= 0:
        parser.error("source-fps must be positive")
    if args.active_window <= 0:
        parser.error("active-window must be positive")

    print("=== OFFLINE SELF-CHECKS (no camera, no page movement) ===")
    check_mapping(args.invert_scroll, args.invert_zoom)
    check_segmenter()
    check_policy(args.invert_scroll, args.invert_zoom)
    if args.probe_input:
        check_probe()

    data_root: Path | None = None
    if args.data_root:
        data_root = Path(args.data_root)
        if not data_root.is_absolute():
            data_root = PROJECT / data_root
        if not data_root.exists():
            print(f"error: data root not found: {data_root}")
            return 2
    else:
        candidate = PROJECT / "data" / "jester_subset"
        if candidate.exists():
            data_root = candidate

    frames_root: Path | None = None
    if args.frames_root:
        frames_root = Path(args.frames_root)
        if not frames_root.is_absolute():
            frames_root = PROJECT / frames_root
        if not frames_root.exists():
            print(f"error: frames root not found: {frames_root}")
            return 2
        if data_root is None:
            print("error: --frames-root also needs --data-root for labels")
            return 2

    if data_root is None:
        print("\nNo data root found; skipped model evaluation.")
        print("Pass --data-root and optionally --frames-root to run the offline evaluation.")
    else:
        checkpoint = Path(args.checkpoint)
        if not checkpoint.is_absolute():
            checkpoint = PROJECT / checkpoint
        print(f"\nLoading {checkpoint} ...")
        recognizer = GestureRecognizer(checkpoint, device=args.device)
        recognizer.warmup()
        print(
            f"Model epoch {recognizer.epoch}, validation macro-F1 "
            f"{recognizer.best_f1:.4f}, device {recognizer.device}"
        )
        policy = TriggerPolicy(
            scroll_threshold=args.scroll_threshold,
            zoom_threshold=args.zoom_threshold,
            invert_scroll=args.invert_scroll,
            invert_zoom=args.invert_zoom,
        )
        evaluate_clips(recognizer, data_root, args.split, args.per_class, policy)
        if frames_root is not None:
            policy = TriggerPolicy(
                scroll_threshold=args.scroll_threshold,
                zoom_threshold=args.zoom_threshold,
                invert_scroll=args.invert_scroll,
                invert_zoom=args.invert_zoom,
            )
            evaluate_full_rate(
                recognizer,
                data_root,
                frames_root,
                args.split,
                args.per_class,
                policy,
                args.source_fps,
                args.active_window,
                args.verbose,
            )

    print(
        "\nOffline verification covers model recognition, policy acceptance and "
        "native event construction.\nLive page response must be confirmed by the "
        "operator with the camera."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
