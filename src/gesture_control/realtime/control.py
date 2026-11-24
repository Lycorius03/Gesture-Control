"""Action policy and Windows SendInput control.

The classifier predicts one of six classes.  This module maps those classes to
four page actions, applies confidence and cooldown rules, and injects native
Windows wheel/keyboard events with SendInput.  It does not use PyAutoGUI or any
other control framework.
"""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import POINTER, Structure, Union, c_size_t, sizeof
from ctypes.wintypes import DWORD, LONG, UINT, WORD
from dataclasses import dataclass
from enum import StrEnum

from ..data.catalog import JesterCatalog
from .recognizer import Prediction


class Action(StrEnum):
    SCROLL_UP = "scroll_up"
    SCROLL_DOWN = "scroll_down"
    ZOOM_IN = "zoom_in"
    ZOOM_OUT = "zoom_out"


CLASS_NAMES = JesterCatalog.TARGET_CLASSES


def action_map(
    invert_scroll: bool = False,
    invert_zoom: bool = False,
) -> tuple[Action | None, ...]:
    """Read the actual class order and map it to page actions.

    Jester's "Swiping Up" is stored as class scroll_down and "Swiping Down" as
    class scroll_up.  The default therefore follows the trained class names:
    a hand swipe up produces a downward page scroll.  Set invert_scroll to map
    hand-up to wheel-up instead.
    """
    mapping: list[Action | None] = []
    for name in CLASS_NAMES:
        if name == "scroll_down":
            mapping.append(Action.SCROLL_UP if invert_scroll else Action.SCROLL_DOWN)
        elif name == "scroll_up":
            mapping.append(Action.SCROLL_DOWN if invert_scroll else Action.SCROLL_UP)
        elif name == "zoom_in":
            mapping.append(Action.ZOOM_OUT if invert_zoom else Action.ZOOM_IN)
        elif name == "zoom_out":
            mapping.append(Action.ZOOM_IN if invert_zoom else Action.ZOOM_OUT)
        elif name in ("no_gesture", "other"):
            mapping.append(None)
        else:
            raise ValueError(f"Unexpected class name: {name}")
    return tuple(mapping)


@dataclass(frozen=True)
class Trigger:
    action: Action
    class_name: str
    confidence: float


class TriggerPolicy:
    """Accept a completed segment only with enough confidence and after cooldown.

    There is no direction lock.  A new segment of any action is accepted after
    the cooldown, so opposite gestures are possible one after another.
    """

    def __init__(
        self,
        *,
        scroll_threshold: float = 0.50,
        zoom_threshold: float = 0.55,
        cooldown: float = 0.60,
        invert_scroll: bool = False,
        invert_zoom: bool = False,
        confirm_strokes: int = 1,
        confirm_window: float = 2.50,
    ):
        if not 0 < scroll_threshold <= 1 or not 0 < zoom_threshold <= 1:
            raise ValueError("Confidence thresholds must be in (0, 1]")
        if cooldown < 0:
            raise ValueError("Cooldown must not be negative")
        if confirm_strokes not in (1, 2):
            raise ValueError("confirm_strokes must be 1 or 2")
        if confirm_window <= 0:
            raise ValueError("confirm_window must be positive")

        self.scroll_threshold = scroll_threshold
        self.zoom_threshold = zoom_threshold
        self.cooldown = cooldown
        self.actions = action_map(invert_scroll, invert_zoom)
        self.confirm_strokes = confirm_strokes
        self.confirm_window = confirm_window
        self._last_trigger = float("-inf")
        self._pending_action: Action | None = None
        self._pending_time = 0.0

    def action_for(self, class_id: int) -> Action | None:
        return self.actions[class_id]

    def threshold_for(self, action: Action) -> float:
        return (
            self.zoom_threshold
            if action in (Action.ZOOM_IN, Action.ZOOM_OUT)
            else self.scroll_threshold
        )

    def decide(self, prediction: Prediction, timestamp: float) -> Trigger | None:
        action = self.actions[prediction.class_id]
        if action is None:
            return None
        if prediction.confidence < self.threshold_for(action):
            return None
        if timestamp - self._last_trigger < self.cooldown:
            return None

        if self.confirm_strokes <= 1:
            self._last_trigger = timestamp
            return Trigger(action, prediction.class_name, prediction.confidence)

        # Two-stroke confirmation: a preparation or return stroke is usually
        # followed by the opposite active stroke, so it must not trigger alone.
        if (
            self._pending_action is None
            or timestamp - self._pending_time > self.confirm_window
        ):
            self._pending_action = action
            self._pending_time = timestamp
            return None

        if action != self._pending_action:
            self._pending_action = action
            self._pending_time = timestamp
            return None

        self._pending_action = None
        self._pending_time = 0.0
        self._last_trigger = timestamp
        return Trigger(action, prediction.class_name, prediction.confidence)


# --- Windows SendInput -----------------------------------------------------

ULONG_PTR = c_size_t

MOUSEEVENTF_WHEEL = 0x0800
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
VK_CONTROL = 0x11
WHEEL_DELTA = 120


class MOUSEINPUT(Structure):
    _fields_ = [
        ("dx", LONG),
        ("dy", LONG),
        ("mouseData", DWORD),
        ("dwFlags", DWORD),
        ("time", DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(Structure):
    _fields_ = [
        ("wVk", WORD),
        ("wScan", WORD),
        ("dwFlags", DWORD),
        ("time", DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(Structure):
    _fields_ = [
        ("uMsg", DWORD),
        ("wParamL", WORD),
        ("wParamH", WORD),
    ]


class _INPUTUNION(Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", DWORD),
        ("u", _INPUTUNION),
    ]


class WindowsInput:
    """Inject wheel and Ctrl+wheel events with SendInput.

    The wheel is routed by Windows to the window under the mouse pointer, so
    the browser must be the foreground window and the pointer must be over the
    page while testing.
    """

    def __init__(
        self,
        *,
        scroll_steps: int = 4,
        zoom_steps: int = 2,
        scroll_interval: float = 0.012,
        zoom_interval: float = 0.020,
        dry_run: bool = False,
        verbose: bool = False,
    ):
        if scroll_steps < 1 or zoom_steps < 1:
            raise ValueError("Input steps must be positive")
        if scroll_interval < 0 or zoom_interval < 0:
            raise ValueError("Input intervals must not be negative")
        if not dry_run and sys.platform != "win32":
            raise RuntimeError("Windows SendInput requires Windows")

        self.scroll_steps = scroll_steps
        self.zoom_steps = zoom_steps
        self.scroll_interval = scroll_interval
        self.zoom_interval = zoom_interval
        self.dry_run = dry_run
        self.verbose = verbose

        self.sent: list[tuple] = []
        self._ctrl_down = False
        self._user32 = None
        if not dry_run:
            self._user32 = ctypes.WinDLL("user32", use_last_error=True)
            self._user32.SendInput.argtypes = [UINT, POINTER(INPUT), ctypes.c_int]
            self._user32.SendInput.restype = UINT

    def emit(self, action: Action) -> None:
        if action in (Action.SCROLL_UP, Action.SCROLL_DOWN):
            delta = WHEEL_DELTA if action == Action.SCROLL_UP else -WHEEL_DELTA
            for _ in range(self.scroll_steps):
                self._wheel(delta)
                time.sleep(self.scroll_interval)
            return

        if action in (Action.ZOOM_IN, Action.ZOOM_OUT):
            delta = WHEEL_DELTA if action == Action.ZOOM_IN else -WHEEL_DELTA
            self._key(VK_CONTROL, down=True)
            try:
                for _ in range(self.zoom_steps):
                    self._wheel(delta)
                    time.sleep(self.zoom_interval)
            finally:
                self._key(VK_CONTROL, down=False)
            return

        raise ValueError(f"Unsupported action: {action}")

    def close(self) -> None:
        # A zoom interrupted by a SendInput error must not leave Ctrl pressed.
        if self._ctrl_down:
            try:
                self._key(VK_CONTROL, down=False)
            except OSError:
                pass

    def probe(self) -> int:
        """Send a harmless zero-delta wheel plus a Ctrl press/release.

        Use this only to verify that the native event path works.  A zero wheel
        delta does not scroll the page, and Ctrl is always released.
        """
        if self.dry_run:
            self._wheel(0)
            self._key(VK_CONTROL, down=True)
            self._key(VK_CONTROL, down=False)
            return 3

        self._wheel(0)
        self._key(VK_CONTROL, down=True)
        try:
            return 3
        finally:
            # Always release Ctrl even if the probe is interrupted.
            self._key(VK_CONTROL, down=False)

    def _wheel(self, delta: int) -> None:
        if self.dry_run:
            self.sent.append(("wheel", delta))
            if self.verbose:
                print(f"[dry-run] wheel {delta:+d}", flush=True)
            return
        self._send([self._mouse_event(delta)])

    def _key(self, vk: int, *, down: bool) -> None:
        if self.dry_run:
            self.sent.append(("key", vk, down))
            if self.verbose:
                print(f"[dry-run] key {vk:#x} {'down' if down else 'up'}", flush=True)
            self._ctrl_down = down
            return
        self._send([self._keyboard_event(vk, down=down)])
        self._ctrl_down = down

    @staticmethod
    def _mouse_event(delta: int) -> INPUT:
        event = INPUT(type=INPUT_MOUSE)
        event.mi = MOUSEINPUT(
            0,
            0,
            delta & 0xFFFFFFFF,
            MOUSEEVENTF_WHEEL,
            0,
            0,
        )
        return event

    @staticmethod
    def _keyboard_event(vk: int, *, down: bool) -> INPUT:
        event = INPUT(type=INPUT_KEYBOARD)
        event.ki = KEYBDINPUT(
            vk,
            0,
            0 if down else KEYEVENTF_KEYUP,
            0,
            0,
        )
        return event

    def _send(self, events: list[INPUT]) -> None:
        array = (INPUT * len(events))(*events)
        sent = self._user32.SendInput(len(events), array, sizeof(INPUT))
        if sent != len(events):
            error = ctypes.get_last_error()
            raise OSError(
                f"SendInput sent {sent}/{len(events)} events (WinError {error})"
            )
