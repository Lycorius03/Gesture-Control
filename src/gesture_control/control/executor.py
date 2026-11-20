import sys

from .prediction_processor import Action


WINDOWS = sys.platform == "win32"
# PyAutoGUI 0.9.54 forwards the raw wheel delta on Windows.
WHEEL_DELTA = 120 if WINDOWS else 1


def _windows_wheel_target():
    from ctypes import WinDLL
    from ctypes.wintypes import HWND, POINT, UINT

    user32 = WinDLL("user32")
    foreground = user32.GetForegroundWindow
    foreground.argtypes, foreground.restype = [], HWND
    window_at = user32.WindowFromPoint
    window_at.argtypes, window_at.restype = [POINT], HWND
    ancestor = user32.GetAncestor
    ancestor.argtypes, ancestor.restype = [HWND, UINT], HWND

    def is_focused(x, y):
        # Windows can route wheel input to an inactive window under the pointer.
        focused = foreground()
        hovered = window_at(POINT(x, y))
        return bool(focused and hovered and ancestor(hovered, 2) == focused)  # GA_ROOT

    return is_focused


class ActionExecutor:
    def __init__(self, zoom_mode="wheel", *, backend=None):
        if zoom_mode not in {"wheel", "shortcut"}:
            raise ValueError("Zoom mode must be 'wheel' or 'shortcut'")
        self._wheel_target = None
        if backend is None:
            import pyautogui as backend

            if WINDOWS:
                self._wheel_target = _windows_wheel_target()
        self.zoom_mode = zoom_mode
        self.backend = backend

    def execute(self, action: Action, steps: int):
        if action == Action.STOP:
            return

        zooming = action in (Action.ZOOM_IN, Action.ZOOM_OUT)
        positive = action in (Action.ZOOM_IN, Action.SCROLL_UP)
        shortcut = zooming and self.zoom_mode == "shortcut"
        if not shortcut and self._wheel_target is not None:
            self.backend.failSafeCheck()
            if not self._wheel_target(*self.backend.position()):
                return
        delta = steps * WHEEL_DELTA * (1 if positive else -1)
        if not zooming:
            self.backend.scroll(delta, _pause=False)
            return

        self.backend.keyDown("ctrl", _pause=False)
        try:
            if shortcut:
                self.backend.press("+" if positive else "-", presses=steps, _pause=False)
            else:
                self.backend.scroll(delta, _pause=False)
        finally:
            # The cursor may have hit a fail-safe corner after pressing Ctrl.
            key_up = self.backend.keyUp
            release = getattr(key_up, "__wrapped__", key_up)
            release("ctrl", _pause=False)
