from __future__ import annotations

import json
import logging
import secrets
from http.server import BaseHTTPRequestHandler, HTTPServer
from select import select
from threading import Event, Lock, Thread
from time import monotonic
from urllib.parse import urlsplit


_LOGGER = logging.getLogger(__name__)
_CAMERA_LOCK = Lock()
_SCROLL_DIRECTIONS = {"scroll_up": -1, "scroll_down": 1}


class _ScrollHandler(BaseHTTPRequestHandler):
    timeout = 1.0

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        session = self.server.session
        origin = self.headers.get("Origin", "")
        try:
            address = urlsplit(origin)
            local = address.scheme in ("http", "https") and address.hostname in ("127.0.0.1", "localhost", "::1")
        except ValueError:
            local = False
        if self.path != session.path or not local:
            self.send_error(404)
            return

        try:
            self._stream(origin, session.stopped)
        except (ConnectionError, TimeoutError):
            pass
        except Exception:
            _LOGGER.exception("Gesture control stopped")
        finally:
            session.stopped.set()

    def _stream(self, origin: str, stopped: Event):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", origin)
        self.end_headers()

        next_ping = 0.0

        def disconnected():
            nonlocal next_ping
            if stopped.is_set():
                return True
            if monotonic() >= next_ping:
                if select([self.connection], [], [], 0)[0]:
                    return True
                self.wfile.write(b": keep-alive\n\n")
                next_ping = monotonic() + 1.0
            return False

        def publish(action):
            # Zoom still participates in the engine's episode and return-stroke logic.
            direction = _SCROLL_DIRECTIONS.get(action.action)
            if direction is not None and not disconnected():
                payload = json.dumps([direction, action.amplitude])
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))

        if not disconnected():
            from .camera import run_camera

            run_camera(disconnected, publish)


class ControlSession:
    """Own one camera while the enabled browser tab is listening for scroll events."""

    def __init__(self):
        if not _CAMERA_LOCK.acquire(blocking=False):
            raise OSError("The hand gesture camera is already in use by another session")

        self.stopped = Event()
        self.path = f"/events/{secrets.token_urlsafe(24)}"
        try:
            self._server = HTTPServer(("127.0.0.1", 0), _ScrollHandler)
            self._server.session = self
            self._server.timeout = 0.25
            self.url = f"http://127.0.0.1:{self._server.server_port}{self.path}"
            self._thread = Thread(target=self._serve, name="gesture-control", daemon=True)
            self._thread.start()
        except BaseException:
            if hasattr(self, "_server"):
                self._server.server_close()
            _CAMERA_LOCK.release()
            raise

    def _serve(self):
        try:
            with self._server:
                # Allow the browser to mount the component before giving up the camera slot.
                deadline = monotonic() + 15.0
                while not self.stopped.is_set() and monotonic() < deadline:
                    self._server.handle_request()
        finally:
            self.stopped.set()
            _CAMERA_LOCK.release()

    def close(self):
        self.stopped.set()
        self._thread.join(timeout=2.0)
