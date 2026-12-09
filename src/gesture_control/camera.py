from collections.abc import Callable
from time import perf_counter

import cv2
import torch

from .config import Config
from .engine import Action, ControlEngine
from .model import load_model


def run_camera(stopped: Callable[[], bool], publish: Callable[[Action], None]) -> None:
    config = Config()
    device = config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model = load_model(config, device)
    engine = ControlEngine(config, model, device)
    if stopped():
        return

    backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
    capture = cv2.VideoCapture(config.camera_index, backend)
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open camera index {config.camera_index}")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera_height)
        capture.set(cv2.CAP_PROP_FPS, config.camera_fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        origin = perf_counter()

        index = 0
        while not stopped():
            ok, frame = capture.read()
            if not ok:
                if index == 0:
                    raise OSError("Camera produced no frames")
                for action in engine.finish():
                    publish(action)
                return
            timestamp = perf_counter() - origin
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            for action in engine.process(rgb, index, timestamp):
                publish(action)
            index += 1
    finally:
        capture.release()
