"""Default runtime parameters from the standalone controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class GestureParams:
    """Per-gesture decision settings."""

    enabled: bool = True
    threshold: float = 0.45      # minimum aggregated probability for this class
    agreement: float = 0.55      # minimum fraction of windows whose argmax is this class
    windows: tuple[float, ...] = (1.4,)   # temporal window lengths (seconds) anchored at onset
    amplitude: float = 0.5       # scroll: fraction of viewport; zoom: relative scale change


@dataclass
class Config:
    # ---------------------------------------------------------------- model
    #: Directory holding the Stage-2 experiment folders (gesture_former_0_0, ...).
    checkpoint_dir: Path = PROJECT / "artifacts" / "results" / "stage2_full_jester_15ep"
    model_name: str = "gesture_former_0_0"
    device: str = "auto"
    encoding_batch: int = 64          # frames per MobileNet forward chunk

    # ----------------------------------------------------------- preprocessing
    store_short_side: int = 256       # buffered frame resolution (matches the training resize)
    buffer_seconds: float = 3.2       # rolling frame history kept for window sampling
    encode_batch: int = 8             # frames per MobileNet forward (amortises launch overhead)

    # ---------------------------------------------------------------- motion
    motion_short_side: int = 144
    motion_min_speed: float = 20.0    # px/s; below this everything is considered noise
    motion_side_margin: float = 0.145
    motion_max_speed: float = 4200.0   # outlier limit in 1080p-equivalent px/s
    hot_fraction: float = 0.15        # top fraction of moving pixels = hand

    # ---------------------------------------------------------- segmentation
    baseline_seconds: float = 2.5     # window for the adaptive motion baseline
    onset_ratio: float = 2.6          # onset when motion exceeds baseline * ratio ...
    onset_floor: float = 240.0        # ... and this absolute speed (px/s)
    rest_floor: float = 180.0         # normalized motion below this can end an episode
    rest_ratio: float = 1.35          # episode ends when motion falls back to baseline * ratio
    dip_seconds: float = 0.42         # ... for this long; a short dip mid-stroke or at the apex
                                      # must not split one action into two episodes, so the natural
                                      # return stroke stays inside the episode that already fired
    onset_frames: int = 2             # consecutive frames above onset threshold
    min_peak_motion: float = 320.0    # a candidate must reach this speed at some point
    min_episode_seconds: float = 0.36 # ignore twitches shorter than this
    short_episode_seconds: float = 0.44
    short_episode_peak: float = 550.0
    max_episode_seconds: float = 3.4  # force a decision for very long motion episodes

    # ------------------------------------------------------------ decision
    #: With several windows per action the class must win the aggregate vote.
    aggregate: str = "mean"           # "mean" | "median"
    window_offsets: tuple[float, ...] = (0.0, -0.2)   # window start offsets (s) around the onset
    #: Per-class log-bias applied to the 6-way output before voting.  The frozen network
    #: systematically under-predicts the two swipe classes and over-predicts zoom_in on webcam
    #: footage; the vector below was calibrated on the annotated action windows (leave-one-video
    #: -out accuracy 0.820 vs 0.729 without it) and is applied identically for camera and files.
    class_bias: tuple[float, ...] = (0.9, 0.5, -0.6, 0.0, 0.0, 0.0)
    #: Guarded motion fusion: per-window re-ranking of the four command classes using causal
    #: hand-motion features.  The command probability mass is preserved (no_gesture/other
    #: rejection is untouched) and windows outside the fitted feature range are left alone.
    motion_fusion: bool = True
    fusion_mu: tuple[float, ...] = (-250.6119, 0.6095, -27.8780, -0.0899, 0.0215, 0.0042)
    fusion_sd: tuple[float, ...] = (312.1685, 0.1576, 136.4864, 0.1738, 0.0882, 0.0740)
    fusion_weights: tuple[tuple[float, ...], ...] = (
        (1.6599, 1.0234, -1.0378, -0.1795, 0.1240, 0.0744),
        (-0.7621, -1.1150, -0.3325, 0.3880, 0.0268, 0.3669),
        (-1.1653, -0.8531, 0.6979, -0.0825, 0.3468, -0.1048),
        (0.4515, 1.1552, 0.2476, -0.5327, 0.2149, -0.2158),
    )
    fusion_gate: float = 2.0          # skip fusion when max |z| exceeds this (out of support)
    trajectory_gain: float = 1.5
    late_swipe_gain: float = 2.3
    weak_motion_threshold: float = 0.58
    return_seconds: float = 1.0
    return_threshold: float = 0.85
    trajectory_bonus: float = 0.12
    margin: float = 0.0               # minimum lead over the runner-up class (probability units)
    command_classes: tuple[str, ...] = ("scroll_up", "scroll_down", "zoom_in", "zoom_out")
    #: Emit as soon as enough stable evidence is available instead of waiting for rest.
    early_trigger: bool = True
    early_min_seconds: float = 1.12    # earliest time after onset for an early decision
    early_interval: float = 0.14      # seconds between early evaluations
    early_threshold: float = 0.52     # aggregated probability required to fire early
    early_streak: int = 1             # consecutive evaluations naming the same class

    # ------------------------------------------------------------- gestures
    gestures: dict[str, GestureParams] = field(default_factory=lambda: {
        "scroll_up": GestureParams(threshold=0.42, agreement=0.50, windows=(1.8, 2.0), amplitude=0.45),
        "scroll_down": GestureParams(threshold=0.42, agreement=0.50, windows=(1.8, 2.0), amplitude=0.45),
        "zoom_in": GestureParams(threshold=0.47, agreement=0.50, windows=(1.8, 2.0), amplitude=1.18),
        "zoom_out": GestureParams(threshold=0.27, agreement=0.50, windows=(1.8, 2.0), amplitude=1.18),
    })

    # --------------------------------------------------------------- camera
    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30

    def __post_init__(self):
        self.gestures = {name: (params if isinstance(params, GestureParams) else GestureParams(**params))
                         for name, params in self.gestures.items()}
        for name in self.command_classes:
            if name not in self.gestures:
                raise ValueError(f"missing gesture parameters for {name}")

    @property
    def checkpoint(self) -> Path:
        return Path(self.checkpoint_dir) / self.model_name / "best.pth"
