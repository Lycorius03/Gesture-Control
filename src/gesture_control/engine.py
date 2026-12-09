"""Locate motion episodes and classify 16-frame windows from cached frame features."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from gesture_recognition.data.catalog import JesterCatalog

from .config import Config
from .motion import MotionAnalyzer, MotionState
from .preprocess import frame_to_input, resize_short
from .trajectory import HandTrajectory

CLASSES = JesterCatalog.TARGET_CLASSES
COMMANDS = ("scroll_up", "scroll_down", "zoom_in", "zoom_out")


@dataclass
class Action:
    action: str
    timestamp: float
    amplitude: float


@dataclass
class _Episode:
    onset: int
    onset_time: float
    peak: float = 0.0
    last_active_time: float = 0.0
    done: bool = False
    last_eval_time: float = 0.0
    streak_class: str = ""
    streak: int = 0


class FeatureRing:
    """Rolling store of per-frame encoder features (tiny: 576 floats per frame)."""

    def __init__(self, seconds: float, max_fps: float = 60.0):
        self.max_frames = int(seconds * max_fps) + 8
        self.values: dict[int, torch.Tensor] = {}
        self.order: deque[int] = deque()

    def add(self, index: int, feature: torch.Tensor) -> None:
        # Features stay on the compute device; they are tiny (2.3 KB per frame).
        self.values[index] = feature.detach().float().reshape(-1)
        self.order.append(index)
        while len(self.order) > self.max_frames:
            self.values.pop(self.order.popleft(), None)

    def gather(self, picks: np.ndarray) -> torch.Tensor | None:
        try:
            return torch.stack([self.values[int(i)] for i in picks])
        except KeyError:
            return None

    def prune_before(self, index: int) -> None:
        while self.order and self.order[0] < index:
            self.values.pop(self.order.popleft(), None)


class ControlEngine:
    """Motion-gated, multi-window classifier that emits at most one action per stroke."""

    def __init__(self, config: Config, model: torch.nn.Module, device: torch.device):
        self.config = config
        self.model = model
        self.device = device

        self.trajectory = HandTrajectory()
        self.motion = MotionAnalyzer(
            short_side=config.motion_short_side,
            min_speed=config.motion_min_speed,
            hot_fraction=config.hot_fraction,
            side_margin=config.motion_side_margin,
            max_speed=config.motion_max_speed,
        )
        self.features = FeatureRing(config.buffer_seconds, max_fps=70.0)
        self.baseline: deque[float] = deque(maxlen=512)
        #: per-frame motion states, needed to describe a temporal window for motion fusion
        self.motion_history: dict[int, MotionState] = {}
        self.motion_order: deque[int] = deque()
        self.episode: _Episode | None = None
        self.previous_action: Action | None = None
        self.frame_times: deque[float] = deque(maxlen=31)
        self.fps = 30.0
        self.onset_streak = 0
        self._pending: list[tuple[int, torch.Tensor]] = []

    @property
    def lengths(self) -> tuple[float, ...]:
        return tuple(sorted({length for params in self.config.gestures.values()
                             for length in params.windows}))

    # ------------------------------------------------------------------ public
    def process(self, rgb: np.ndarray, index: int, timestamp: float) -> list[Action]:
        state = self.motion.update(np.ascontiguousarray(rgb), index, timestamp)
        self.trajectory.update(rgb, state)
        self._track_fps(timestamp)

        self.baseline.append(state.hot_energy)
        self.motion_history[index] = state
        self.motion_order.append(index)
        while len(self.motion_order) > int(self.config.buffer_seconds * 70) + 8:
            self.motion_history.pop(self.motion_order.popleft(), None)
        onset_level, _ = self._levels()
        # Encode a little before the onset too: windows may start up to ~0.2 s earlier.
        if self.episode is not None or state.hot_energy > onset_level * 0.35:
            self._queue_encode(rgb, index)

        return self._update_episode(state, index, timestamp)

    def finish(self) -> list[Action]:
        self._flush_encodes()
        if self.episode is None or self.episode.done:
            self.episode = None
            return []
        episode = self.episode
        timestamp = self.frame_times[-1] if self.frame_times else episode.onset_time
        index = int(self.features.order[-1]) if self.features.order else episode.onset
        actions = self._decide(episode, index, timestamp, final=True)
        self.episode = None
        return actions

    # ------------------------------------------------------------- features
    def _queue_encode(self, rgb: np.ndarray, index: int) -> None:
        """Prepare one frame for the encoder; frames are flushed in batches (cheaper launches)."""
        stored = resize_short(rgb, self.config.store_short_side)
        self._pending.append((index, frame_to_input(stored)))
        if len(self._pending) >= self.config.encode_batch:
            self._flush_encodes()

    def _flush_encodes(self) -> None:
        if not self._pending:
            return
        indices = [index for index, _ in self._pending]
        batch = torch.stack([tensor for _, tensor in self._pending]).to(self.device)
        self._pending.clear()
        with torch.inference_mode():
            features = self.model.feature_extractor.encode(batch)
        for index, feature in zip(indices, features):
            self.features.add(index, feature)

    def _track_fps(self, timestamp: float) -> None:
        if self.frame_times:
            delta = timestamp - self.frame_times[-1]
            if 1e-3 < delta < 0.5:
                self.frame_times.append(timestamp)
                if len(self.frame_times) >= 5:
                    self.fps = 1.0 / float(np.median(np.diff(np.array(self.frame_times))))
            elif delta >= 0.5:
                self.frame_times.clear()
                self.frame_times.append(timestamp)
            return
        self.frame_times.append(timestamp)

    # ------------------------------------------------------------------ motion
    def _baseline_motion(self) -> float:
        if not self.baseline:
            return 0.0
        values = np.fromiter(self.baseline, dtype=np.float32)
        windows = max(16, min(int(self.config.baseline_seconds * self.fps), len(values)))
        return float(np.percentile(values[-windows:], 20))

    def _levels(self) -> tuple[float, float]:
        base = self._baseline_motion()
        onset = max(self.config.onset_floor, self.config.onset_ratio * base + 80.0)
        rest = max(self.config.rest_floor, self.config.rest_ratio * base + 30.0)
        return onset, rest

    # ----------------------------------------------------------------- episode
    def _update_episode(self, state: MotionState, index: int, timestamp: float) -> list[Action]:
        onset_level, rest_level = self._levels()
        motion = state.hot_energy
        actions: list[Action] = []

        if self.episode is None:
            if motion > onset_level:
                if self.onset_streak == 0:
                    self.onset_index = index
                self.onset_streak += 1
                if self.onset_streak >= self.config.onset_frames:
                    self.episode = _Episode(onset=self.onset_index, onset_time=timestamp)
                    self.episode.peak = motion
                    self.episode.last_active_time = timestamp
                    self.onset_streak = 0
            else:
                self.onset_streak = 0
            return actions

        episode = self.episode
        if motion > episode.peak:
            episode.peak = motion

        if motion > rest_level:
            episode.last_active_time = timestamp

        elapsed = timestamp - episode.onset_time
        if (self.config.early_trigger and not episode.done
                and elapsed >= self.config.early_min_seconds
                and timestamp - episode.last_eval_time >= self.config.early_interval):
            episode.last_eval_time = timestamp
            actions = self._decide(episode, index, timestamp, final=False)
            if actions:
                # Keep the episode open: the natural return stroke belongs to it, so it can
                # never start a second decision (episode.done is set by _decide).
                return actions

        if timestamp - episode.last_active_time >= self.config.dip_seconds:
            if not episode.done and elapsed >= self.config.min_episode_seconds:
                # Include the quiet tail in the final decision.
                actions.extend(self._decide(episode, index, timestamp, final=True))
            self.episode = None
            self.features.prune_before(max(episode.onset - 8, 0))
            return actions

        if elapsed > self.config.max_episode_seconds:
            if not episode.done:
                actions.extend(self._decide(episode, index, timestamp, final=True))
            self.episode = None
            self.features.prune_before(max(episode.onset - 8, 0))
        return actions

    # --------------------------------------------------------------- windows
    def _window_grid(self, onset: int, limit: int, final: bool = False) -> list[tuple]:
        """Causal temporal windows for one decision.

        Onset-anchored windows carry most of the evidence; when the episode has ended one
        end-anchored window per length is added so long actions are not cut at the onset.
        Each window is (length, 16 frame picks, dense start, dense stop, anchor).
        """
        if not self.features.order:
            return []
        first = self.features.order[0]
        indices = np.array([i for i in self.motion_order if first <= i <= limit])
        if len(indices) < 3 or onset not in self.motion_history:
            return []
        times = np.array([self.motion_history[i].timestamp for i in indices])
        onset_time = self.motion_history[onset].timestamp
        windows = []
        for length in self.lengths:
            starts = [(onset_time + offset, "onset") for offset in self.config.window_offsets]
            if final:
                starts.append((times[-1] - length, "end"))
            for start, anchor in starts:
                start = max(times[0], start)
                stop = min(times[-1], start + length)
                if stop - start < length * (0.5 if anchor == "end" else 0.2):
                    continue
                targets = np.linspace(start, stop, 16)
                right = np.clip(times.searchsorted(targets), 1, len(times) - 1)
                left = right - 1
                closest = np.where(times[right] - targets < targets - times[left], right, left)
                picks = indices[closest]
                windows.append((length, picks, int(picks[0]), int(picks[-1]), anchor))
        unique = {}
        for length, picks, start, stop, anchor in windows:
            unique[(tuple(int(p) for p in picks), length, anchor)] = (length, picks, start, stop, anchor)
        return list(unique.values())

    # ------------------------------------------------------------- features
    def _window_motion(self, start: int, stop: int) -> np.ndarray | None:
        """Six causal hand-motion features over the dense frame span of one window."""
        states = []
        for index in range(int(start), int(stop) + 1):
            state = self.motion_history.get(index)
            if state is None:
                return None
            states.append(state)
        if len(states) < 3:
            return None
        hot = np.maximum(np.array([s.hot_energy for s in states], dtype=np.float32), 1e-3)
        weight = hot / hot.sum()
        v = np.array([s.speed_v for s in states], dtype=np.float32)
        return np.array([
            float((v * weight).sum()),
            float((weight * (v < 0)).sum()),
            float(np.median(v)),
            float(states[-1].center[1] - states[0].center[1]),
            float(states[-1].spread[1] - states[0].spread[1]),
            float(states[-1].spread[0] - states[0].spread[0]),
        ], dtype=np.float32)

    def _fuse(self, row: np.ndarray, features: np.ndarray | None) -> np.ndarray:
        """Guarded, mass-preserving re-ranking of the four command classes."""
        if features is None or not self.config.motion_fusion:
            return row
        mu = np.array(self.config.fusion_mu, dtype=np.float32)
        sd = np.array(self.config.fusion_sd, dtype=np.float32)
        z = (features - mu) / sd
        if float(np.abs(z).max()) > self.config.fusion_gate:
            return row  # outside the fitted feature range: leave the network answer alone
        weights = np.array(self.config.fusion_weights, dtype=np.float32)
        command_mass = float(row[:4].sum())
        reweighted = row[:4] * np.exp(weights @ z)
        total = float(reweighted.sum())
        fused = row.copy()
        if total > 1e-12 and command_mass > 1e-12:
            fused[:4] = reweighted / total * command_mass
        return fused

    def _score(self, windows: list[tuple], swipe_boost: np.ndarray) -> tuple[np.ndarray, list[tuple]] | None:
        self._flush_encodes()
        stacked, meta, motions = [], [], []
        for length, picks, start, stop, anchor in windows:
            features = self.features.gather(picks)
            if features is None:
                continue
            stacked.append(features)
            meta.append((length, anchor))
            motions.append(self._window_motion(start, stop))
        if not stacked:
            return None
        tensor = torch.stack(stacked)
        with torch.inference_mode():
            logits = self.model.classify(tensor).float().cpu().numpy()
        logits += np.asarray(self.config.class_bias, dtype=np.float32)
        logits[:, :2] += swipe_boost
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs = np.stack([self._fuse(row, motion) for row, motion in zip(probs, motions)])
        return probs, meta

    # --------------------------------------------------------------- decision
    def _decide(self, episode: _Episode, index: int, timestamp: float, final: bool) -> list[Action]:
        if episode.peak < self.config.min_peak_motion * 0.6:
            return []
        if (final and timestamp - episode.onset_time < self.config.short_episode_seconds
                and episode.peak < self.config.short_episode_peak):
            return []
        windows = self._window_grid(episode.onset, index, final=final)
        swipe = self.trajectory.late_swipe(episode.onset, timestamp)
        swipe_boost = self.config.late_swipe_gain * swipe
        scored = self._score(windows, swipe_boost)
        if scored is None:
            return []
        probs, valid = scored
        cue = self.trajectory.evidence(episode.onset)
        direction = int(swipe_boost.argmax())
        if swipe_boost[direction] > 0.7 and (cue is None or cue[1] < 0.6):
            cue = (direction, 0.0, max(0.66, float(swipe[direction])))
        if cue is not None:
            winner, strength, _ = cue
            probs[:, winner] *= np.exp(self.config.trajectory_gain * strength)
            probs /= probs.sum(axis=1, keepdims=True)

        scores: dict[str, tuple[float, float]] = {}
        for name in COMMANDS:
            params = self.config.gestures[name]
            # every class uses its configured onset-anchored lengths plus all end-anchored windows
            mask = np.array([anchor == "end" or length in params.windows
                             for length, anchor in valid])
            if not mask.any():
                continue
            subset = probs[mask]
            aggregate = subset.mean(axis=0) if self.config.aggregate == "mean" else np.median(subset, axis=0)
            votes = subset.argmax(axis=1)
            index = CLASSES.index(name)
            scores[name] = (float(aggregate[index]), float((votes == index).mean()))

        # Require independent evidence when a candidate immediately follows an action.
        previous = self.previous_action
        following_return = previous is not None and (
            episode.onset_time - previous.timestamp < self.config.return_seconds
        )
        cue_class, _, displacement = cue if cue is not None else (-1, 0, -1)
        vote_mean = probs.mean(axis=0)
        best = None
        for name, (probability, agreement) in scores.items():
            params = self.config.gestures[name]
            if not params.enabled or name not in self.config.command_classes:
                continue
            class_index = CLASSES.index(name)
            threshold = params.threshold if final else max(params.threshold, self.config.early_threshold)
            if 0 <= displacement < 0.45:
                threshold = max(threshold, self.config.weak_motion_threshold)
            if cue_class == class_index and displacement > 0.85:
                threshold -= self.config.trajectory_bonus
            if following_return and (cue_class != class_index or displacement < 0.55):
                threshold = max(threshold, self.config.return_threshold)
            if probability < threshold or agreement < params.agreement:
                continue
            runner_up = max(np.delete(vote_mean, class_index))
            if probability - runner_up < self.config.margin:
                continue
            if best is None or probability > best[1]:
                best = (name, probability, agreement)
        if best is None:
            episode.streak, episode.streak_class = 0, ""
            return []

        name = best[0]
        if not final:
            if episode.streak_class == name:
                episode.streak += 1
            else:
                episode.streak_class, episode.streak = name, 1
            if episode.streak < self.config.early_streak:
                return []
        episode.done = True
        action = Action(name, float(timestamp), float(self.config.gestures[name].amplitude))
        self.previous_action = action
        return [action]
