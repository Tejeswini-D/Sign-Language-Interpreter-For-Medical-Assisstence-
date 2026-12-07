"""Reusable sign predictor for the Medical Sign Interpreter.

Same features and model as live_ui.py (2 hands x 21 pts + 33 pose pts, xyz = 225
values), but with no OpenCV window, so a web UI can call it.

Differences from live_ui.py:
  * the prediction is cleared when no hands are visible (it used to stay on screen)
  * the prediction is cleared after several consecutive low-confidence frames
  * the model is loaded once; MediaPipe is created lazily so the logic is testable
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).with_name("asl_model_hands_pose.pkl")

# Must match the column order used in collect_hands_pose.py / train_model.py
FEATURE_COLUMNS = (
    [f"h{h + 1}_{a}{i}" for h in range(2) for i in range(21) for a in "xyz"]
    + [f"p_{a}{i}" for i in range(33) for a in "xyz"]
)
assert len(FEATURE_COLUMNS) == 225


def get_classes(model_path: Path = MODEL_PATH) -> list[str]:
    """Sign names the model knows (for display in the UI)."""
    return [str(c) for c in joblib.load(model_path).classes_]


def extract_features(hand_result, pose_result) -> tuple[list[float], int]:
    """Build the 225-value row exactly as collect_hands_pose.py does.

    Hands are taken in MediaPipe's detection order (max 2) and zero padded to 126
    values; pose is 99 values, or zeros if no pose was found.
    Returns (row, number_of_hands).
    """
    row: list[float] = []
    num_hands = 0
    if hand_result.multi_hand_landmarks:
        num_hands = len(hand_result.multi_hand_landmarks)
        for hand in hand_result.multi_hand_landmarks[:2]:
            for lm in hand.landmark:
                row.extend([lm.x, lm.y, lm.z])
    row.extend([0.0] * (126 - len(row)))

    if pose_result.pose_landmarks:
        for lm in pose_result.pose_landmarks.landmark:
            row.extend([lm.x, lm.y, lm.z])
    else:
        row.extend([0.0] * 99)
    return row, num_hands


@dataclass
class Result:
    label: str | None        # smoothed prediction, None if nothing confident
    confidence: float        # mean confidence of the smoothed label
    raw_label: str | None    # this frame's prediction before smoothing
    raw_confidence: float
    num_hands: int
    frame: np.ndarray | None = None  # annotated BGR frame (mirrored)


class SignPredictor:
    def __init__(self, model_path: Path = MODEL_PATH, threshold: float = 0.40,
                 history: int = 10, max_misses: int = 15):
        self.model = joblib.load(model_path)
        self.classes = self.model.classes_
        self.threshold = threshold
        self.max_misses = max_misses
        self.history: deque[tuple[str, float]] = deque(maxlen=history)
        self._misses = 0
        self._hands = None
        self._pose = None
        self._mp = None

    # ---- classification + smoothing (no MediaPipe needed) -----------------
    def update(self, row: list[float], num_hands: int) -> Result:
        if num_hands == 0:
            self.history.clear()
            self._misses = 0
            return Result(None, 0.0, None, 0.0, 0)

        X = pd.DataFrame([row], columns=FEATURE_COLUMNS)
        probs = self.model.predict_proba(X)[0]
        i = int(np.argmax(probs))
        raw_label, raw_conf = str(self.classes[i]), float(probs[i])

        if raw_conf >= self.threshold:
            self.history.append((raw_label, raw_conf))
            self._misses = 0
        else:
            self._misses += 1
            if self._misses >= self.max_misses:
                self.history.clear()

        label, conf = self._vote()
        return Result(label, conf, raw_label, raw_conf, num_hands)

    def _vote(self) -> tuple[str | None, float]:
        if not self.history:
            return None, 0.0
        label = Counter(l for l, _ in self.history).most_common(1)[0][0]
        confs = [c for l, c in self.history if l == label]
        return label, float(np.mean(confs))

    # ---- full pipeline: BGR camera frame -> Result -------------------------
    def _init_mediapipe(self):
        import mediapipe as mp  # needs a version that still ships mp.solutions
        self._mp = mp
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=2,
            min_detection_confidence=0.7, min_tracking_confidence=0.7)
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.7, min_tracking_confidence=0.7)

    def process(self, frame_bgr: np.ndarray, draw: bool = True) -> Result:
        if self._hands is None:
            self._init_mediapipe()
        mp = self._mp

        # The training data was collected on a mirrored frame, so mirror here too.
        frame = cv2.flip(frame_bgr, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hand_result = self._hands.process(rgb)
        pose_result = self._pose.process(rgb)

        row, num_hands = extract_features(hand_result, pose_result)
        result = self.update(row, num_hands)

        if draw:
            if hand_result.multi_hand_landmarks:
                for h in hand_result.multi_hand_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame, h, mp.solutions.hands.HAND_CONNECTIONS)
            if pose_result.pose_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, pose_result.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
        result.frame = frame
        return result

    def close(self):
        if self._hands is not None:
            self._hands.close()
            self._pose.close()
            self._hands = self._pose = None
