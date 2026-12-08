"""Reusable sign predictor for the Medical Sign Interpreter.

Loads and strictly validates the Stage 4 Random Forest model and metadata,
delegates all landmark extraction and preprocessing to ``features.py`` (198
features, schema v2.0.0, Pose landmarks 0-22), and preserves the UI contract
for ``app.py`` and ``test.py``.
"""
from __future__ import annotations

import json
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np

from features import (
    FEATURE_SCHEMA_VERSION,
    MODEL_FEATURE_NAMES,
    POSE_INDICES,
    RAW_FEATURE_COUNT,
    extract_raw_landmarks,
    preprocess_sample,
    validate_finite,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "asl_model_hands_pose.pkl"
METADATA_PATH = BASE_DIR / "asl_model_hands_pose_metadata.json"
EXPECTED_FEATURE_COUNT = len(MODEL_FEATURE_NAMES)  # 198


def resolve_metadata_path(
    model_path: Path = MODEL_PATH,
    metadata_path: Path | None = None,
) -> Path:
    """Resolve the companion metadata JSON path relative to the model path."""
    if metadata_path is not None:
        return Path(metadata_path)
    resolved_model = Path(model_path)
    if resolved_model == MODEL_PATH:
        return METADATA_PATH
    return resolved_model.with_name(f"{resolved_model.stem}_metadata.json")


def load_and_validate_artifacts(
    model_path: Path = MODEL_PATH,
    metadata_path: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load the model and metadata JSON and enforce strict schema compatibility."""
    resolved_model = Path(model_path)
    resolved_meta = resolve_metadata_path(resolved_model, metadata_path)

    if not resolved_model.is_file():
        raise FileNotFoundError(f"Model artifact not found: {resolved_model}")
    if not resolved_meta.is_file():
        raise FileNotFoundError(f"Metadata artifact not found: {resolved_meta}")

    try:
        model = joblib.load(resolved_model)
    except Exception as exc:
        raise ValueError(
            f"Failed to load model artifact '{resolved_model}': {exc}"
        ) from exc

    try:
        metadata = json.loads(resolved_meta.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(
            f"Failed to parse metadata artifact '{resolved_meta}': {exc}"
        ) from exc

    if not isinstance(metadata, dict):
        raise ValueError("Metadata artifact must contain a JSON object.")

    for attr in ("predict_proba", "classes_", "n_features_in_"):
        if not hasattr(model, attr):
            raise ValueError(f"Loaded model is missing required attribute '{attr}'.")

    model_features = int(model.n_features_in_)
    if model_features != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Incompatible model feature count: expected {EXPECTED_FEATURE_COUNT}, "
            f"got {model_features}."
        )

    meta_version = metadata.get("feature_schema_version")
    if meta_version != FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible feature schema version: expected {FEATURE_SCHEMA_VERSION!r}, "
            f"got {meta_version!r}."
        )

    meta_count = metadata.get("expected_feature_count")
    if meta_count != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Incompatible metadata expected_feature_count: expected "
            f"{EXPECTED_FEATURE_COUNT}, got {meta_count!r}."
        )

    meta_pose = metadata.get("pose_indices")
    if meta_pose != list(POSE_INDICES):
        raise ValueError(
            f"Incompatible pose_indices in metadata: expected {list(POSE_INDICES)}, "
            f"got {meta_pose!r}."
        )

    meta_feature_names = metadata.get("feature_names")
    if meta_feature_names != MODEL_FEATURE_NAMES:
        raise ValueError(
            "Incompatible feature_names in metadata: names or ordering do not match "
            "features.MODEL_FEATURE_NAMES."
        )

    model_classes = [str(c) for c in model.classes_]
    meta_classes_raw = metadata.get("classes")
    if not isinstance(meta_classes_raw, list) or not meta_classes_raw:
        raise ValueError("Metadata 'classes' must be a non-empty list.")
    meta_classes = [str(c) for c in meta_classes_raw]
    if model_classes != meta_classes:
        raise ValueError(
            f"Class mismatch between model {model_classes} and metadata {meta_classes}."
        )

    return model, metadata


def get_classes(
    model_path: Path = MODEL_PATH,
    metadata_path: Path | None = None,
) -> list[str]:
    """Return validated sign class names known by the model (for UI display)."""
    model, _ = load_and_validate_artifacts(model_path, metadata_path)
    return [str(c) for c in model.classes_]


def extract_features(hand_result: Any, pose_result: Any) -> tuple[list[float], int]:
    """Extract the raw 225-value landmark row via ``features.extract_raw_landmarks``."""
    return extract_raw_landmarks(hand_result, pose_result)


def prepare_model_input(row: Sequence[float] | np.ndarray) -> tuple[np.ndarray, bool]:
    """Validate raw (225) or preprocessed (198) input and return (198-vector, has_any_hand).

    Raw 225-feature inputs are preprocessed once via ``features.preprocess_sample``.
    Preprocessed 198-feature inputs are validated without re-running normalization.
    """
    try:
        arr = np.asarray(row, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid non-numeric feature input: {exc}") from exc

    if arr.ndim != 1:
        raise ValueError(f"Expected 1D feature vector, got {arr.ndim}D.")

    length = int(arr.shape[0])
    if length == RAW_FEATURE_COUNT:
        return preprocess_sample(arr)
    if length == EXPECTED_FEATURE_COUNT:
        validate_finite(arr, name="preprocessed features")
        has_any_hand = bool((arr[-3] > 0.0) or (arr[-2] > 0.0))
        return arr, has_any_hand

    raise ValueError(
        f"Expected raw ({RAW_FEATURE_COUNT}) or preprocessed "
        f"({EXPECTED_FEATURE_COUNT}) features, got {length}."
    )


@dataclass
class Result:
    label: str | None        # smoothed prediction, None if nothing confident
    confidence: float        # mean confidence of the smoothed label
    raw_label: str | None    # this frame's prediction before smoothing
    raw_confidence: float
    num_hands: int
    frame: np.ndarray | None = None  # annotated BGR frame (mirrored)

    @property
    def display_label(self) -> str:
        """Human-readable label for UI display ('Unknown' when label is None)."""
        return self.label if self.label is not None else "Unknown"


class SignPredictor:
    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        threshold: float = 0.40,
        history: int = 10,
        max_misses: int = 15,
        metadata_path: Path | None = None,
    ):
        self.model, self.metadata = load_and_validate_artifacts(
            model_path, metadata_path
        )
        self.classes = self.model.classes_
        self.threshold = threshold
        self.max_misses = max_misses
        self.history: deque[tuple[str, float]] = deque(maxlen=history)
        self._misses = 0
        self._hands = None
        self._pose = None
        self._mp = None

    # ---- classification + smoothing (no MediaPipe needed) -----------------
    def update(self, row: Sequence[float] | np.ndarray, num_hands: int) -> Result:
        if num_hands <= 0:
            self.history.clear()
            self._misses = 0
            return Result(None, 0.0, None, 0.0, 0)

        try:
            features_1d, has_any_hand = prepare_model_input(row)
        except ValueError:
            self.history.clear()
            self._misses = 0
            return Result(None, 0.0, None, 0.0, 0)

        if not has_any_hand:
            self.history.clear()
            self._misses = 0
            return Result(None, 0.0, None, 0.0, 0)

        X = features_1d.reshape(1, EXPECTED_FEATURE_COUNT)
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
    def _init_mediapipe(self) -> None:
        import mediapipe as mp  # needs a version that still ships mp.solutions

        self._mp = mp
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )

    def process(self, frame_bgr: np.ndarray, draw: bool = True) -> Result:
        if self._hands is None:
            self._init_mediapipe()
        mp = self._mp

        # The training data was collected on a mirrored frame, so mirror here too.
        frame = cv2.flip(frame_bgr, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hand_result = self._hands.process(rgb)
        pose_result = self._pose.process(rgb)

        try:
            row, num_hands = extract_features(hand_result, pose_result)
        except ValueError:
            self.history.clear()
            self._misses = 0
            result = Result(None, 0.0, None, 0.0, 0)
        else:
            result = self.update(row, num_hands)

        if draw:
            if hand_result.multi_hand_landmarks:
                for h in hand_result.multi_hand_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame, h, mp.solutions.hands.HAND_CONNECTIONS
                    )
            if pose_result.pose_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, pose_result.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS
                )
        result.frame = frame
        return result

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._pose.close()
            self._hands = self._pose = None
