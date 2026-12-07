"""Shared MediaPipe landmark extraction and feature preprocessing for MediSign.

Preserves the 225-feature raw CSV schema while providing deterministic hand
ordering, wrist-relative and scale-invariant hand normalization, configurable
upper-body pose selection, shoulder-relative pose normalization, explicit
presence indicators, and strict dimension/finiteness validation.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

FEATURE_SCHEMA_VERSION = "2.0.0"

NUM_HAND_LANDMARKS = 21
NUM_POSE_LANDMARKS = 33
COORDS_PER_LANDMARK = 3

HAND_FEATURE_COUNT = NUM_HAND_LANDMARKS * COORDS_PER_LANDMARK          # 63
HANDS_RAW_FEATURE_COUNT = 2 * HAND_FEATURE_COUNT                       # 126
POSE_RAW_FEATURE_COUNT = NUM_POSE_LANDMARKS * COORDS_PER_LANDMARK      # 99
RAW_FEATURE_COUNT = HANDS_RAW_FEATURE_COUNT + POSE_RAW_FEATURE_COUNT   # 225

LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12
HAND_WRIST_IDX = 0
HAND_MIDDLE_MCP_IDX = 9

MIN_HAND_SCALE = 1e-4
MIN_SHOULDER_WIDTH = 0.02

POSE_OPTIONS: dict[str, tuple[int, ...]] = {
    "option_a": tuple(range(23)),
    "upper_body": tuple(range(23)),
    "option_b": (0, 11, 12, 13, 14, 15, 16),
    "torso_arms": (0, 11, 12, 13, 14, 15, 16),
}
DEFAULT_POSE_OPTION = "option_b"

RAW_FEATURE_COLUMNS: list[str] = (
    [
        f"h{h + 1}_{axis}{idx}"
        for h in range(2)
        for idx in range(NUM_HAND_LANDMARKS)
        for axis in ("x", "y", "z")
    ]
    + [
        f"p_{axis}{idx}"
        for idx in range(NUM_POSE_LANDMARKS)
        for axis in ("x", "y", "z")
    ]
)
assert len(RAW_FEATURE_COLUMNS) == RAW_FEATURE_COUNT

PRESENCE_FEATURE_NAMES: tuple[str, ...] = ("has_h1", "has_h2", "has_pose")


def resolve_pose_indices(
    pose_option: str | Sequence[int] = DEFAULT_POSE_OPTION,
) -> tuple[int, ...]:
    """Resolve a named pose option or explicit index list to validated pose indices."""
    if isinstance(pose_option, str):
        key = pose_option.strip().lower()
        if key not in POSE_OPTIONS:
            valid = ", ".join(sorted(POSE_OPTIONS))
            raise ValueError(f"Unknown pose_option {pose_option!r}. Choose from: {valid}")
        return POSE_OPTIONS[key]

    indices = tuple(int(i) for i in pose_option)
    if not indices:
        raise ValueError("pose_option sequence must not be empty.")
    if len(set(indices)) != len(indices):
        raise ValueError("pose_option indices must be unique.")
    for idx in indices:
        if idx < 0 or idx >= NUM_POSE_LANDMARKS:
            raise ValueError(
                f"Pose landmark index {idx} out of range [0, {NUM_POSE_LANDMARKS - 1}]."
            )
    return indices


def get_model_feature_names(
    pose_option: str | Sequence[int] = DEFAULT_POSE_OPTION,
) -> list[str]:
    """Return ordered feature names produced by preprocessing for the given pose option."""
    pose_indices = resolve_pose_indices(pose_option)
    hand_names = [
        f"h{h + 1}_{axis}{idx}"
        for h in range(2)
        for idx in range(NUM_HAND_LANDMARKS)
        for axis in ("x", "y", "z")
    ]
    pose_names = [
        f"p_{axis}{idx}"
        for idx in pose_indices
        for axis in ("x", "y", "z")
    ]
    return hand_names + pose_names + list(PRESENCE_FEATURE_NAMES)


POSE_INDICES: tuple[int, ...] = resolve_pose_indices(DEFAULT_POSE_OPTION)
MODEL_FEATURE_NAMES: list[str] = get_model_feature_names(DEFAULT_POSE_OPTION)


def validate_finite(array: np.ndarray, name: str = "array") -> np.ndarray:
    """Ensure every value in a NumPy array is finite (not NaN or Inf)."""
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite (NaN or Inf) values.")
    return array


def validate_raw_features(
    raw: Sequence[float] | np.ndarray | pd.DataFrame,
) -> np.ndarray:
    """Validate raw 225-feature input and return a finite 2D float32 array of shape (N, 225)."""
    if isinstance(raw, pd.DataFrame):
        missing_cols = [col for col in RAW_FEATURE_COLUMNS if col not in raw.columns]
        if missing_cols:
            raise ValueError(
                f"Input DataFrame is missing required raw columns: {missing_cols[:5]} "
                f"(total missing: {len(missing_cols)})."
            )
        arr = raw[RAW_FEATURE_COLUMNS].to_numpy(dtype=np.float32, copy=True)
    else:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D raw feature array, got {arr.ndim}D.")

    if arr.shape[1] != RAW_FEATURE_COUNT:
        raise ValueError(
            f"Expected {RAW_FEATURE_COUNT} raw features, got {arr.shape[1]}."
        )
    return validate_finite(arr, name="raw features")


def extract_raw_landmarks(hand_result: Any, pose_result: Any) -> tuple[list[float], int]:
    """Extract the 225-value raw landmark vector from MediaPipe Hands and Pose results.

    Single detected hands always occupy slot ``h1``. When two hands are detected,
    they are ordered horizontally by wrist x-coordinate (``h1_x0 <= h2_x0``).
    Missing hand slots and missing pose landmarks are zero-padded.
    """
    hands_list: list[list[float]] = []
    raw_hands = getattr(hand_result, "multi_hand_landmarks", None) or []
    for hand in raw_hands[:2]:
        coords: list[float] = []
        for lm in hand.landmark:
            coords.extend([float(lm.x), float(lm.y), float(lm.z)])
        if len(coords) != HAND_FEATURE_COUNT:
            raise ValueError(
                f"Expected {HAND_FEATURE_COUNT} values per hand, got {len(coords)}."
            )
        hands_list.append(coords)

    num_hands = len(hands_list)
    if num_hands == 2 and hands_list[0][0] > hands_list[1][0]:
        hands_list[0], hands_list[1] = hands_list[1], hands_list[0]

    row: list[float] = []
    for coords in hands_list:
        row.extend(coords)
    if len(row) < HANDS_RAW_FEATURE_COUNT:
        row.extend([0.0] * (HANDS_RAW_FEATURE_COUNT - len(row)))

    pose_landmarks = getattr(pose_result, "pose_landmarks", None)
    if pose_landmarks is not None:
        pose_coords: list[float] = []
        for lm in pose_landmarks.landmark:
            pose_coords.extend([float(lm.x), float(lm.y), float(lm.z)])
        if len(pose_coords) != POSE_RAW_FEATURE_COUNT:
            raise ValueError(
                f"Expected {POSE_RAW_FEATURE_COUNT} pose values, got {len(pose_coords)}."
            )
        row.extend(pose_coords)
    else:
        row.extend([0.0] * POSE_RAW_FEATURE_COUNT)

    arr = validate_finite(np.asarray(row, dtype=np.float32), name="extracted landmarks")
    if arr.shape[0] != RAW_FEATURE_COUNT:
        raise ValueError(
            f"Expected {RAW_FEATURE_COUNT} raw features, got {arr.shape[0]}."
        )
    return row, num_hands


def canonicalize_hand_order(raw_batch: np.ndarray) -> np.ndarray:
    """Enforce consistent hand slot ordering across historical CSV and live batches.

    A single present hand is always placed in ``h1``. When both hands are present,
    slots are ordered so ``h1_x0 <= h2_x0``.
    """
    arr = np.array(raw_batch, dtype=np.float32, copy=True)
    h1 = arr[:, :HAND_FEATURE_COUNT]
    h2 = arr[:, HAND_FEATURE_COUNT:HANDS_RAW_FEATURE_COUNT]

    h1_present = np.any(h1 != 0.0, axis=1)
    h2_present = np.any(h2 != 0.0, axis=1)

    only_h2 = (~h1_present) & h2_present
    if np.any(only_h2):
        arr[only_h2, :HAND_FEATURE_COUNT] = h2[only_h2]
        arr[only_h2, HAND_FEATURE_COUNT:HANDS_RAW_FEATURE_COUNT] = 0.0
        h1 = arr[:, :HAND_FEATURE_COUNT]
        h2 = arr[:, HAND_FEATURE_COUNT:HANDS_RAW_FEATURE_COUNT]
        h1_present = np.any(h1 != 0.0, axis=1)
        h2_present = np.any(h2 != 0.0, axis=1)

    both_present = h1_present & h2_present
    swap_mask = both_present & (h1[:, 0] > h2[:, 0])
    if np.any(swap_mask):
        h1_copy = h1[swap_mask].copy()
        arr[swap_mask, :HAND_FEATURE_COUNT] = h2[swap_mask]
        arr[swap_mask, HAND_FEATURE_COUNT:HANDS_RAW_FEATURE_COUNT] = h1_copy

    return arr


def _normalize_hand_block(hand_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply wrist-relative and palm-scale normalization to a (N, 63) hand block."""
    n_samples = hand_flat.shape[0]
    present = np.any(hand_flat != 0.0, axis=1)
    out = np.zeros((n_samples, HAND_FEATURE_COUNT), dtype=np.float32)
    valid = np.zeros(n_samples, dtype=np.float32)

    if not np.any(present):
        return out, valid

    pts = hand_flat[present].reshape(-1, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)
    wrist = pts[:, HAND_WRIST_IDX : HAND_WRIST_IDX + 1, :]
    centered = pts - wrist

    scales = np.linalg.norm(centered[:, HAND_MIDDLE_MCP_IDX, :], axis=1)
    scale_ok = scales >= MIN_HAND_SCALE

    normalized = np.zeros_like(centered, dtype=np.float32)
    if np.any(scale_ok):
        normalized[scale_ok] = centered[scale_ok] / scales[scale_ok, None, None]

    out[present] = normalized.reshape(-1, HAND_FEATURE_COUNT)
    valid[present] = scale_ok.astype(np.float32)
    return out, valid


def _normalize_pose_block(
    pose_flat: np.ndarray,
    pose_indices: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Select pose landmarks and normalize relative to shoulder midpoint and width."""
    n_samples = pose_flat.shape[0]
    n_pose_features = len(pose_indices) * COORDS_PER_LANDMARK
    out = np.zeros((n_samples, n_pose_features), dtype=np.float32)
    valid = np.zeros(n_samples, dtype=np.float32)

    pose_pts = pose_flat.reshape(n_samples, NUM_POSE_LANDMARKS, COORDS_PER_LANDMARK)
    left_sh = pose_pts[:, LEFT_SHOULDER_IDX, :]
    right_sh = pose_pts[:, RIGHT_SHOULDER_IDX, :]

    left_ok = np.any(left_sh != 0.0, axis=1)
    right_ok = np.any(right_sh != 0.0, axis=1)
    shoulder_width = np.hypot(
        left_sh[:, 0] - right_sh[:, 0],
        left_sh[:, 1] - right_sh[:, 1],
    )
    pose_ok = left_ok & right_ok & (shoulder_width >= MIN_SHOULDER_WIDTH)

    if np.any(pose_ok):
        midpoint = 0.5 * (left_sh[pose_ok] + right_sh[pose_ok])
        selected = pose_pts[pose_ok][:, pose_indices, :]
        normalized = (selected - midpoint[:, None, :]) / shoulder_width[pose_ok, None, None]
        out[pose_ok] = normalized.reshape(-1, n_pose_features)
        valid[pose_ok] = 1.0

    return out, valid


def preprocess_batch(
    raw: Sequence[float] | np.ndarray | pd.DataFrame,
    pose_option: str | Sequence[int] = DEFAULT_POSE_OPTION,
) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess raw 225-feature rows into normalized model features.

    Returns ``(features, has_any_hand)`` where ``features`` has shape
    ``(N, len(get_model_feature_names(pose_option)))`` and ``has_any_hand`` is a
    boolean mask of shape ``(N,)`` indicating rows with at least one valid hand.
    """
    pose_indices = resolve_pose_indices(pose_option)
    expected_names = get_model_feature_names(pose_indices)

    raw_arr = validate_raw_features(raw)
    ordered = canonicalize_hand_order(raw_arr)

    h1_norm, has_h1 = _normalize_hand_block(ordered[:, :HAND_FEATURE_COUNT])
    h2_norm, has_h2 = _normalize_hand_block(
        ordered[:, HAND_FEATURE_COUNT:HANDS_RAW_FEATURE_COUNT]
    )
    pose_norm, has_pose = _normalize_pose_block(
        ordered[:, HANDS_RAW_FEATURE_COUNT:], pose_indices
    )

    presence = np.column_stack([has_h1, has_h2, has_pose]).astype(np.float32)
    features = np.hstack([h1_norm, h2_norm, pose_norm, presence]).astype(np.float32)

    if features.shape[1] != len(expected_names):
        raise AssertionError(
            f"Preprocessed feature width {features.shape[1]} does not match "
            f"expected {len(expected_names)}."
        )
    validate_finite(features, name="preprocessed features")

    has_any_hand = (has_h1 > 0.0) | (has_h2 > 0.0)
    return features, has_any_hand


def preprocess_sample(
    raw_row: Sequence[float] | np.ndarray,
    pose_option: str | Sequence[int] = DEFAULT_POSE_OPTION,
) -> tuple[np.ndarray, bool]:
    """Preprocess a single 225-feature sample into a 1D feature vector and hand flag."""
    arr = np.asarray(raw_row, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D raw sample of length {RAW_FEATURE_COUNT}, got {arr.ndim}D.")
    features_2d, has_any_hand = preprocess_batch(arr, pose_option=pose_option)
    return features_2d[0], bool(has_any_hand[0])


def extract_and_preprocess(
    hand_result: Any,
    pose_result: Any,
    pose_option: str | Sequence[int] = DEFAULT_POSE_OPTION,
) -> tuple[np.ndarray, int]:
    """Run raw landmark extraction followed by normalization for live inference."""
    raw_row, _ = extract_raw_landmarks(hand_result, pose_result)
    features, _ = preprocess_sample(raw_row, pose_option=pose_option)
    valid_hands = int(features[-3] > 0.0) + int(features[-2] > 0.0)
    return features, valid_hands
