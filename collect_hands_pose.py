"""Webcam landmark collection script for MediSign."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import pandas as pd

from features import RAW_FEATURE_COLUMNS, RAW_FEATURE_COUNT, extract_raw_landmarks

# -------- SETTINGS --------
label = "help"   # change this later to breathe, pain, etc.
csv_file = Path(__file__).resolve().parent / "sign_data_hands_pose.csv"
# --------------------------

CSV_COLUMNS: list[str] = RAW_FEATURE_COLUMNS + ["label"]


def ensure_csv_exists(csv_path: Path = csv_file) -> None:
    """Create the landmark CSV with header columns if it does not exist."""
    if not csv_path.exists():
        pd.DataFrame(columns=CSV_COLUMNS).to_csv(csv_path, index=False)


def build_sample_row(
    hand_result: Any,
    pose_result: Any,
    sample_label: str,
) -> tuple[list[float | str] | None, int]:
    """Extract a 225-feature raw row plus label, or None when no hands are detected."""
    raw_row, num_hands = extract_raw_landmarks(hand_result, pose_result)
    if num_hands == 0 or len(raw_row) != RAW_FEATURE_COUNT:
        return None, 0
    return [*raw_row, sample_label], num_hands


def save_sample(sample_row: list[float | str], csv_path: Path = csv_file) -> None:
    """Append a single validated sample row to the landmark CSV."""
    if len(sample_row) != len(CSV_COLUMNS):
        raise ValueError(
            f"Expected {len(CSV_COLUMNS)} CSV columns, got {len(sample_row)}."
        )
    ensure_csv_exists(csv_path)
    df = pd.DataFrame([sample_row], columns=CSV_COLUMNS)
    df.to_csv(csv_path, mode="a", header=False, index=False)


def main(sample_label: str = label, csv_path: Path = csv_file) -> None:
    """Run the webcam landmark collection loop."""
    ensure_csv_exists(csv_path)

    mp_hands = mp.solutions.hands
    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    pose = mp_pose.Pose(
        static_image_mode=False,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    cap = cv2.VideoCapture(0)
    print(f"Collecting data for label: {sample_label}")
    print("Press Spacebar to save a sample")
    print("Press Q to quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            hand_result = hands.process(frame_rgb)
            pose_result = pose.process(frame_rgb)

            sample_row, num_hands = build_sample_row(
                hand_result, pose_result, sample_label
            )

            if num_hands > 0 and hand_result.multi_hand_landmarks:
                cv2.putText(
                    frame,
                    f"Hands detected: {num_hands}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                )
                for hand_landmarks in hand_result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )
            else:
                cv2.putText(
                    frame,
                    "Hands detected: 0",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            if pose_result.pose_landmarks:
                mp_draw.draw_landmarks(
                    frame, pose_result.pose_landmarks, mp_pose.POSE_CONNECTIONS
                )

            cv2.putText(
                frame,
                f"Label: {sample_label}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                "Press Spacebar to save",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                "Press Q to quit",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Step 3 - Collect Hands + Pose", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 32:
                if sample_row is not None:
                    save_sample(sample_row, csv_path)
                    print(f"Saved sample for '{sample_label}'")
                else:
                    print("Skipped save: no hands detected")
            elif key == ord("q"):
                break
    finally:
        cap.release()
        hands.close()
        pose.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
