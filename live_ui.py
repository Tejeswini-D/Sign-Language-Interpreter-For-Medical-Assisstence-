"""OpenCV desktop UI for MediSign using the shared SignPredictor."""
from __future__ import annotations

import cv2
import numpy as np

from predictor import Result, SignPredictor


def draw_ui_overlay(frame: np.ndarray, result: Result) -> np.ndarray:
    """Render hand count, detected sign (or Unknown), and confidence onto a frame."""
    h, w, _ = frame.shape

    # Top black bar
    cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), -1)

    # Bottom black bar
    cv2.rectangle(frame, (0, h - 100), (w, h), (0, 0, 0), -1)

    # App title
    cv2.putText(
        frame,
        "Medical Sign Interpreter",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
    )

    # Hand detection count
    hand_color = (0, 255, 255) if result.num_hands > 0 else (0, 0, 255)
    cv2.putText(
        frame,
        f"Hands detected: {result.num_hands}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        hand_color,
        2,
    )

    # Prediction at bottom ('UNKNOWN' when uncertain or no valid hands)
    cv2.putText(
        frame,
        f"Detected Sign: {result.display_label.upper()}",
        (20, h - 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        3,
    )

    # Smoothed confidence
    cv2.putText(
        frame,
        f"Confidence: {result.confidence:.2f}",
        (20, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    return frame


def main() -> None:
    """Run the real-time OpenCV webcam sign interpreter."""
    predictor = SignPredictor()
    cap = None

    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Failed to open webcam (VideoCapture(0)).")

        print("Medical Sign Interpreter started. Press Q to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            result = predictor.process(frame, draw=True)
            base_frame = result.frame if result.frame is not None else frame.copy()
            annotated = draw_ui_overlay(base_frame, result)

            cv2.imshow("Medical Sign Interpreter", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if cap is not None:
            cap.release()
        predictor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
