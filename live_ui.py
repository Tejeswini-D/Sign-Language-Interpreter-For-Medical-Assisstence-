import cv2
import mediapipe as mp
import pandas as pd
import joblib
import numpy as np
from collections import deque, Counter

# ---------------- LOAD MODEL ----------------
model = joblib.load("asl_model_hands_pose.pkl")
labels = model.classes_

# ---------------- MEDIAPIPE SETUP ----------------
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# ---------------- FEATURE COLUMNS ----------------
columns = []

# Hand landmarks (2 hands = 126 values)
for hand_num in range(2):
    for i in range(21):
        columns.extend([
            f"h{hand_num+1}_x{i}",
            f"h{hand_num+1}_y{i}",
            f"h{hand_num+1}_z{i}"
        ])

# Pose landmarks (33 body points = 99 values)
for i in range(33):
    columns.extend([
        f"p_x{i}",
        f"p_y{i}",
        f"p_z{i}"
    ])

# ---------------- SMOOTHING ----------------
prediction_history = deque(maxlen=10)

print("Medical Sign Interpreter started. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    hand_result = hands.process(frame_rgb)
    pose_result = pose.process(frame_rgb)

    row = []
    prediction = ""
    confidence = 0

    # ---------------- HANDS ----------------
    if hand_result.multi_hand_landmarks:
        num_hands = len(hand_result.multi_hand_landmarks)

        # Draw hand landmarks
        for hand_landmarks in hand_result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Extract up to 2 hands
        for hand_landmarks in hand_result.multi_hand_landmarks[:2]:
            for lm in hand_landmarks.landmark:
                row.extend([lm.x, lm.y, lm.z])

        # Show hand count
        cv2.putText(frame, f"Hands detected: {num_hands}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    else:
        cv2.putText(frame, "Hands detected: 0", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Pad hands to always 126 values
    while len(row) < 126:
        row.append(0)

    # ---------------- POSE ----------------
    if pose_result.pose_landmarks:
        mp_draw.draw_landmarks(frame, pose_result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        for lm in pose_result.pose_landmarks.landmark:
            row.extend([lm.x, lm.y, lm.z])
    else:
        row.extend([0] * 99)

    # ---------------- PREDICTION ----------------
    if len(row) == 225:
        X = pd.DataFrame([row], columns=columns)
        probs = model.predict_proba(X)[0]

        raw_pred = labels[np.argmax(probs)]
        confidence = np.max(probs)

        # Only keep confident predictions
        if confidence > 0.40:
            prediction_history.append(raw_pred)

        if prediction_history:
            prediction = Counter(prediction_history).most_common(1)[0][0]

    # ---------------- UI ----------------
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
        2
    )

    # Prediction at bottom
    cv2.putText(
        frame,
        f"Detected Sign: {prediction.upper()}",
        (20, h - 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        3
    )

    # Confidence
    cv2.putText(
        frame,
        f"Confidence: {confidence:.2f}",
        (20, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow("Medical Sign Interpreter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
hands.close()
pose.close()
cv2.destroyAllWindows()