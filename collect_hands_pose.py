import cv2
import mediapipe as mp
import pandas as pd
import os

# -------- SETTINGS --------
label = "help"   # change this later to breathe, pain, etc.
csv_file = "sign_data_hands_pose.csv"
# --------------------------

# Initialize MediaPipe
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

# Create CSV columns
columns = []

# Hand landmarks (2 hands max)
for hand_num in range(2):
    for i in range(21):
        columns.extend([
            f"h{hand_num+1}_x{i}",
            f"h{hand_num+1}_y{i}",
            f"h{hand_num+1}_z{i}"
        ])

# Pose landmarks (33 body points)
for i in range(33):
    columns.extend([
        f"p_x{i}",
        f"p_y{i}",
        f"p_z{i}"
    ])

columns.append("label")

# Create CSV if it doesn't exist
if not os.path.exists(csv_file):
    pd.DataFrame(columns=columns).to_csv(csv_file, index=False)

# Start webcam
cap = cv2.VideoCapture(0)

print(f"Collecting data for label: {label}")
print("Press Spacebar to save a sample")
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process hands and pose
    hand_result = hands.process(frame_rgb)
    pose_result = pose.process(frame_rgb)

    row = []

    # ---------------- HANDS ----------------
    if hand_result.multi_hand_landmarks:
        num_hands = len(hand_result.multi_hand_landmarks)

        cv2.putText(frame, f"Hands detected: {num_hands}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        for hand_landmarks in hand_result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Extract up to 2 hands
        for hand_landmarks in hand_result.multi_hand_landmarks[:2]:
            for lm in hand_landmarks.landmark:
                row.extend([lm.x, lm.y, lm.z])

    else:
        cv2.putText(frame, "Hands detected: 0", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # Pad hands to always 126 values
    while len(row) < 126:
        row.append(0)

    # ---------------- POSE ----------------
    if pose_result.pose_landmarks:
        mp_draw.draw_landmarks(frame, pose_result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        for lm in pose_result.pose_landmarks.landmark:
            row.extend([lm.x, lm.y, lm.z])
    else:
        # If pose not detected, fill with zeros
        row.extend([0] * 99)

    # ---------------- UI ----------------
    cv2.putText(frame, f"Label: {label}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "Press S to save", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, "Press Q to quit", (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Step 3 - Collect Hands + Pose", frame)

    key = cv2.waitKey(1) & 0xFF

    # Save sample
    if key == 32 and len(row) == 225:
        row.append(label)
        df = pd.DataFrame([row], columns=columns)
        df.to_csv(csv_file, mode='a', header=False, index=False)
        print(f"Saved sample for '{label}'")

    elif key == ord('q'):
        break

cap.release()
hands.close()
pose.close()
cv2.destroyAllWindows()