import cv2
import mediapipe as mp
import pandas as pd
import os

# -------- SETTINGS --------
label = "pain"   # change this later to no, help, water, etc.
csv_file = "sign_data.csv"
# --------------------------

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils

# Create CSV columns
columns = []
for hand_num in range(2):   # support up to 2 hands
    for i in range(21):
        columns.extend([
            f"h{hand_num+1}_x{i}",
            f"h{hand_num+1}_y{i}",
            f"h{hand_num+1}_z{i}"
        ])
columns.append("label")

# Create CSV if it doesn't exist
if not os.path.exists(csv_file):
    pd.DataFrame(columns=columns).to_csv(csv_file, index=False)

# Start webcam
cap = cv2.VideoCapture(0)

print(f"Collecting data for label: {label}")
print("Press S to save a sample")
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    row = []

    if result.multi_hand_landmarks:
        # Draw landmarks
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Extract up to 2 hands
        for hand_landmarks in result.multi_hand_landmarks[:2]:
            for lm in hand_landmarks.landmark:
                row.extend([lm.x, lm.y, lm.z])

        # Pad with zeros if only 1 hand detected
        while len(row) < 126:
            row.append(0)

    # Show instructions
    cv2.putText(frame, f"Label: {label}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "Press S to save", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, "Press Q to quit", (20, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Step 2 - Collect Data", frame)

    key = cv2.waitKey(1) & 0xFF

    # Save sample
    if key == ord('s') and len(row) == 126:
        row.append(label)
        df = pd.DataFrame([row], columns=columns)
        df.to_csv(csv_file, mode='a', header=False, index=False)
        print(f"Saved sample for '{label}'")

    # Quit
    elif key == ord('q'):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()