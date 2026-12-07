# Sign Language Interpreter for Medical Assistance

A real-time sign language interpreter that helps patients communicate basic medical needs to hospital staff. It reads hand and body landmarks from a webcam, classifies the sign with a machine-learning model, and shows the recognized word on screen.
**It recognizes a small vocabulary of **static** signs. It is a communication aid, **not** a replacement for a qualified sign language interpreter.**

## Features

- Real-time recognition from a standard webcam, with no special hardware
- Uses [MediaPipe](https://developers.google.com/mediapipe) hand and pose landmarks (225 features per sample) instead of raw pixels
- Random Forest classifier (scikit-learn) trained on your own recorded data
- Prediction smoothing (majority vote over recent frames) and a confidence threshold to reduce flicker and false detections
- Tools to record your own samples and retrain the model
- Optional Streamlit web interface with a confirm-before-use message builder and text-to-speech

## Supported signs

| Sign | Samples |
|---|---|
| help | 200 |
| pain | 170 |
| no | 142 |
| water | 128 |
| yes | 63 |
| breathe | 50 |
| doctor | 45 |
| **Total** | **798** |

## How it works

```
Webcam frame
   │  (mirrored)
   ▼
MediaPipe Hands + Pose ──► 225 features: 2 hands × 21 points × (x,y,z)
                                        + 33 pose points × (x,y,z)
   │
   ▼
Random Forest (200 trees) ──► sign + confidence
   │
   ▼
Confidence threshold + majority vote over the last 10 frames ──► displayed sign
```

Missing hands or pose are filled with zeros so the feature vector is always 225 values long.

### Installation

```bash
git clone https://github.com/Tejeswini-D/Sign-Language-Interpreter-For-Medical-Assisstence-.git
cd Sign-Language-Interpreter-For-Medical-Assisstence-

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> **Version notes**
> - The saved model was trained with **scikit-learn 1.7.2**. Other versions may load it with warnings or fail, so keep the pinned version or retrain with `train_model.py`.
> - The scripts use MediaPipe's legacy `mp.solutions` API. Newer MediaPipe releases removed it, so use a version that still includes it (`0.10.14`).

## Usage

### 1. Run the interpreter (OpenCV window)

```bash
python live_ui.py
```

Show a sign to the camera. The detected word and confidence appear at the bottom of the window. Press **Q** to quit.

### 2. Run the web UI

```bash
streamlit run app.py
```

Click **START** and allow camera access. The page shows the live camera view with landmarks, the detected sign with a confidence bar, and a message builder: confirm a sign to add it to the message, then undo, clear, or read it aloud.

### 3. Record your own data

1. Open `collect_hands_pose.py` and set the `label` variable at the top (for example `label = "pain"`).
2. Run it:
   ```bash
   python collect_hands_pose.py
   ```
3. Hold the sign in view and press **Space** to save a sample. Press **Q** to quit.
4. Repeat for each sign, changing `label` each time. Samples are appended to `sign_data_hands_pose.csv`.

For better results, record each sign with varied hand positions, distances from the camera, lighting, and (ideally) several different people.

### 4. Retrain the model

```bash
python train_model.py
```

This reads `sign_data_hands_pose.csv`, trains a 200-tree Random Forest, and overwrites `asl_model_hands_pose.pkl`.

## Limitations

- **Static signs only.** Each prediction comes from a single frame, so signs that involve motion are reduced to one pose. Signs such as *help*, *water* and *yes* are the most likely to be confused.
- **Limited data.** The dataset comes from a small number of recording sessions, and the model has not been validated on new signers.
- **Optimistic accuracy on the training set.** A random train/test split scores about 99%, but consecutive frames are nearly identical, so this overstates real performance. When the last 25% of each sign's recordings were held out as a new session, accuracy fell to roughly 57%.
- **Sensitive to position.** Features are raw screen coordinates, so moving closer, farther or sideways changes the input.
- **Small vocabulary** of 7 signs.
- **Not for critical decisions.** Always confirm the recognized sign with the patient. Do not rely on this tool in emergencies or for medical decisions.

## Tech stack
Python · OpenCV · MediaPipe · scikit-learn · pandas · NumPy · Streamlit

## Author

Maintained by [@Tejeswini-D](https://github.com/Tejeswini-D).
