"""Medical Sign Interpreter - Streamlit UI.

Run with:  streamlit run app.py
"""
import threading
import time

import av
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

from predictor import SignPredictor, get_classes

st.set_page_config(page_title="Medical Sign Interpreter", page_icon="🩺", layout="wide")

RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


class SignProcessor(VideoProcessorBase):
    """Runs on the video thread: mirrors the frame, predicts, draws landmarks."""

    def __init__(self):
        self.predictor = SignPredictor()
        self.lock = threading.Lock()
        self.latest = None

    @property
    def threshold(self):
        return self.predictor.threshold

    @threshold.setter
    def threshold(self, value):
        self.predictor.threshold = value

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        result = self.predictor.process(img)
        with self.lock:
            self.latest = result
        return av.VideoFrame.from_ndarray(result.frame, format="bgr24")


# ---------------- session state ----------------
st.session_state.setdefault("message", [])   # confirmed signs
st.session_state.setdefault("current", None)  # sign currently shown on screen


def add_current():
    if st.session_state.current:
        st.session_state.message.append(st.session_state.current)


def clear_message():
    st.session_state.message = []


def undo_last():
    if st.session_state.message:
        st.session_state.message.pop()


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Confidence threshold", 0.20, 0.95, 0.40, 0.05,
                          help="Predictions below this are ignored.")
    st.header("Supported signs")
    for s in get_classes():
        st.markdown(f"- {s.capitalize()}")
    st.caption("Static signs only. Always confirm the sign before acting on it; "
               "this tool does not replace a qualified interpreter.")

# ---------------- main layout ----------------
st.title("🩺 Medical Sign Interpreter")
left, right = st.columns([3, 2])

with left:
    ctx = webrtc_streamer(
        key="sign-interpreter",
        video_processor_factory=SignProcessor,
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints={"video": {"width": 640}, "audio": False},
        async_processing=True,
    )

with right:
    st.subheader("Detected sign")
    sign_ph = st.empty()
    conf_ph = st.empty()
    status_ph = st.empty()

    st.button("✅ Confirm & add to message", on_click=add_current,
              use_container_width=True)

    st.subheader("Message")
    message_ph = st.empty()
    c1, c2, c3 = st.columns(3)
    c1.button("↩️ Undo", on_click=undo_last, use_container_width=True)
    c2.button("🗑️ Clear", on_click=clear_message, use_container_width=True)
    speak = c3.button("🔊 Speak", use_container_width=True)


def render_message():
    msg = st.session_state.message
    message_ph.info(" ".join(w.upper() for w in msg) if msg else "No signs confirmed yet.")


render_message()

if speak and st.session_state.message:
    text = " ".join(st.session_state.message).replace("'", "")
    components.html(
        f"<script>var u=new SpeechSynthesisUtterance('{text}');"
        "window.speechSynthesis.speak(u);</script>",
        height=0,
    )

# ---------------- live update loop ----------------
if not ctx.state.playing:
    sign_ph.markdown("### —")
    status_ph.caption("Press **START** and allow camera access.")
else:
    while ctx.state.playing:
        proc = ctx.video_processor
        if proc is not None:
            proc.threshold = threshold
            with proc.lock:
                res = proc.latest
            if res is None:
                status_ph.caption("Starting camera…")
            elif res.num_hands == 0:
                st.session_state.current = None
                sign_ph.markdown("### —")
                conf_ph.progress(0.0)
                status_ph.caption("No hands detected.")
            elif res.label is None:
                st.session_state.current = None
                sign_ph.markdown("### …")
                conf_ph.progress(0.0)
                status_ph.caption("Hand detected, but not confident enough.")
            else:
                st.session_state.current = res.label
                sign_ph.markdown(f"## {res.label.upper()}")
                conf_ph.progress(min(res.confidence, 1.0),
                                 text=f"Confidence: {res.confidence:.0%}")
                status_ph.caption(f"{res.num_hands} hand(s) detected.")
        time.sleep(0.15)
