"""Medical Sign Interpreter - Streamlit UI.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import json
import threading

import av
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

from predictor import Result, SignPredictor, get_classes

st.set_page_config(page_title="Medical Sign Interpreter", page_icon="🩺", layout="wide")

RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


class SignProcessor(VideoProcessorBase):
    """Runs on the video thread: mirrors the frame, predicts, draws landmarks."""

    def __init__(self) -> None:
        self.predictor = SignPredictor()
        self.lock = threading.Lock()
        self._threshold = self.predictor.threshold
        self.latest: Result | None = None

    @property
    def threshold(self) -> float:
        with self.lock:
            return self._threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        with self.lock:
            self._threshold = float(value)

    def get_latest(self) -> Result | None:
        with self.lock:
            return self.latest

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        with self.lock:
            self.predictor.threshold = self._threshold
        result = self.predictor.process(img)
        with self.lock:
            self.latest = result
        out_img = result.frame if result.frame is not None else img
        return av.VideoFrame.from_ndarray(out_img, format="bgr24")

    def on_ended(self) -> None:
        self.predictor.close()


# ---------------- session state ----------------
st.session_state.setdefault("message", [])   # confirmed signs
st.session_state.setdefault("current", None)  # sign currently shown on screen


def add_current() -> None:
    current = st.session_state.get("current")
    if current and current != "Unknown":
        st.session_state.message.append(current)


def clear_message() -> None:
    st.session_state.message = []


def undo_last() -> None:
    if st.session_state.message:
        st.session_state.message.pop()


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    threshold = st.slider(
        "Confidence threshold",
        0.20,
        0.95,
        0.40,
        0.05,
        help="Predictions below this are ignored.",
    )
    st.header("Supported signs")
    for s in get_classes():
        st.markdown(f"- {s.capitalize()}")
    st.caption(
        "Static signs only. Always confirm the sign before acting on it; "
        "this tool does not replace a qualified interpreter."
    )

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

    @st.fragment(run_every=0.2 if ctx.state.playing else None)
    def render_detected_sign() -> None:
        if not ctx.state.playing:
            st.session_state.current = None
            st.markdown("### —")
            st.caption("Press **START** and allow camera access.")
            return

        proc = ctx.video_processor
        if proc is None:
            st.session_state.current = None
            st.markdown("### —")
            st.caption("Starting camera…")
            return

        proc.threshold = threshold
        res = proc.get_latest()
        if res is None:
            st.session_state.current = None
            st.markdown("### —")
            st.caption("Starting camera…")
        elif res.num_hands == 0:
            st.session_state.current = None
            st.markdown(f"### {res.display_label}")
            st.progress(0.0)
            st.caption("No hands detected.")
        elif res.label is None:
            st.session_state.current = None
            st.markdown(f"### {res.display_label}")
            st.progress(0.0)
            st.caption("Hand detected, but not confident enough.")
        else:
            st.session_state.current = res.label
            st.markdown(f"## {res.label.upper()}")
            st.progress(
                min(res.confidence, 1.0),
                text=f"Confidence: {res.confidence:.0%}",
            )
            st.caption(f"{res.num_hands} hand(s) detected.")

    render_detected_sign()

    st.button(
        "✅ Confirm & add to message",
        on_click=add_current,
        use_container_width=True,
    )

    st.subheader("Message")
    msg = st.session_state.message
    st.info(" ".join(w.upper() for w in msg) if msg else "No signs confirmed yet.")
    c1, c2, c3 = st.columns(3)
    c1.button("↩️ Undo", on_click=undo_last, use_container_width=True)
    c2.button("🗑️ Clear", on_click=clear_message, use_container_width=True)
    speak = c3.button("🔊 Speak", use_container_width=True)

if speak and st.session_state.message:
    text_js = json.dumps(" ".join(st.session_state.message))
    components.html(
        f"<script>var u=new SpeechSynthesisUtterance({text_js});"
        "window.speechSynthesis.speak(u);</script>",
        height=0,
    )
