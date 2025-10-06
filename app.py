import os
import io
import time
import json
import wave
import traceback
from typing import Optional, Tuple, Dict, Any

import numpy as np
import streamlit as st

# Optional helpers
try:
    from langdetect import detect as lang_detect
    LANGDETECT_AVAILABLE = True
except Exception:
    LANGDETECT_AVAILABLE = False

# Backends
PIPER_OK = False
try:
    from piper.voice import PiperConfig, PiperVoice
    PIPER_OK = True
except Exception as e:
    PIPER_IMPORT_ERR = str(e)

# ONNXRuntime setup
try:
    import onnxruntime as ort
    ORT_VERSION = ort.__version__
    ORT_PROVIDERS = ort.get_available_providers()
except Exception as e:
    ORT_VERSION = "N/A"
    ORT_PROVIDERS = []
    ORT_ERR = e

st.set_page_config(page_title="Open TTS Studio", page_icon="🗣️", layout="centered")
st.title("🗣️ Open TTS Studio")
st.caption("Free, open-source text-to-speech using Piper (local models).")

# --------------------------------------------------------------------
# Voice registry
# --------------------------------------------------------------------
PIPER_VOICES = {
    "en_US-ljspeech": {
        "lang": "en-US",
        "gender": "Female",
        "model_path": "models/piper/en_US-ljspeech-medium.onnx",
        "config_path": "models/piper/en_US-ljspeech-medium.onnx.json",
        "sample_rate": 22050,
    },
    "en_US-norman": {
        "lang": "en-US",
        "gender": "Male",
        "model_path": "models/piper/en_US-norman-medium.onnx",
        "config_path": "models/piper/en_US-norman-medium.onnx.json",
        "sample_rate": 22050,
    },
}

# Sidebar
st.sidebar.header("Settings")
engine = st.sidebar.selectbox("Backend", ["Piper (CPU)"])
fmt = st.sidebar.selectbox("Output Format", ["mp3", "wav"], index=0)
sample_rate_ui = st.sidebar.selectbox("Sample rate", ["22050", "24000", "44100"], index=2)
debug_mode = st.sidebar.toggle("Show debug logs", True)
validate_btn = st.sidebar.button("Validate models")

# Main controls
col1, col2 = st.columns(2)
with col1:
    language = st.selectbox("Language", ["auto", "en-US"], index=0)
with col2:
    gender = st.selectbox("Gender", ["Auto", "Female", "Male"], index=0)
tone = st.selectbox("Tone", ["Neutral", "Professional", "Friendly", "Conversational", "Newscast"], index=1)
professionalism = st.slider("Professionalism", 0, 100, 80)
rate = st.slider("Rate (%)", 60, 140, 100)
pitch = st.slider("Pitch (semitones)", -6, 6, 0)
clarity = st.slider("Clarity", 0, 100, 70)

text = st.text_area("Enter text to synthesize", height=220)
preview_btn = st.button("Preview Voice")
synthesize_btn = st.button("Generate & Download")

# --------------------------------------------------------------------
# Utils
# --------------------------------------------------------------------
def dbg(msg):
    if debug_mode:
        st.write(f"DEBUG: {msg}")

def trace_err(prefix, exc):
    st.error(f"{prefix}: {exc}")
    if debug_mode:
        st.code("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)), language="text")

def onnx_file_summary(path: str):
    if not os.path.exists(path):
        return f"❌ Missing file: {path}"
    return f"✅ {path} ({os.path.getsize(path):,} bytes)"

def validate_piper_voice(v: Dict[str, Any]) -> Tuple[bool, str]:
    mp, jp = v["model_path"], v["config_path"]
    if not os.path.exists(mp) or not os.path.exists(jp):
        return False, "Missing model/config file"
    try:
        with open(jp, "r", encoding="utf-8") as f:
            json.load(f)
        return True, "ok"
    except Exception as e:
        return False, f"Invalid config JSON: {e}"

def build_piper_cpu_voice(model_path: str, config_path: str) -> PiperVoice:
    """Force PiperVoice to use CPUExecutionProvider"""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = PiperConfig.from_dict(json.load(f))
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return PiperVoice(config=cfg, session=session)

def _frame_to_bytes(frame) -> bytes:
    """Convert Piper frames to int16 bytes. Handles AudioChunk variants."""
    # Direct bytes-like
    if isinstance(frame, (bytes, bytearray, memoryview)):
        return bytes(frame)
    # Numpy
    if isinstance(frame, np.ndarray):
        return np.asarray(frame, dtype=np.int16).tobytes()
    # AudioChunk specific handling
    if hasattr(frame, 'audio_int16_bytes'):
        return frame.audio_int16_bytes
    elif hasattr(frame, 'audio_float_array'):
        return np.asarray(frame.audio_float_array * 32767, dtype=np.int16).tobytes()
    # Try attribute names that might contain raw PCM or int16 arrays
    candidate_attrs = ("samples", "audio", "pcm", "data", "buffer", "buf", "array")
    for attr in candidate_attrs:
        if hasattr(frame, attr):
            val = getattr(frame, attr)
            if isinstance(val, (bytes, bytearray, memoryview)):
                return bytes(val)
            try:
                return np.asarray(val, dtype=np.int16).tobytes()
            except Exception:
                pass
    # Try common methods returning bytes
    for m in ("to_bytes", "tobytes", "bytes"):
        if hasattr(frame, m) and callable(getattr(frame, m)):
            try:
                b = getattr(frame, m)()
                if isinstance(b, (bytes, bytearray, memoryview)):
                    return bytes(b)
            except Exception:
                pass
    # Try buffer protocol
    try:
        return memoryview(frame).tobytes()
    except Exception:
        pass
    # As a last resort, if it is iterable of numbers
    try:
        it = iter(frame)
        arr = np.fromiter(it, dtype=np.int16, count=-1)
        if arr.size > 0:
            return arr.tobytes()
    except Exception:
        pass
    # Dump attributes to help identify the right field
    public_attrs = [a for a in dir(frame) if not a.startswith("_")]
    dbg(f"Audio frame type not recognized: {type(frame)} attrs={public_attrs[:40]}")
    raise TypeError(f"Unsupported audio frame type: {type(frame)}")

def wav_from_frames(frames, sample_rate: int) -> bytes:
    raw = b"".join(_frame_to_bytes(f) for f in frames)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)
    return buf.getvalue()

# --------------------------------------------------------------------
# Piper synthesis
# --------------------------------------------------------------------
def pick_voice(lang_hint: str, requested_gender: str) -> Dict[str, Any]:
    # simple: pick en-US female by default; adjust to your UI later
    if requested_gender == "Male":
        return PIPER_VOICES["en_US-norman"]
    return PIPER_VOICES["en_US-ljspeech"]

def synthesize_with_piper(text_in: str) -> Optional[Tuple[bytes, int]]:
    if not PIPER_OK:
        st.error("piper-tts not installed.")
        return None

    dbg(f"onnxruntime providers: {ORT_PROVIDERS}")
    v = pick_voice("en-US", gender)
    mp, jp = v["model_path"], v["config_path"]
    st.info(f"Using voice: {onnx_file_summary(mp)} | {onnx_file_summary(jp)}")

    try:
        pv = build_piper_cpu_voice(mp, jp)
        dbg("Built PiperVoice via direct CPU InferenceSession.")
    except Exception as e:
        trace_err("Failed to load PiperVoice", e)
        return None

    try:
        dbg("Attempting PiperVoice.synthesize() no-arg call.")
        gen = pv.synthesize(text_in)
        frames = list(gen)
        wav_bytes = wav_from_frames(frames, v["sample_rate"])
        return wav_bytes, v["sample_rate"]
    except Exception as e:
        trace_err("Piper synthesis failed", e)
        return None

# --------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------
def do_preview():
    sample = "Hello! This is a short preview of the selected voice."
    result = synthesize_with_piper(sample)
    if result:
        wav_bytes, _ = result
        st.audio(wav_bytes, format="audio/wav")
    else:
        st.error("Preview failed.")

if preview_btn:
    do_preview()

if synthesize_btn:
    if not text.strip():
        st.warning("Please enter text.")
    else:
        result = synthesize_with_piper(text)

        if result:
            wav_bytes, _ = result
            # Optional format conversion omitted to reduce moving parts
            st.audio(wav_bytes, format="audio/wav")
            st.download_button("Download Audio", wav_bytes, "output.wav")
        else:
            st.error("Synthesis failed.")