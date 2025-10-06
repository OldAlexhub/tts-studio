# Open TTS Studio

Free, open source text-to-speech that runs fully local with **Piper**. Built with Streamlit. No keys. No cloud.

> This repo contains a Streamlit app that loads Piper ONNX voices on CPU and lets you preview and download speech from text.

---

## Features

- Local TTS using **Piper** models on **CPU** (no GPU required)
- Simple web UI with preview and download
- Basic tone controls surfaced in the UI for future use
- Language autodetect helper available, currently set for English
- Clean diagnostics when models or providers misbehave

> Note: The current script outputs WAV. The “mp3” option in the sidebar is reserved for a later conversion step.

---

## Quick start

```bash
# 1) Create and activate a virtualenv (Windows example)
python -m venv venv
venv\Scripts\activate

# 2) Install packages
pip install --upgrade pip
pip install streamlit numpy onnxruntime piper-tts langdetect

# 3) Run
streamlit run app.py
```

Open the URL that Streamlit prints and you are in.

---

## Project layout

```
.
├─ app.py
├─ models/
│  └─ piper/
│     ├─ en_US-ljspeech-medium.onnx
│     ├─ en_US-ljspeech-medium.onnx.json
│     ├─ en_US-norman-medium.onnx
│     └─ en_US-norman-medium.onnx.json
└─ README.md
```

Place your Piper model files inside `models/piper/`. The names above match the defaults in the code.

---

## Downloading Piper voices

1. Go to the official Piper voices release page or the corresponding Hugging Face mirrors.
2. Download both files for each voice:
   - `...-medium.onnx`
   - `...-medium.onnx.json`
3. Put them under `models/piper/` and keep the file names consistent with the entries in `PIPER_VOICES` inside `app.py`.

> If you add more voices, copy an entry in `PIPER_VOICES` and update `model_path`, `config_path`, `lang`, `gender`, and `sample_rate`.

---

## Running on Windows with ONNX Runtime

This app forces **CPUExecutionProvider**. If ONNX reports `['AzureExecutionProvider', 'CPUExecutionProvider']` that is fine. The code builds a CPU-only session manually.

If Piper fails to load with an `InvalidArgument` error, reset ONNX Runtime to CPU only inside your venv:

```bash
pip uninstall -y onnxruntime onnxruntime-azure onnxruntime-gpu onnxruntime-directml
pip install --no-cache-dir "onnxruntime==1.18.0"
python -c "import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())"
# Expect: 1.18.0 ['CPUExecutionProvider']
```

---

## Usage

1. Start the app: `streamlit run app.py`
2. Pick a voice in the sidebar.
3. Type or paste your text.
4. Click **Preview Voice** to hear it.
5. Click **Generate & Download** to save a WAV.

### Test script

```
Good morning everyone.
This is a system announcement from Operations.
Please note that maintenance starts at 11 p.m. and will last about two hours.
Trip scheduling may be temporarily unavailable during this window.
Thank you for your patience and cooperation.
```

---

## Configuration

The voice registry lives in `PIPER_VOICES` near the top of `app.py`:

```python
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
```

Add more voices by extending that dict.

---

## Troubleshooting

- **Piper synthesis failed** with `InvalidArgument`:
  - Reinstall ONNX Runtime CPU only as shown above.
  - Confirm your `.onnx` file size is reasonable (about 60 MB for medium models). If it is only a few KB you probably saved an HTML page instead of the model.

- **Unsupported audio frame type**:
  - You are on a Piper build that yields `AudioChunk` frames. The app handles common variants, but if you still see this error, verify your `piper-tts` version and re-install:
    ```bash
    pip install --upgrade piper-tts
    ```

- **Missing model/config**:
  - Make sure both the `.onnx` and `.onnx.json` live under `models/piper/`.
  - Paths in `PIPER_VOICES` must match your file names.

---

## Roadmap

- Optional MP3 output via pydub or ffmpeg
- More languages and voices
- Prosody controls that map to Piper parameters when available
- Batch synth and simple API

Contributions are welcome. Keep it simple and local.

---

## License

MIT
