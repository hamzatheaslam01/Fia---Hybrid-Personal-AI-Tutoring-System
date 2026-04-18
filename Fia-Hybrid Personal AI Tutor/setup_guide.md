# FIA Setup Guide

> A voice-first AI tutor that teaches — not just answers.

## Prerequisites

- **Python 3.10+** installed
- **NVIDIA GPU** with CUDA (optional, for GPU acceleration)
- **Working microphone and speakers**
- **Gemini API key** ([Google AI Studio](https://aistudio.google.com/))

## Step 1: Create Virtual Environment

```bash
cd Fia
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate
```

## Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### GPU Support for llama-cpp-python (Optional)

If you have an NVIDIA GPU and want Phi-3 to run on GPU:

```bash
# Windows (PowerShell)
$env:CMAKE_ARGS="-DGGML_CUDA=on"
pip install llama-cpp-python --force-reinstall --no-cache-dir

# Linux
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

Requires NVIDIA CUDA Toolkit installed.

## Step 3: Download Models

### Phi-3-mini (Local Fallback Model)

1. Go to: https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf
2. Download: `Phi-3-mini-4k-instruct-q4.gguf`
3. Place in: `models/Phi-3-mini-4k-instruct-q4.gguf`

### Piper TTS (Voice Output)

1. Go to: https://github.com/rhasspy/piper/releases
2. Download the Windows release (e.g., `piper_windows_amd64.zip`)
3. Extract to: `models/piper/`
4. Download a voice model from: https://rhasspy.github.io/piper-samples/
   - Recommended: `en_US-lessac-medium`
5. Place the `.onnx` and `.onnx.json` files in: `models/piper/`

Your `models/` folder should look like:
```
models/
  Phi-3-mini-4k-instruct-q4.gguf
  piper/
    piper.exe
    en_US-lessac-medium.onnx
    en_US-lessac-medium.onnx.json
```

## Step 4: Configure Environment

```bash
# Copy the example env file
copy .env.example .env

# Edit .env and add your keys
# GEMINI_API_KEY=your_actual_key_here
```

Get your keys at:
- Gemini: https://aistudio.google.com/

## Step 5: Run FIA

### Voice Mode (default)
```bash
python main.py
```

### Text Mode (no microphone needed)
```bash
python main.py --text
```

### Modern Web GUI
```bash
python -m gui.web_app
```

Then open: http://127.0.0.1:5050

Text mode is useful for:
- Testing without audio hardware
- Debugging the pipeline
- Quick interactions

## New Presentation Features

- Topic Workspace: each session can start with a specific topic focus.
- Source Visibility: grounded replies reflect the current tutoring session and topic context.
- Progress Tracking: analytics shows learner confidence over time for the topics covered in chat.

## Troubleshooting

### "No audio input devices found"
- Check your microphone is connected and working
- On Windows, check Sound Settings > Input
- Try running with `--text` flag to test without audio

### "Piper binary not found"
- Ensure `piper.exe` is at `models/piper/piper.exe`
- Check the path in `config.py` matches your setup

### "Phi-3 model not found"
- Ensure the GGUF file is in the `models/` directory
- The exact filename must match what's in `config.py`

### CUDA / GPU errors
- Ensure NVIDIA drivers are up to date
- Ensure CUDA Toolkit is installed
- Try reducing `PHI3_N_GPU_LAYERS` in `config.py` (e.g., from -1 to 20)

### High VRAM usage
- Reduce `WHISPER_MODEL_SIZE` in `config.py` from "small" to "base"
- Reduce `PHI3_N_CTX` in `config.py` from 1536 to 1024
- Reduce `PHI3_N_GPU_LAYERS` to offload some layers to CPU

## Architecture Quick Reference

```
Microphone --> Silero VAD --> faster-whisper (STT)
    --> Pedagogy Engine --> Model Router
  --> Gemini (primary) / Phi-3 (offline fallback)
    --> Response Processor --> Piper TTS --> Speaker
```

## VRAM Budget (RTX 3050, 4GB)

| Component | VRAM |
|-----------|------|
| faster-whisper (small) | ~1.0 GB |
| Phi-3-mini Q4_K_M | ~2.3 GB |
| KV Cache (n_ctx=1536) | ~0.2 GB |
| CUDA overhead | ~0.3 GB |
| **Total (offline mode)** | **~3.8 GB** |

Note: Phi-3 only loads when offline. When online (Gemini), VRAM usage is ~1.3 GB.
