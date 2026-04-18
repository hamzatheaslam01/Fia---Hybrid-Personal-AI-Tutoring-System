"""
FIA Configuration - All tunable constants in one place.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data_store"
DB_PATH = DATA_DIR / "fia.db"
LOG_DIR = BASE_DIR / "logs"

# Create required directories
MODELS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# --- Gemini ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_MAX_RPM = 15
GEMINI_MAX_RPD = 1500
GEMINI_TIMEOUT = 30
GEMINI_MAX_RETRIES = 3

# --- Phi-3 (Local LLM) ---
PHI3_MODEL_PATH = str(MODELS_DIR / "Phi-3-mini-4k-instruct-q4.gguf")
PHI3_N_GPU_LAYERS = -1       # -1 = offload all layers to GPU
PHI3_N_CTX = 1536            # Reduced from 4096 to save VRAM
PHI3_MAX_TOKENS = 512
GEMINI_MAX_OUTPUT_TOKENS = 1024
PHI3_TEMPERATURE = 0.7
PHI3_TOP_P = 0.9
# Stop tokens defined as list
PHI3_STOP_TOKENS = ["\u003c|end|\u003e", "\u003c|endoftext|\u003e"]

# --- Voice: Listener (Silero VAD) ---
SAMPLE_RATE = 16000
VAD_THRESHOLD = 0.5          # Silero confidence threshold
MIN_SPEECH_FRAMES = 8        # Frames of speech to trigger recording
MIN_SILENCE_FRAMES = 30      # Frames of silence to end recording
FRAME_DURATION_MS = 30        # 30ms per frame

# --- Voice: Transcriber (faster-whisper) ---
WHISPER_MODEL_SIZE = "small"  # ~1GB VRAM
WHISPER_DEVICE = "auto"       # auto-detect GPU/CPU
WHISPER_COMPUTE_TYPE = "float16"
WHISPER_BEAM_SIZE = 3
WHISPER_LANGUAGE = None       # None = auto-detect (multilingual)
MAX_TRANSCRIPTION_LENGTH = 500

# --- Voice: Speaker (Piper TTS) ---
PIPER_BINARY = str(MODELS_DIR / "piper" / "piper.exe")
PIPER_VOICE_MODEL = str(MODELS_DIR / "piper" / "en_US-lessac-medium.onnx")
PIPER_VOICE_CONFIG = str(MODELS_DIR / "piper" / "en_US-lessac-medium.onnx.json")
PIPER_SAMPLE_RATE = 22050

# --- Pedagogy ---
MAX_RESPONSE_SENTENCES = 8
RECALL_INTERVAL_MINUTES = 4
MAX_CONVERSATION_HISTORY = 10

# --- Session ---
SESSION_AUTOSAVE_TURNS = 5
INACTIVITY_TIMEOUT_MINUTES = 5

# --- Network ---
CONNECTIVITY_CHECK_URL = "https://www.google.com"
CONNECTIVITY_CACHE_SECONDS = 30

# --- GPU ---
VRAM_LIMIT_MB = 3800
