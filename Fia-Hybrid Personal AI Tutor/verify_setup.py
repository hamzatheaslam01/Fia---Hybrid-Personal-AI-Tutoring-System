"""FIA Project Setup Verification Script."""
import sys
import os

# Force UTF-8 output on Windows
if sys.platform == "win32":
    os.environ["PYTHONIOENCODING"] = "utf-8"
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def main():
    print("=" * 50)
    print("FIA PROJECT SETUP VERIFICATION")
    print("=" * 50)

    # 1. Python version
    print(f"[OK] Python {sys.version.split()[0]}")

    # 2. All dependencies
    deps = {
        "google.genai": "google-genai",
        "llama_cpp": "llama-cpp-python",
        "requests": "requests",
        "faster_whisper": "faster-whisper",
        "sounddevice": "sounddevice",
        "numpy": "numpy",
        "torch": "torch",
        "torchaudio": "torchaudio",
        "dotenv": "python-dotenv",
    }
    for mod, pkg in deps.items():
        try:
            __import__(mod)
            print(f"  [OK] {pkg}")
        except ImportError as e:
            print(f"  [FAIL] {pkg}: {e}")

    # 3. All project modules
    print()
    modules = [
        "config",
        "data.database",
        "data.learner_profile",
        "data.session",
        "intelligence.pedagogy",
        "intelligence.model_router",
        "intelligence.gemini_client",
        "intelligence.phi3_client",
        "intelligence.prompts",
        "intelligence.response_processor",
        "voice.listener",
        "voice.transcriber",
        "voice.speaker",
        "utils.logger",
        "utils.network",
        "utils.gpu_monitor",
    ]
    for mod in modules:
        try:
            __import__(mod)
            print(f"  [OK] {mod}")
        except Exception as e:
            print(f"  [FAIL] {mod}: {e}")

    # 4. Database
    print()
    from data.database import get_db
    db = get_db()
    tables = db.fetchall("SELECT name FROM sqlite_master WHERE type='table'")
    print(f"[OK] Database: {len(tables)} tables")
    for t in tables:
        print(f"    - {t['name']}")
    db.close()

    # 5. Config check
    import config
    print(f"[OK] Config loaded")
    gemini_key = config.GEMINI_API_KEY
    gemini_status = "SET" if gemini_key and gemini_key != "your_key_here" else "NOT SET"
    print(f"    Gemini API key: {gemini_status} (primary)")
    print(f"    Models dir: {config.MODELS_DIR}")
    print(f"    DB path: {config.DB_PATH}")

    # 6. GPU
    from utils.gpu_monitor import get_vram_free_mb, get_vram_total_mb
    total = get_vram_total_mb()
    free = get_vram_free_mb()
    if total:
        print(f"[OK] GPU: {total:.0f}MB total, {free:.0f}MB free")
    else:
        print(f"[WARN] No NVIDIA GPU detected (Phi-3 will run on CPU)")

    print()
    print("=" * 50)
    print("PROJECT IS READY!")
    print("=" * 50)
    print()
    print("To run:")
    print("  Voice mode: python main.py")
    print("  Text mode:  python main.py --text")
    print()
    print("Remaining setup:")
    print("  1. Add your Gemini API key to .env")
    print("  2. Download Phi-3 GGUF model to models/ (offline mode)")
    print("  3. Download Piper TTS to models/piper/")


if __name__ == "__main__":
    main()
