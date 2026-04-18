"""
FIA Transcriber - Speech-to-Text using faster-whisper.

Loads the whisper model once at startup and reuses it for all
transcriptions. Supports multilingual auto-detection.
"""

import numpy as np
from faster_whisper import WhisperModel

import config
from utils.logger import get_logger

log = get_logger("transcriber")


class Transcriber:
    """Transcribes audio arrays into text using faster-whisper."""

    def __init__(
        self,
        model_size: str = config.WHISPER_MODEL_SIZE,
        device: str = config.WHISPER_DEVICE,
        compute_type: str = config.WHISPER_COMPUTE_TYPE,
    ):
        self.model_size = model_size
        self.model = None
        self.device = device
        self.compute_type = compute_type

    def load(self):
        """Load the whisper model. Call once at startup."""
        if self.model is not None:
            return

        log.info(f"Loading faster-whisper model '{self.model_size}'...")

        # Auto-detect device
        device = self.device
        compute = self.compute_type
        if device == "auto":
            try:
                import torch
                if torch.cuda.is_available():
                    device = "cuda"
                    compute = "float16"
                else:
                    device = "cpu"
                    compute = "int8"
            except ImportError:
                device = "cpu"
                compute = "int8"

        self.model = WhisperModel(
            self.model_size,
            device=device,
            compute_type=compute,
        )
        log.info(f"Whisper model loaded (device={device}, compute={compute})")

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> str:
        """
        Transcribe a numpy audio array (float32, 16kHz mono) to text.

        Args:
            audio: numpy array of audio samples (float32, mono, 16kHz)

        Returns:
            Transcribed text string, or empty string on failure.
        """
        if self.model is None:
            self.load()

        try:
            # Ensure correct format
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)

            # Normalize if needed (faster-whisper expects -1.0 to 1.0)
            if np.abs(audio).max() > 1.0:
                audio = audio / np.abs(audio).max()

            segments, info = self.model.transcribe(
                audio,
                beam_size=config.WHISPER_BEAM_SIZE,
                language=language if language is not None else config.WHISPER_LANGUAGE,
                vad_filter=True,  # Additional VAD filtering
            )

            # Collect all segment texts
            text_parts = []
            for segment in segments:
                text_parts.append(segment.text.strip())

            full_text = " ".join(text_parts).strip()

            if full_text:
                detected_lang = info.language if info else "unknown"
                log.info(
                    f"Transcribed ({detected_lang}, "
                    f"{info.language_probability:.0%}): "
                    f"'{full_text[:80]}...'" if len(full_text) > 80 else
                    f"Transcribed ({detected_lang}): '{full_text}'"
                )

            # Safety: truncate excessively long transcriptions
            if len(full_text) > config.MAX_TRANSCRIPTION_LENGTH:
                log.warning(
                    f"Transcription truncated from {len(full_text)} to "
                    f"{config.MAX_TRANSCRIPTION_LENGTH} chars"
                )
                full_text = full_text[: config.MAX_TRANSCRIPTION_LENGTH]

            return full_text

        except Exception as e:
            log.error(f"Transcription failed: {e}")
            return ""

    def unload(self):
        """Free the whisper model from memory."""
        if self.model is not None:
            del self.model
            self.model = None
            log.info("Whisper model unloaded")
