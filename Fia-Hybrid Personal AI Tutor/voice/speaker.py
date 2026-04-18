"""
FIA Speaker - Text-to-Speech using Piper TTS.

Synthesizes speech sentence-by-sentence for streaming output,
and plays audio through the system speaker using sounddevice.
Supports interruption (stop playback when user starts speaking).
"""

import io
import re
import struct
import subprocess
import threading
import wave

import numpy as np
import sounddevice as sd

import config
from utils.logger import get_logger

log = get_logger("speaker")


class Speaker:
    """Text-to-speech output using Piper TTS with sentence-level streaming."""

    def __init__(
        self,
        piper_binary: str = config.PIPER_BINARY,
        voice_model: str = config.PIPER_VOICE_MODEL,
        sample_rate: int = config.PIPER_SAMPLE_RATE,
    ):
        self.piper_binary = piper_binary
        self.voice_model = voice_model
        self.sample_rate = sample_rate
        self._speaking = False
        self._stop_flag = threading.Event()

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences for streaming TTS."""
        # Split on sentence-ending punctuation followed by space or end
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return [s.strip() for s in sentences if s.strip()]

    def _synthesize(self, text: str) -> np.ndarray | None:
        """
        Synthesize text to audio using Piper TTS subprocess.
        Returns numpy array of audio samples, or None on failure.
        """
        try:
            process = subprocess.run(
                [
                    self.piper_binary,
                    "--model", self.voice_model,
                    "--output-raw",
                ],
                input=text.encode("utf-8"),
                capture_output=True,
                timeout=30,
            )

            if process.returncode != 0:
                stderr = process.stderr.decode("utf-8", errors="replace")
                log.error(f"Piper TTS error: {stderr}")
                return None

            # Piper outputs raw 16-bit PCM at the model's sample rate
            raw_audio = process.stdout
            if len(raw_audio) == 0:
                return None

            # Convert raw bytes to numpy float32 array
            samples = np.frombuffer(raw_audio, dtype=np.int16)
            audio = samples.astype(np.float32) / 32768.0
            return audio

        except FileNotFoundError:
            log.error(
                f"Piper binary not found at: {self.piper_binary}\n"
                "Download from: https://github.com/rhasspy/piper/releases"
            )
            return None
        except subprocess.TimeoutExpired:
            log.error("Piper TTS timed out")
            return None
        except Exception as e:
            log.error(f"TTS synthesis failed: {e}")
            return None

    def speak(self, text: str):
        """
        Speak text aloud, sentence by sentence (blocking).
        Can be interrupted via stop().
        """
        if not text.strip():
            return

        self._speaking = True
        self._stop_flag.clear()
        sentences = self._split_sentences(text)

        log.info(f"Speaking {len(sentences)} sentence(s)...")

        for i, sentence in enumerate(sentences):
            if self._stop_flag.is_set():
                log.info("Speech interrupted by user")
                break

            audio = self._synthesize(sentence)
            if audio is None:
                # Fallback: log the text that couldn't be spoken
                log.warning(f"Could not synthesize: '{sentence}'")
                continue

            try:
                # Play audio (blocking until done)
                sd.play(audio, samplerate=self.sample_rate)
                sd.wait()
            except Exception as e:
                log.error(f"Audio playback error: {e}")

        self._speaking = False

    def speak_async(self, text: str) -> threading.Thread:
        """Speak text in a background thread (non-blocking)."""
        thread = threading.Thread(target=self.speak, args=(text,), daemon=True)
        thread.start()
        return thread

    def stop(self):
        """Interrupt current speech playback."""
        self._stop_flag.set()
        try:
            sd.stop()
        except Exception:
            pass
        self._speaking = False
        log.debug("Speech stopped")

    @property
    def is_speaking(self) -> bool:
        return self._speaking
