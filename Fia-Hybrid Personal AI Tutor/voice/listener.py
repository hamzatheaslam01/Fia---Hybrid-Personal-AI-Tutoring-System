"""
FIA Voice Listener - Continuous microphone capture with Silero VAD.

Uses Silero VAD (neural network-based) for robust speech detection,
and sounddevice for cross-platform audio capture.
"""

import collections
import numpy as np
import sounddevice as sd
import torch
import threading
import queue

import config
from utils.logger import get_logger

log = get_logger("listener")


class VoiceListener:
    """
    Continuously listens to the microphone, detects speech segments
    using Silero VAD, and yields complete audio buffers.
    """

    def __init__(
        self,
        sample_rate: int = config.SAMPLE_RATE,
        vad_threshold: float = config.VAD_THRESHOLD,
        min_speech_frames: int = config.MIN_SPEECH_FRAMES,
        min_silence_frames: int = config.MIN_SILENCE_FRAMES,
    ):
        self.sample_rate = sample_rate
        self.vad_threshold = vad_threshold
        self.min_speech_frames = min_speech_frames
        self.min_silence_frames = min_silence_frames
        self._running = False
        self._audio_queue = queue.Queue()

        # Load Silero VAD model
        log.info("Loading Silero VAD model...")
        self.vad_model, self.vad_utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
        )
        log.info("Silero VAD loaded successfully")

        # Frame size: 512 samples for 16kHz (required by Silero VAD)
        self.frame_size = 512

    def _audio_callback(self, indata, frames, time_info, status):
        """Callback for sounddevice - pushes audio frames to queue."""
        if status:
            log.warning(f"Audio input status: {status}")
        # Copy the data to avoid overwrite
        self._audio_queue.put(indata[:, 0].copy())

    def listen(self):
        """
        Generator that yields complete speech segments as numpy arrays.
        Each yielded array is a full utterance (speech start to speech end).
        """
        self._running = True
        speech_buffer = []
        is_speaking = False
        silence_count = 0
        speech_count = 0

        log.info(f"Listening on microphone (rate={self.sample_rate}Hz)...")

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.frame_size,
                callback=self._audio_callback,
            ):
                while self._running:
                    try:
                        frame = self._audio_queue.get(timeout=1.0)
                    except queue.Empty:
                        continue

                    # Run Silero VAD on the frame
                    frame_tensor = torch.from_numpy(frame).float()
                    speech_prob = self.vad_model(
                        frame_tensor, self.sample_rate
                    ).item()

                    if speech_prob >= self.vad_threshold:
                        speech_count += 1
                        silence_count = 0

                        if not is_speaking and speech_count >= self.min_speech_frames:
                            is_speaking = True
                            log.debug("Speech started")

                        if is_speaking:
                            speech_buffer.append(frame)
                    else:
                        speech_count = 0

                        if is_speaking:
                            silence_count += 1
                            speech_buffer.append(frame)  # Include trailing silence

                            if silence_count >= self.min_silence_frames:
                                # Speech segment complete
                                is_speaking = False
                                silence_count = 0

                                if speech_buffer:
                                    audio = np.concatenate(speech_buffer)
                                    duration = len(audio) / self.sample_rate
                                    log.info(
                                        f"Speech segment: {duration:.1f}s "
                                        f"({len(speech_buffer)} frames)"
                                    )
                                    speech_buffer = []
                                    yield audio

        except sd.PortAudioError as e:
            log.error(f"Audio device error: {e}")
            raise
        except Exception as e:
            log.error(f"Listener error: {e}")
            raise
        finally:
            self._running = False
            # Reset VAD internal state
            self.vad_model.reset_states()
            log.info("Listener stopped")

    def stop(self):
        """Signal the listener to stop."""
        self._running = False
        log.info("Listener stop requested")

    @property
    def is_running(self) -> bool:
        return self._running
