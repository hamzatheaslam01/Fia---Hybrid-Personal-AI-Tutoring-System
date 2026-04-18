"""
FIA Model Router - Intelligent routing between Gemini and Phi-3.

Handles transparent switching between cloud (Gemini) and local (Phi-3)
models based on connectivity, API availability, and rate limits.
"""

from datetime import datetime

import config
from intelligence.gemini_client import GeminiClient
from intelligence.phi3_client import Phi3Client
from intelligence.pedagogy import PromptPayload
from utils.logger import get_logger
from utils import network

log = get_logger("router")


class ModelRouter:
    """
    Routes LLM requests to Gemini (primary) or Phi-3 (offline fallback).
    Transparent switching with logging.
    """

    def __init__(
        self,
        gemini: GeminiClient | None = None,
        phi3: Phi3Client | None = None,
    ):
        self.gemini = gemini or GeminiClient()
        self.phi3 = phi3 or Phi3Client()
        self._active_model: str = "none"
        self._route_log: list[dict] = []
        self._switch_count: int = 0

    def _log_route(self, model: str, reason: str):
        """Log a routing decision."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "model": model,
            "reason": reason,
        }
        self._route_log.append(entry)
        # Keep log bounded
        if len(self._route_log) > 100:
            self._route_log = self._route_log[-50:]
        log.info(f"Routed to {model}: {reason}")

    def _select_model(self) -> tuple[str, str]:
        """
        Determine which model to use.
        Returns (model_name, reason).
        """
        # Step 1: Check internet
        if not network.is_online():
            return "phi3", "No internet connection"

        # Step 2: Online path prefers Gemini
        if self.gemini.is_available():
            return "gemini", "Online, Gemini available (primary)"

        # Step 3: Cloud unavailable -> local fallback
        if not config.GEMINI_API_KEY:
            return "phi3", "Gemini not configured"
        return "phi3", "Gemini unavailable (rate-limited or error)"

    def route(self, payload: PromptPayload) -> str:
        """
        Route a prompt payload to the appropriate model and return response.

        Args:
            payload: Complete prompt payload from the pedagogy engine

        Returns:
            Generated text response from whichever model was selected
        """
        model_name, reason = self._select_model()
        self._log_route(model_name, reason)

        # Track model switches
        if self._active_model != model_name:
            if self._active_model != "none":
                self._switch_count += 1
                log.info(
                    f"Model switch #{self._switch_count}: "
                    f"{self._active_model} -> {model_name}"
                )
                # Unload Phi-3 when switching to cloud models (free VRAM)
                if model_name == "gemini" and self.phi3.is_loaded:
                    log.info("Unloading Phi-3 to free VRAM")
                    self.phi3.unload()

            self._active_model = model_name

        # Build messages list
        messages = []
        for entry in payload.conversation_history:
            messages.append({
                "role": entry.get("role", "user"),
                "text": entry.get("text", ""),
            })
        messages.append({"role": "user", "text": payload.user_message})

        # Route to selected model
        try:
            if model_name == "gemini":
                return self.gemini.generate(
                    system_prompt=payload.system_prompt,
                    messages=messages,
                )
            else:
                return self.phi3.generate(
                    system_prompt=payload.system_prompt,
                    messages=messages,
                )

        except Exception as e:
            log.error(f"{model_name} failed: {e}")

            # Attempt fallback
            if model_name == "gemini":
                log.info("Falling back to Phi-3...")
                self._log_route("phi3", f"Fallback from Gemini failure: {e}")
                self._active_model = "phi3"
                try:
                    return self.phi3.generate(
                        system_prompt=payload.system_prompt,
                        messages=messages,
                    )
                except Exception as e2:
                    log.error(f"Phi-3 fallback also failed: {e2}")
                    return (
                        "I'm having trouble thinking right now. "
                        "Could you try again in a moment?"
                    )
            else:
                # Phi-3 was already the fallback
                return (
                    "I'm having trouble responding right now. "
                    "Let me try again shortly."
                )

    @property
    def active_model(self) -> str:
        return self._active_model

    @property
    def switch_count(self) -> int:
        return self._switch_count

    @property
    def route_history(self) -> list[dict]:
        return self._route_log.copy()

    def shutdown(self):
        """Clean up resources."""
        if self.phi3.is_loaded:
            self.phi3.unload()
        log.info(f"Router shutdown. Total model switches: {self._switch_count}")
