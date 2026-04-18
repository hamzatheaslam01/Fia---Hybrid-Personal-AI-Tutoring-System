"""
FIA Phi-3 Client - Local LLM wrapper using llama-cpp-python.

Provides offline AI capability using Phi-3-mini (Q4_K_M quantized).
Supports lazy loading and explicit unloading to manage VRAM.
"""

import config
import re
from utils.logger import get_logger
from utils import gpu_monitor

log = get_logger("phi3")

# Phi-3 special tokens (built as strings to avoid XML parsing issues)
_TAG_SYS = "<" + "|system|" + ">"
_TAG_END = "<" + "|end|" + ">"
_TAG_USR = "<" + "|user|" + ">"
_TAG_AST = "<" + "|assistant|" + ">"


class Phi3Client:
    """
    Local Phi-3-mini inference via llama-cpp-python.
    Lazy-loaded: model is only loaded into VRAM when first needed.
    """

    def __init__(
        self,
        model_path: str = config.PHI3_MODEL_PATH,
        n_gpu_layers: int = config.PHI3_N_GPU_LAYERS,
        n_ctx: int = config.PHI3_N_CTX,
    ):
        self.model_path = model_path
        self.n_gpu_layers = n_gpu_layers
        self.n_ctx = n_ctx
        self._model = None
        self._fallback_only = False
        self._fallback_reason = ""

    def load(self):
        """Load the Phi-3 model into memory/VRAM."""
        if self._model is not None:
            return

        if self._fallback_only:
            return

        log.info(f"Loading Phi-3 model from {self.model_path}...")
        log.info(f"Config: n_gpu_layers={self.n_gpu_layers}, n_ctx={self.n_ctx}")

        # Check VRAM before loading
        if self.n_gpu_layers != 0:
            free_vram = gpu_monitor.get_vram_free_mb()
            if free_vram is not None and free_vram < 2500:
                log.warning(
                    f"Low VRAM ({free_vram:.0f}MB free). "
                    "Reducing GPU layers to 20."
                )
                self.n_gpu_layers = 20

        try:
            gpu_monitor.acquire_gpu()
            from llama_cpp import Llama

            self._model = Llama(
                model_path=self.model_path,
                n_gpu_layers=self.n_gpu_layers,
                n_ctx=self.n_ctx,
                verbose=False,
            )
            log.info("Phi-3 model loaded successfully")

        except ModuleNotFoundError as e:
            gpu_monitor.release_gpu()
            self._fallback_only = True
            self._fallback_reason = str(e)
            log.error(f"Phi-3 unavailable, using fallback mode: {e}")
            return

        except FileNotFoundError:
            gpu_monitor.release_gpu()
            self._fallback_only = True
            self._fallback_reason = f"Phi-3 model not found at {self.model_path}"
            log.error(
                f"Phi-3 model not found at: {self.model_path}. "
                "Using fallback response mode instead."
            )
            return
        except Exception as e:
            gpu_monitor.release_gpu()
            self._fallback_only = True
            self._fallback_reason = str(e)
            log.error(f"Failed to load Phi-3: {e}")
            return
        finally:
            gpu_monitor.release_gpu()

    def unload(self):
        """Unload the model and free VRAM."""
        if self._model is not None:
            del self._model
            self._model = None
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            log.info("Phi-3 model unloaded, VRAM freed")

    def _build_prompt(self, system_prompt: str, messages: list[dict]) -> str:
        """Build the Phi-3 chat-format prompt string."""
        parts = [f"{_TAG_SYS}\n{system_prompt}\n{_TAG_END}"]

        for msg in messages:
            role = msg.get("role", "user")
            text = msg.get("text", "")
            if role == "user":
                parts.append(f"{_TAG_USR}\n{text}\n{_TAG_END}")
            else:
                parts.append(f"{_TAG_AST}\n{text}\n{_TAG_END}")

        # End with assistant tag to prompt generation
        parts.append(_TAG_AST)
        return "\n".join(parts)

    def _extract_last_user_message(self, messages: list[dict]) -> str:
        for msg in reversed(messages or []):
            if msg.get("role") == "user":
                text = (msg.get("text") or "").strip()
                if text:
                    return text
        return ""

    def _summarize_topic(self, text: str) -> str:
        cleaned = re.sub(r"[^\w\s]", " ", text.lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        stop_words = {
            "the", "a", "an", "and", "or", "to", "of", "in", "on",
            "for", "with", "about", "what", "why", "how", "does", "do",
            "is", "are", "was", "were", "can", "could", "should", "would",
            "please", "tell", "me", "explain", "understand", "learn",
        }
        words = [word for word in cleaned.split() if word not in stop_words and len(word) > 2]
        if not words:
            return "that topic"
        return " ".join(words[:4])

    def _fallback_response(self, system_prompt: str, messages: list[dict]) -> str:
        last_user_message = self._extract_last_user_message(messages)
        topic = self._summarize_topic(last_user_message)
        lowered = last_user_message.lower()

        if any(word in lowered for word in ("hello", "hi", "hey", "good morning", "good evening")):
            return "Hi. I’m here and ready to help. What topic do you want to work on?"

        if any(word in lowered for word in ("thank", "thanks", "got it", "understood")):
            return "Good. Want to try one more question on the same topic, or move on to something else?"

        if any(marker in lowered for marker in ("what is", "define", "explain", "tell me about", "how does", "how do", "why does", "why do")):
            return (
                f"Let’s break {topic} into a simple idea first. "
                "What part of it feels least clear right now?"
            )

        if "?" in last_user_message:
            return (
                f"Here’s the short version of {topic}: start with the core idea, then add one example. "
                "What part should I expand next?"
            )

        return (
            f"I can help with {topic}. Let’s take it one step at a time. "
            "What do you already know about it?"
        )

    def generate(
        self,
        system_prompt: str,
        messages: list[dict],
    ) -> str:
        """
        Generate a response using Phi-3.

        Args:
            system_prompt: System instruction
            messages: List of {"role": "user"|"assistant", "text": "..."} dicts

        Returns:
            Generated text response
        """
        if self._model is None:
            self.load()

        if self._fallback_only or self._model is None:
            fallback = self._fallback_response(system_prompt, messages)
            log.info(f"Phi-3 fallback response used: {self._fallback_reason or 'model unavailable'}")
            return fallback

        full_prompt = self._build_prompt(system_prompt, messages)

        try:
            gpu_monitor.acquire_gpu()
            output = self._model(
                full_prompt,
                max_tokens=config.PHI3_MAX_TOKENS,
                temperature=config.PHI3_TEMPERATURE,
                top_p=config.PHI3_TOP_P,
                stop=config.PHI3_STOP_TOKENS,
                echo=False,
            )
            gpu_monitor.release_gpu()

            if output and output.get("choices"):
                text = output["choices"][0].get("text", "").strip()
                log.debug(f"Phi-3 response: {len(text)} chars")
                return text

            log.warning("Phi-3 returned empty response")
            return ""

        except Exception as e:
            gpu_monitor.release_gpu()
            log.error(f"Phi-3 generation failed: {e}")
            self._fallback_only = True
            self._fallback_reason = str(e)
            return self._fallback_response(system_prompt, messages)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
