"""
FIA Gemini Client - Google Gemini API wrapper with rate limiting.

Uses the official google-genai SDK. Handles retries, rate limiting,
and graceful error handling.
"""

import time
import re
from collections import deque
from datetime import datetime

from google import genai
from google.genai import types

import config
from utils.logger import get_logger

log = get_logger("gemini")


class GeminiClient:
    """Wrapper for Google Gemini API with built-in rate limiting."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = config.GEMINI_MODEL,
    ):
        self.model = model
        self.api_key = api_key or config.GEMINI_API_KEY
        self._client = None

        # Rate limiting
        self._request_times: deque = deque()
        self._daily_count = 0
        self._daily_reset: datetime = datetime.now()
        self._cooldown_until: float = 0.0

    def _is_in_cooldown(self) -> bool:
        return time.time() < self._cooldown_until

    def _set_cooldown_from_error(self, err_text: str):
        """Set a temporary cooldown when Gemini returns quota errors."""
        cooldown = 60.0
        match = re.search(r"Please retry in\s+([0-9]+(?:\.[0-9]+)?)s", err_text)
        if match:
            try:
                cooldown = max(cooldown, float(match.group(1)))
            except ValueError:
                pass
        self._cooldown_until = time.time() + cooldown
        log.warning(f"Gemini cooling down for ~{cooldown:.0f}s due to quota limits")

    def _ensure_client(self):
        """Lazy-init the Gemini client."""
        if self._client is None:
            if not self.api_key:
                raise ValueError(
                    "GEMINI_API_KEY not set. "
                    "Get a free key at https://aistudio.google.com/"
                )
            self._client = genai.Client(api_key=self.api_key)
            log.info(f"Gemini client initialized (model: {self.model})")

    def _check_rate_limit(self) -> bool:
        """Check if we're within rate limits."""
        now = time.time()

        # Reset daily counter if new day
        if datetime.now().date() > self._daily_reset.date():
            self._daily_count = 0
            self._daily_reset = datetime.now()

        # Check daily limit
        if self._daily_count >= config.GEMINI_MAX_RPD:
            log.warning("Gemini daily rate limit reached")
            return False

        # Check per-minute limit
        one_minute_ago = now - 60
        while self._request_times and self._request_times[0] < one_minute_ago:
            self._request_times.popleft()

        if len(self._request_times) >= config.GEMINI_MAX_RPM:
            log.warning("Gemini per-minute rate limit reached")
            return False

        return True

    def _record_request(self):
        """Record a request for rate limiting."""
        self._request_times.append(time.time())
        self._daily_count += 1

    def generate(
        self,
        system_prompt: str,
        messages: list[dict],
    ) -> str:
        """
        Generate a response from Gemini.

        Args:
            system_prompt: The system instruction for the model
            messages: List of {"role": "user"|"model", "text": "..."} dicts

        Returns:
            Generated text response

        Raises:
            RuntimeError: If all retries fail
        """
        self._ensure_client()

        if self._is_in_cooldown():
            remaining = int(max(1, self._cooldown_until - time.time()))
            raise RuntimeError(
                f"Gemini temporarily unavailable (cooldown {remaining}s due to prior quota error)"
            )

        if not self._check_rate_limit():
            raise RuntimeError("Gemini rate limit exceeded")

        # Build contents list for Gemini
        contents = []
        for msg in messages:
            role = msg.get("role", "user")
            # Gemini uses "model" not "assistant"
            if role == "assistant":
                role = "model"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg["text"])],
                )
            )

        last_error = None
        for attempt in range(config.GEMINI_MAX_RETRIES):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.7,
                        max_output_tokens=config.GEMINI_MAX_OUTPUT_TOKENS,
                    ),
                )

                self._record_request()

                if response.text:
                    log.debug(f"Gemini response: {len(response.text)} chars")
                    return response.text
                else:
                    log.warning("Gemini returned empty response")
                    return ""

            except Exception as e:
                last_error = e
                err_text = str(e)
                if "RESOURCE_EXHAUSTED" in err_text or "quota" in err_text.lower():
                    self._set_cooldown_from_error(err_text)
                    break
                wait = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                log.warning(
                    f"Gemini attempt {attempt + 1}/{config.GEMINI_MAX_RETRIES} "
                    f"failed: {e}. Retrying in {wait}s..."
                )
                time.sleep(wait)

        raise RuntimeError(f"Gemini failed after {config.GEMINI_MAX_RETRIES} retries: {last_error}")

    def is_available(self) -> bool:
        """Check if Gemini is configured and within rate limits."""
        if not self.api_key:
            return False
        if self._is_in_cooldown():
            return False
        return self._check_rate_limit()

    @property
    def requests_remaining_minute(self) -> int:
        """Approximate requests remaining this minute."""
        now = time.time()
        one_minute_ago = now - 60
        recent = sum(1 for t in self._request_times if t >= one_minute_ago)
        return max(0, config.GEMINI_MAX_RPM - recent)

    @property
    def requests_remaining_day(self) -> int:
        """Approximate requests remaining today."""
        return max(0, config.GEMINI_MAX_RPD - self._daily_count)
